import re
from collections import Counter
from pathlib import Path
import difflib
import logging
from typing import (
    Iterable,
    Iterator,
    NamedTuple,
    Sequence,
    Union,
    Optional,
    List,
    Tuple,
)

from shinka.utils.languages import get_language_extension
from .marker_validation import validate_evolve_markers

logger = logging.getLogger(__name__)

# When SEARCH opens with two adjacent separators, the first is SEARCH text,
# as in a Markdown Setext heading underline.
_TWO_SEARCH_SEPARATOR_LINES = r"(?:[^\S\n]*={7}[^\S\n]*\n){2}"

# A section may hold no lines, so its closing marker can sit directly below the
# line that opens it.
PATCH_PATTERN = re.compile(
    r"<{7}\s*SEARCH\s*\n"
    rf"(.*?)(?:\n|^(?!{_TWO_SEARCH_SEPARATOR_LINES}))"
    r"\s*={7}\s*\n"
    r"(.*?)(?:^|\n)\s*>{7}[^\S\n]*REPLACE[^\S\n]*$",
    re.DOTALL | re.MULTILINE,
)
# The first line of a block, even if it is misspelled or the reply ends in it.
SEARCH_HEADER = re.compile(r"^[^\S\n]*<{5}(?:<*\s*SEARCH\b|[^\n]*\Z)", re.MULTILINE)


EVOLVE_START = re.compile(
    r"(?:#|//|!|<!--|\(\*)?[^\S\r\n]*EVOLVE-BLOCK-START[^\S\r\n]*(?:-->|\*\))?"
)
EVOLVE_END = re.compile(
    r"(?:#|//|!|<!--|\(\*)?[^\S\r\n]*EVOLVE-BLOCK-END[^\S\r\n]*(?:-->|\*\))?"
)


# The comment opener in front of an EVOLVE marker, when there is one.
_MARKER_COMMENT_OPENER = re.compile(
    r"(#|//|!|<!--|\(\*)[^\S\r\n]*EVOLVE-BLOCK-(?:START|END)"
)


def _mutable_ranges(text: str) -> list[tuple[int, int]]:
    """Return index ranges that are legal to edit.

    Handles both sequential and nested EVOLVE-BLOCK markers correctly by
    processing all markers in position order.
    """
    # Collect all markers with their positions and types
    markers = []
    for m in EVOLVE_START.finditer(text):
        markers.append((m.end(), "start"))  # mutable starts *after* the START line
    for m in EVOLVE_END.finditer(text):
        markers.append((m.start(), "end"))  # mutable ends *before* END line

    # Sort by position to handle both sequential and nested blocks
    markers.sort(key=lambda x: x[0])

    # Process in order using a stack for nesting support
    spans = []
    stack = []
    for pos, marker_type in markers:
        if marker_type == "start":
            stack.append(pos)
        elif marker_type == "end" and stack:
            start = stack.pop()
            spans.append((start, pos))

    return spans


def has_editable_region(text: str) -> bool:
    """Whether the program has an EVOLVE-BLOCK region a patch could change."""
    return bool(_mutable_ranges(text))


def _inside(span: tuple[int, int], ranges: list[tuple[int, int]]) -> bool:
    """True if span is fully contained in one of the ranges."""
    return any(span[0] >= a and span[1] <= b for a, b in ranges)


def _strip_trailing_whitespace(text: str) -> str:
    """Strip trailing whitespace from each line in the text.

    Lines end at a newline only. ``str.splitlines`` also breaks on form feeds
    and other separators, which are ordinary characters inside a string
    literal and must survive.
    """
    return "\n".join(line.rstrip() for line in text.split("\n"))


def _normalize_mutable_whitespace(text: str) -> str:
    """Strip trailing whitespace from the lines inside EVOLVE regions.

    SEARCH text reaches the matcher with its trailing whitespace stripped, so
    editable lines get the same treatment. Everything outside the regions is
    immutable and returned byte for byte.
    """
    parts = []
    cursor = 0
    for start, end in sorted(_mutable_ranges(text)):
        if start < cursor:
            continue  # nested region, already covered by the enclosing one
        lines = text[start:end].split("\n")
        # The last piece is the indentation of the END marker's own line.
        stripped = [line.rstrip() for line in lines[:-1]] + lines[-1:]
        parts += [text[cursor:start], "\n".join(stripped)]
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def _shift_indentation(text: str, offset: int, indent_chars: str = "") -> str:
    """Shift every non-empty line of text by a signed indentation offset.

    Relative indentation between lines is preserved exactly, including lines
    that dedent below the first line; only the final indentation is clamped at
    column zero. The leading whitespace is drawn from ``indent_chars`` (the
    whitespace of the line the block was matched at, so tabs stay tabs) and
    padded with spaces beyond it. Empty lines are emitted empty.
    """
    shifted = []
    for line in text.split("\n"):
        if line.strip():
            indent = max(_indent_of(line) + offset, 0)
            if indent <= len(indent_chars):
                whitespace = indent_chars[:indent]
            else:
                whitespace = indent_chars + " " * (indent - len(indent_chars))
            shifted.append(whitespace + line.strip())
        else:
            shifted.append("")
    return "\n".join(shifted)


class _LineMatch(NamedTuple):
    """Whole lines of the original that a SEARCH block matches."""

    text: str
    pos: int
    end: int
    # How literally the block matched: 0 as written, 1 without the trailing
    # comments of its lines, 2 after re-indenting it, 3 after restoring leading
    # whitespace of its first line.
    looseness: int = 0
    # Set when the block only matched after re-indenting it: the signed shift
    # and the leading whitespace of the line it was matched at.
    indent_offset: int = 0
    indent_chars: Optional[str] = None


_EVOLVE_MARKER_LINE_RE = re.compile(
    r"^(?:"
    r"\s*(?:#|//|!)\s*EVOLVE-BLOCK-(?:START|END)\s*"
    r"|\s*<!--\s*EVOLVE-BLOCK-(?:START|END)\s*-->\s*"
    r"|\s*\(\*\s*EVOLVE-BLOCK-(?:START|END)\s*\*\)\s*"
    r"|\s*EVOLVE-BLOCK-(?:START|END)\s*"
    r")$",
    re.MULTILINE,
)


def _split_lines(text: str, breaks: Iterable[int]) -> tuple[list[str], list[int]]:
    """Split text into lines and return them with their start offsets.

    Lines end at a newline and, in addition, at every offset in ``breaks``.
    """
    pending_breaks = sorted(set(breaks))
    if not pending_breaks:
        raw_lines = text.split("\n")
        starts = []
        pos = 0
        for line in raw_lines:
            starts.append(pos)
            pos += len(line) + 1
        return raw_lines, starts

    lines: list[str] = []
    starts: list[int] = []
    line_start = 0
    num_breaks = len(pending_breaks)
    b_idx = 0
    for line in text.split("\n"):
        line_end = line_start + len(line)
        while b_idx < num_breaks and pending_breaks[b_idx] <= line_start:
            b_idx += 1
        if b_idx < num_breaks and pending_breaks[b_idx] < line_end:
            cuts = []
            while b_idx < num_breaks and pending_breaks[b_idx] < line_end:
                cuts.append(pending_breaks[b_idx])
                b_idx += 1
            prev = line_start
            for cut in cuts:
                lines.append(text[prev:cut])
                starts.append(prev)
                prev = cut
            lines.append(text[prev:line_end])
            starts.append(prev)
        else:
            lines.append(text[line_start:line_end])
            starts.append(line_start)
        line_start = line_end + 1
    return lines, starts


def _comment_openers(text: str) -> tuple[str, ...]:
    """How a comment starts in the file's language, read off its EVOLVE markers."""
    if "EVOLVE-BLOCK" not in text:
        return ()
    return tuple({match.group(1) for match in _MARKER_COMMENT_OPENER.finditer(text)})


def _is_code_then_comment(line: str, code: str, comment_openers: Sequence[str]) -> bool:
    """True if ``line`` is ``code`` followed by a comment and nothing else."""
    if not code.strip() or not line.startswith(code):
        return False
    rest = line[len(code) :].lstrip()
    return any(rest.startswith(opener) for opener in comment_openers)


def _iter_exact_line_matches(
    search_lines: list[str],
    original_text: str,
    lines: list[str],
    starts: list[int],
    stripped: list[str],
) -> Iterator[_LineMatch]:
    """Yield looseness=0 matches where `stripped[index:index+count] == search_lines`."""
    count = len(search_lines)
    num_candidates = len(lines) - count + 1
    if num_candidates <= 0:
        return
    first_line = search_lines[0]
    if count == 1:
        for index in range(num_candidates):
            if stripped[index] == first_line:
                pos = starts[index]
                end = pos + len(first_line)
                yield _LineMatch(original_text[pos:end], pos, end)
        return

    tail = search_lines[1:]
    last_idx = count - 1
    for index in range(num_candidates):
        if stripped[index] == first_line and stripped[index + 1 : index + count] == tail:
            pos = starts[index]
            end = starts[index + last_idx] + len(stripped[index + last_idx])
            yield _LineMatch(original_text[pos:end], pos, end)


def _iter_comment_stripped_matches(
    search_lines: list[str],
    original_text: str,
    lines: list[str],
    starts: list[int],
    stripped: list[str],
    comment_openers: Sequence[str],
) -> Iterator[_LineMatch]:
    """Yield looseness=1 matches where lines match `search_lines` without trailing comments."""
    if not comment_openers:
        return
    count = len(search_lines)
    num_candidates = len(lines) - count + 1
    if num_candidates <= 0:
        return

    first_code = search_lines[0]
    first_code_has_text = bool(first_code.strip())
    last_code = search_lines[-1]
    last_idx = count - 1

    for index in range(num_candidates):
        line0 = stripped[index]
        if line0 != first_code and not (
            first_code_has_text
            and line0.startswith(first_code)
            and _is_code_then_comment(line0, first_code, comment_openers)
        ):
            continue

        if count == 1:
            if line0 == first_code:
                continue
        else:
            matched = True
            exact = line0 == first_code
            for offset in range(1, count):
                line_k = stripped[index + offset]
                code_k = search_lines[offset]
                if line_k == code_k:
                    continue
                exact = False
                if not (
                    code_k.strip()
                    and line_k.startswith(code_k)
                    and _is_code_then_comment(line_k, code_k, comment_openers)
                ):
                    matched = False
                    break
            if not matched or exact:
                continue

        pos = starts[index]
        end = starts[index + last_idx] + len(last_code)
        yield _LineMatch(original_text[pos:end], pos, end, looseness=1)


def _iter_reindented_matches(
    search_text: str,
    search_lines: list[str],
    first_search_line: str,
    original_text: str,
    lines: list[str],
    starts: list[int],
    stripped: list[str],
) -> Iterator[_LineMatch]:
    """Yield looseness=2 matches found by shifting base indentation of `search_text`."""
    count = len(search_lines)
    num_candidates = len(lines) - count + 1
    if num_candidates <= 0:
        return

    first_stripped_len = len(first_search_line)
    base_indent = _indent_of(search_lines[0])
    last_idx = count - 1

    for index in range(num_candidates):
        line = lines[index]
        if len(line) < first_stripped_len or line.strip() != first_search_line:
            continue
        line_indent = _indent_of(line)
        indent_offset = line_indent - base_indent
        indent_chars = line[:line_indent]
        shifted = _shift_indentation(search_text, indent_offset, indent_chars)
        shifted_lines = shifted.split("\n")
        if shifted_lines == search_lines:
            continue  # same as the unshifted block, handled above
        if stripped[index : index + count] == shifted_lines:
            pos = starts[index]
            end = starts[index + last_idx] + len(stripped[index + last_idx])
            yield _LineMatch(
                original_text[pos:end],
                pos,
                end,
                looseness=2,
                indent_offset=indent_offset,
                indent_chars=indent_chars,
            )


def _iter_missing_indent_matches(
    search_lines: list[str],
    original_text: str,
    lines: list[str],
    starts: list[int],
    stripped: list[str],
) -> Iterator[_LineMatch]:
    """Yield looseness=3 matches where only the first line lost leading whitespace."""
    count = len(search_lines)
    num_candidates = len(lines) - count + 1
    if num_candidates <= 0:
        return

    first_line = search_lines[0]
    first_len = len(first_line)
    tail = search_lines[1:]
    last_idx = count - 1

    for index in range(num_candidates):
        line = stripped[index]
        missing_indent = len(line) - first_len
        if (
            missing_indent > 0
            and line.endswith(first_line)
            and not line[:missing_indent].strip()
            and (count == 1 or stripped[index + 1 : index + count] == tail)
        ):
            pos = starts[index] + missing_indent
            end = starts[index + last_idx] + len(stripped[index + last_idx])
            yield _LineMatch(original_text[pos:end], pos, end, looseness=3)


def _iter_line_matches(
    search_text: str,
    original_text: str,
    breaks: Iterable[int] = (),
    comment_openers: Sequence[str] = (),
) -> Iterator[_LineMatch]:
    """Yield every place where the search block matches whole lines.

    A block matches a run of consecutive lines, never a fragment of one, so
    ``x = 1`` cannot hit ``idx = 10``. Trailing whitespace is ignored. Matches
    at the block's own indentation come first, in file order. They are followed
    by matches of a block that left out the trailing comments of its lines, by
    matches that need the block shifted to another indentation, and then by
    matches of a block whose first line alone lost leading whitespace.

    ``breaks`` are offsets that end a line like a newline does. Passing the
    EVOLVE region boundaries makes code that shares a line with a marker a
    line of its own, so it can be matched without the marker.

    ``comment_openers`` start a comment in the file's language. Without them
    no line is matched without its comment.
    """
    if not search_text.strip():
        return

    search_lines = [line.rstrip() for line in search_text.split("\n")]
    lines, starts = _split_lines(original_text, breaks)
    stripped = [line.rstrip() for line in lines]

    yield from _iter_exact_line_matches(
        search_lines, original_text, lines, starts, stripped
    )

    # A block that names its lines without their trailing comments: the code
    # is the same, so this comes before any guess about indentation. The
    # comment after the last line is not part of the match and stays.
    yield from _iter_comment_stripped_matches(
        search_lines, original_text, lines, starts, stripped, comment_openers
    )

    first_search_line = search_lines[0].strip()
    if not first_search_line:
        return

    # A search block copied out of a nested scope carries its own base
    # indentation. Measure the signed offset from that base to each candidate
    # line in the original and shift the whole block by it, so lines that
    # dedent below the first line keep dedenting and cannot be flattened onto
    # a same-indent block that lives in a different scope.
    yield from _iter_reindented_matches(
        search_text,
        search_lines,
        first_search_line,
        original_text,
        lines,
        starts,
        stripped,
    )

    # A block whose first line alone lost leading whitespace still names whole
    # lines. It matches from where its text starts inside the indentation, so
    # the replacement keeps the indentation the block left out.
    yield from _iter_missing_indent_matches(
        search_lines, original_text, lines, starts, stripped
    )


def _find_indented_match(search_text: str, original_text: str) -> tuple[str, int]:
    """
    Find the lines search_text matches in original_text, first as given and
    then with corrected indentation. Returns (matched_text, position) or
    ("", -1).
    """
    match = next(_iter_line_matches(search_text, original_text), None)
    if match is None:
        return "", -1
    return match.text, match.pos


def _apply_indentation_to_replace(
    replace_text: str, indent_offset: int, indent_chars: str = ""
) -> str:
    """Shift the replace text by the offset the search block was matched at.

    Using the search-derived offset, rather than re-basing the replace block on
    its own first line, keeps any intentional difference between the search
    and replace first-line indentation.
    """
    if not replace_text.strip():
        return replace_text
    return _shift_indentation(replace_text, indent_offset, indent_chars)


def _clean_evolve_markers(text: str) -> str:
    """Remove EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers from text
    if present."""
    if "EVOLVE-BLOCK" not in text:
        return text

    cleaned_text = _EVOLVE_MARKER_LINE_RE.sub("", text)
    if cleaned_text != text:
        logger.debug("Removed EVOLVE-BLOCK markers from patch text")

    return cleaned_text


def redact_immutable(text: str, no_state: bool = False) -> str:
    out = []
    for a, b in _mutable_ranges(text):
        # keep immutable gap as a 1-liner placeholder
        if not no_state:
            out.append("<… non-evolvable code omitted …>")
        out.append(text[a:b])
    if not no_state:
        out.append("<… non-evolvable tail omitted …>")
    return "".join(out)


class PatchError(RuntimeError):
    pass


_MARKER_ONLY_SEARCH_ERROR = """SEARCH block contains only EVOLVE-BLOCK markers

The EVOLVE-BLOCK-START and EVOLVE-BLOCK-END lines are immutable and cannot be
used as an anchor.

Suggestions:
1. To change code, copy the lines you want to replace into the SEARCH block
2. To add code at the end of the editable region, leave the SEARCH block empty
3. Do not repeat the EVOLVE-BLOCK markers in SEARCH/REPLACE blocks"""


def _reject_marker_only_search(patch_text: str, original: str) -> None:
    """Raise when a SEARCH of only EVOLVE-BLOCK markers names no usable place.

    Removing the markers leaves an empty SEARCH, which appends to the last
    editable region. That is where an END marker points in a file with one
    region. A START marker, or any marker in a file with several regions,
    points somewhere else.
    """
    single_region: Optional[bool] = None
    for block in PATCH_PATTERN.finditer(patch_text):
        search = block.group(1)
        if not search.strip() or _clean_evolve_markers(search).strip():
            continue
        if single_region is None:
            single_region = len(_mutable_ranges(original)) == 1
        if single_region and not EVOLVE_START.search(search):
            continue
        raise PatchError(_MARKER_ONLY_SEARCH_ERROR)


def _reject_unfinished_blocks(patch_text: str, original: str) -> None:
    """Raise when a SEARCH line belongs to no block that PATCH_PATTERN can read.

    Such a line is left when the complete blocks are taken out. Their SEARCH
    and REPLACE text stays, because a block missing its separator or closing
    line takes over the next one. If the program itself contains SEARCH lines,
    an edit may quote them, so that text goes too.
    """
    replace_text = "" if SEARCH_HEADER.search(original) else r"\n\1\n\2\n"
    rest, complete = PATCH_PATTERN.subn(replace_text, patch_text)
    unfinished = len(SEARCH_HEADER.findall(rest))
    if unfinished:
        raise PatchError(
            f"No changes applied: only {complete} of {complete + unfinished} "
            "SEARCH/REPLACE blocks are complete\n\n"
            "Suggestions:\n"
            "1. Give every block a <<<<<<< SEARCH line, a ======= line and a "
            ">>>>>>> REPLACE line, each with nothing else on it\n"
            "2. Send all blocks again, with shorter ones if the answer was cut off"
        )


def _find_similar_lines(
    search_line: str, original_text: str, max_suggestions: int = 3
) -> List[Tuple[str, int]]:
    """Find similar lines in the original text for suggestions."""
    import difflib

    search_line_clean = search_line.strip()
    if not search_line_clean or max_suggestions <= 0:
        return []

    original_lines = original_text.splitlines()
    similarities = []

    # Reuse one SequenceMatcher with search_line_clean as seq2 so its b2j
    # character index is built once, and prune with exact ratio upper bounds.
    matcher = difflib.SequenceMatcher()
    matcher.set_seq2(search_line_clean)
    len_search = len(search_line_clean)

    for i, line in enumerate(original_lines):
        line_clean = line.strip()
        if not line_clean:
            continue

        len_line = len(line_clean)
        # Exact upper bound from lengths alone: 2 * min(a, b) / (a + b) <= 0.6
        # <=> 7 * min(a, b) <= 3 * max(a, b).
        if len_line <= len_search:
            if 7 * len_line <= 3 * len_search:
                continue
        else:
            if 7 * len_search <= 3 * len_line:
                continue

        matcher.set_seq1(line_clean)
        if (
            matcher.real_quick_ratio() <= 0.6
            or matcher.quick_ratio() <= 0.6
        ):
            continue
        ratio = matcher.ratio()
        if ratio > 0.6:  # Only suggest lines with >60% similarity
            similarities.append((line, i + 1, ratio))

    # Sort by similarity and return top suggestions
    similarities.sort(key=lambda x: x[2], reverse=True)
    return [(line, line_num) for line, line_num, _ in similarities[:max_suggestions]]


def _block_ratio_bounds(
    search_block: str, lines: List[str], size: int, original_text: str = ""
) -> List[Tuple[float, int]]:
    """Bound the ratio of the search block against every block of `size` lines.

    The bound is SequenceMatcher.quick_ratio(): the characters two texts share,
    counted without order. ratio() only counts characters matched in order, so
    it is never higher.

    Returns (bound, -start index) pairs.
    """
    num_lines = len(lines)
    num_windows = num_lines - size + 1
    if num_windows <= 0:
        return []

    # Vectorized C/NumPy path for ASCII inputs: count only the distinct
    # non-newline characters present in search_block via a compact lookup table
    # and compute all sliding-window sums with a contiguous prefix sum.
    if (
        original_text
        and search_block.isascii()
        and original_text.isascii()
        and size > 0
    ):
        import numpy as np

        raw = original_text.encode("ascii")
        line_lens = np.fromiter(
            (len(line) for line in lines), dtype=np.intp, count=num_lines
        )
        expected_bytes = line_lens + 1
        if int(expected_bytes.sum()) == len(raw):
            s_arr = np.frombuffer(search_block.encode("ascii"), dtype=np.uint8)
            wanted = np.bincount(s_arr, minlength=128)
            # Every window of `size` joined lines contains exactly `size - 1`
            # newlines, which match the `size - 1` newlines in `search_block`.
            base_shared = size - 1
            wanted_nz = np.array(
                [k for k in range(128) if k != 10 and wanted[k] > 0],
                dtype=np.intp,
            )
            arr = np.frombuffer(raw, dtype=np.uint8)
            if wanted_nz.size > 0:
                lut = np.zeros(128, dtype=np.uint8)
                lut[wanted_nz] = np.arange(1, wanted_nz.size + 1, dtype=np.uint8)
                mapped = lut[arr]
                keep = mapped != 0
                line_ids = np.repeat(
                    np.arange(num_lines, dtype=np.intp), expected_bytes
                )
                hist_t = np.bincount(
                    mapped[keep].astype(np.intp) * num_lines + line_ids[keep],
                    minlength=(wanted_nz.size + 1) * num_lines,
                ).reshape(wanted_nz.size + 1, num_lines)[1:]
                cs = np.empty((wanted_nz.size, num_lines + 1), dtype=np.int32)
                cs[:, 0] = 0
                np.cumsum(hist_t, axis=1, out=cs[:, 1:])
                win_counts = cs[:, size:] - cs[:, :-size]
                shared = base_shared + np.minimum(
                    win_counts, wanted[wanted_nz, None]
                ).sum(axis=0)
            else:
                shared = np.full(num_windows, base_shared, dtype=np.int32)

            ll_cs = np.empty(num_lines + 1, dtype=np.int32)
            ll_cs[0] = 0
            np.cumsum(line_lens, out=ll_cs[1:])
            base_len = len(search_block) + (size - 1)
            lengths = (base_len + (ll_cs[size:] - ll_cs[:-size])).astype(np.float64)
            ratios = (2.0 * shared) / lengths
            return [(float(r), -start) for start, r in enumerate(ratios.tolist())]

    wanted = Counter(search_block)
    block = Counter("\n" * (size - 1))
    for line in lines[:size]:
        block.update(line)
    length = len(search_block) + sum(block.values())

    bounds = []
    for start in range(num_windows):
        if start:
            block.subtract(lines[start - 1])
            block.update(lines[start + size - 1])
            length += len(lines[start + size - 1]) - len(lines[start - 1])
        shared = sum(min(count, block[char]) for char, count in wanted.items())
        bounds.append((2.0 * shared / length, -start))
    return bounds


def _find_best_match_with_diff(
    search_text: str, original_text: str
) -> Optional[Tuple[str, int, List[str]]]:
    """Find the best matching block and return a diff comparison."""
    import difflib

    search_lines = search_text.strip().splitlines()
    if not search_lines:
        return None

    original_lines = original_text.splitlines()
    search_len = len(search_lines)
    search_block = "\n".join(search_lines)

    # Look for the best matching block of the same length: the highest ratio
    # above 0.7, and the first such block when several tie. Blocks are scored
    # from the highest bound down, so the search can stop at the first block
    # whose bound no longer beats the best (ratio, -start index) found.
    best_match = None
    best = (0.7, float("inf"))
    best_start_line = 0

    # Filter out windows whose exact upper bound cannot beat the initial 0.7
    # threshold before sorting.
    viable_bounds = [
        bound
        for bound in _block_ratio_bounds(
            search_block, original_lines, search_len, original_text
        )
        if bound > best
    ]
    if not viable_bounds:
        return None

    # Reuse one SequenceMatcher keeping (search_block, candidate_text) order so
    # tie-breaking and autojunk match SequenceMatcher(None, search_block, cand).
    matcher = difflib.SequenceMatcher()

    for bound in sorted(viable_bounds, reverse=True):
        if bound <= best:
            break
        start = -bound[1]
        candidate_lines = original_lines[start : start + search_len]
        candidate_text = "\n".join(candidate_lines)
        matcher.set_seqs(search_block, candidate_text)
        if matcher.real_quick_ratio() < best[0]:
            continue
        ratio = matcher.ratio()

        if (ratio, -start) > best:
            best = (ratio, -start)
            best_match = candidate_lines
            best_start_line = start + 1

    if best_match is None:
        return None

    # Generate unified diff
    search_lines_labeled = [f"  {line}" for line in search_lines]
    match_lines_labeled = [f"  {line}" for line in best_match]

    diff_lines = list(
        difflib.unified_diff(
            search_lines_labeled,
            match_lines_labeled,
            fromfile="Search Pattern",
            tofile=f"Actual Code (line {best_start_line})",
            lineterm="",
            n=0,  # No context lines needed since we're showing the full blocks
        )
    )

    # Remove the file headers and @@ lines for cleaner output
    clean_diff = []
    for line in diff_lines:
        if (
            not line.startswith("---")
            and not line.startswith("+++")
            and not line.startswith("@@")
        ):
            clean_diff.append(line)

    return best_match, best_start_line, clean_diff


def _get_context_lines(
    text: str, position: int, context_lines: int = 2
) -> Tuple[List[str], int]:
    """Get context lines around a position in text."""
    lines = text.splitlines()
    if not lines:
        return [], 0

    # Find which line the position is on
    char_count = 0
    target_line = 0
    for i, line in enumerate(lines):
        if char_count + len(line) + 1 > position:  # +1 for newline
            target_line = i
            break
        char_count += len(line) + 1

    start_line = max(0, target_line - context_lines)
    end_line = min(len(lines), target_line + context_lines + 1)

    context = lines[start_line:end_line]
    return context, start_line + 1


def _get_line_position(text: str, line_num: int) -> int:
    """Get character position of the start of a specific line number (1-based)."""
    lines = text.splitlines(keepends=True)
    if line_num < 1 or line_num > len(lines):
        return 0

    char_pos = 0
    for i in range(line_num - 1):
        char_pos += len(lines[i])
    return char_pos


def _char_to_line_num(text: str, char_pos: int) -> int:
    """Convert character position to line number (1-based)."""
    if char_pos < 0:
        return 1

    lines = text.splitlines(keepends=True)
    current_pos = 0
    for i, line in enumerate(lines):
        if current_pos + len(line) > char_pos:
            return i + 1
        current_pos += len(line)

    return len(lines) if lines else 1


def _create_search_not_found_error(
    search_text: str, original_text: str, mutable_ranges: List[Tuple[int, int]]
) -> str:
    """Create a detailed error message when search text is not found."""
    search_lines = search_text.strip().splitlines()
    if not search_lines:
        return "Empty search text provided"

    first_line = search_lines[0].strip()

    # Find similar lines for suggestions
    similar_lines = _find_similar_lines(first_line, original_text)

    error_parts = [
        "SEARCH text not found in editable regions",
        "",
    ]

    # Show the search text in a more compact way
    if len(search_lines) == 1:
        error_parts.extend(
            [
                f"Looking for: {first_line!r}",
                "",
            ]
        )
    else:
        line_count = len(search_lines)
        error_parts.extend(
            [
                f"Looking for {line_count}-line block starting with: {first_line!r}",
                "",
                "Full search pattern:",
                "```",
                search_text.strip(),
                "```",
                "",
            ]
        )

    # Try to find the best matching block and show a diff
    best_match_result = _find_best_match_with_diff(search_text, original_text)

    if best_match_result:
        best_match, start_line, diff_lines = best_match_result

        # Check if the match is in an editable region
        match_start_pos = _get_line_position(original_text, start_line)
        match_text = "\n".join(best_match)
        match_span = (match_start_pos, match_start_pos + len(match_text))
        in_editable = _inside(match_span, mutable_ranges)
        region_status = "✓ editable" if in_editable else "✗ immutable"

        error_parts.extend(
            [
                f"Found similar code block at line {start_line} ({region_status}):",
                "",
                "Differences between search pattern and actual code:",
                "```diff",
            ]
        )

        error_parts.extend(diff_lines)
        error_parts.extend(
            [
                "```",
                "",
            ]
        )

        if not in_editable:
            error_parts.extend(
                [
                    "⚠️  Note: The similar code is in an immutable region.",
                    "   Look for similar code in the editable regions below.",
                    "",
                ]
            )

    elif similar_lines:
        # Fallback to the old similar lines approach for single-line searches
        error_parts.extend(
            [
                "Found similar text (but not exact match):",
            ]
        )
        for line, line_num in similar_lines:
            # Show if it's in an editable region or not
            line_pos = _get_line_position(original_text, line_num)
            span = (line_pos, line_pos + len(line))
            in_editable = _inside(span, mutable_ranges)
            region_status = "✓ editable" if in_editable else "✗ immutable"
            line_content = line.strip()
            error_parts.append(f"  Line {line_num}: {line_content} ({region_status})")
        error_parts.append("")

    # Show a more focused view of editable regions
    if mutable_ranges:
        error_parts.extend(
            [
                "Editable regions where you can make changes:",
            ]
        )
        for i, (start, end) in enumerate(mutable_ranges[:2]):  # Show max 2 regions
            # Convert char positions to line numbers for display
            start_line = _char_to_line_num(original_text, start)
            end_line = _char_to_line_num(original_text, end)

            error_parts.append(f"  Region {i + 1} (lines {start_line}-{end_line}):")

            # Show a few key lines from this region
            region_text = original_text[start:end].strip()
            region_lines = region_text.splitlines()
            if region_lines:
                # Show first few lines and last few lines if it's long
                if len(region_lines) <= 6:
                    for line in region_lines:
                        error_parts.append(f"    {line}")
                else:
                    for line in region_lines[:3]:
                        error_parts.append(f"    {line}")
                    line_count = len(region_lines) - 6
                    error_parts.append(f"    ... ({line_count} more lines)")
                    for line in region_lines[-3:]:
                        error_parts.append(f"    {line}")
                error_parts.append("")

        if len(mutable_ranges) > 2:
            remaining = len(mutable_ranges) - 2
            error_parts.append(f"  ... and {remaining} more regions")
            error_parts.append("")

    # More actionable suggestions
    if similar_lines:
        error_parts.extend(
            [
                "Quick fixes:",
                "• Check indentation - search text must match exactly "
                "including spaces/tabs",
                "• Look for typos in the search text",
                "• Try searching for just the first line instead of the full block",
            ]
        )
    else:
        error_parts.extend(
            [
                "Quick fixes:",
                "• Verify the text exists in the file",
                "• Check that you're searching within EVOLVE-BLOCK regions",
                "• Try a smaller, more specific search pattern",
            ]
        )

    return "\n".join(error_parts)


def _create_evolve_block_error(
    matched_text: str,
    position: int,
    original_text: str,
    mutable_ranges: List[Tuple[int, int]],
) -> str:
    """Create a detailed error message for EVOLVE-BLOCK violations."""
    first_line = matched_text.splitlines()[0] if matched_text.splitlines() else ""

    # Get context around the found position
    context_lines, start_line_num = _get_context_lines(original_text, position, 3)

    error_parts = [
        "Attempted to edit outside EVOLVE-BLOCK regions",
        "",
        f"Found text: {first_line!r}",
        f"At position: {position}",
        "",
        "Context around found text:",
    ]

    for i, line in enumerate(context_lines):
        line_num = start_line_num + i
        marker = " >>> " if i == len(context_lines) // 2 else "     "
        error_parts.append(f"{marker}Line {line_num:3}: {line}")

    error_parts.extend(
        [
            "",
            "This text was found in an immutable (non-editable) region.",
            "",
            "Available editable regions (EVOLVE-BLOCK content):",
        ]
    )

    if mutable_ranges:
        for i, (start, end) in enumerate(mutable_ranges[:3]):
            region_text = original_text[start:end].strip()
            region_lines = region_text.splitlines()
            if region_lines:
                error_parts.append(f"  Region {i + 1} (chars {start}-{end}):")
                for line in region_lines[:3]:
                    error_parts.append(f"    {line}")
                if len(region_lines) > 3:
                    error_parts.append(f"    ... ({len(region_lines) - 3} more lines)")
                error_parts.append("")
    else:
        error_parts.append("  No EVOLVE-BLOCK regions found in the code!")

    error_parts.extend(
        [
            "Suggestions:",
            "1. Move your edit to within an EVOLVE-BLOCK region",
            "2. Check if similar code exists in the editable regions above",
            "3. Ensure your search text targets code within # EVOLVE-BLOCK-START/END markers",
        ]
    )

    return "\n".join(error_parts)


def _create_no_evolve_block_error(original_text: str, operation: str) -> str:
    """Create an error message when no EVOLVE-BLOCK regions are found."""
    lines = original_text.splitlines()

    error_parts = [
        f"Cannot perform {operation}: No EVOLVE-BLOCK regions found",
        "",
        "The code must contain EVOLVE-BLOCK regions to be editable.",
        "",
        "Current file structure:",
    ]

    # Show first few lines of the file
    for i, line in enumerate(lines[:10]):
        error_parts.append(f"  Line {i + 1:2}: {line}")

    if len(lines) > 10:
        error_parts.append(f"  ... ({len(lines) - 10} more lines)")

    error_parts.extend(
        [
            "",
            "Expected format:",
            "```",
            "# Your immutable code here",
            "",
            "# EVOLVE-BLOCK-START",
            "# Your editable code goes here",
            "def function():",
            "    pass",
            "# EVOLVE-BLOCK-END",
            "",
            "# More immutable code here",
            "```",
            "",
            "Suggestions:",
            "1. Add EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers around editable code",
            "2. Ensure the markers are properly formatted (with # for Python, // for C/C++)",
            "3. Check that there's at least one EVOLVE-BLOCK region in the file",
        ]
    )

    return "\n".join(error_parts)


def apply_search_replace(
    patch_text: str,
    original: str,
    strict: bool = True,
) -> tuple[str, int]:
    """
    Apply SEARCH/REPLACE blocks but **only** inside EVOLVE regions.
    Mutable ranges are recalculated after each replacement to account for
    text changes.
    """
    _reject_unfinished_blocks(patch_text, original)
    _reject_marker_only_search(patch_text, original)
    new_text = original
    num_applied = 0
    for block in PATCH_PATTERN.finditer(patch_text):
        search, replace = block.group(1), block.group(2)
        # Clean EVOLVE markers from search and replace text if present
        search = _clean_evolve_markers(search)
        replace = _clean_evolve_markers(replace)

        # Strip trailing whitespace from search and replace blocks
        search = _strip_trailing_whitespace(search)
        replace = _strip_trailing_whitespace(replace)

        # Recalculate mutable ranges based on current text state
        mutable = _mutable_ranges(new_text)

        # ── insertions ───────────────────────────────────────────────────────
        if not search.strip():  # empty SEARCH  → insertion
            # Safe strategy: append inside the final mutable span.
            if not mutable:
                msg = _create_no_evolve_block_error(new_text, "insertion")
                raise PatchError(msg)
            if not replace:
                # Empty payload: keep the historical content no-op.
                num_applied += 1
                continue
            a, b = mutable[-1]
            # `b` points at the END marker itself and `replace` has no
            # trailing newline (stripped above), so splicing at `b` would
            # glue the marker onto the payload's last line. When the marker
            # sits on its own (possibly indented) line, insert at the start
            # of that line; when code precedes the marker on the same line,
            # append after that code and move the marker to its own line.
            line_start = new_text.rfind("\n", 0, b) + 1
            marker_line_prefix = new_text[line_start:b]
            if marker_line_prefix.strip():
                leading_whitespace = marker_line_prefix[
                    : len(marker_line_prefix) - len(marker_line_prefix.lstrip())
                ]
                new_text = (
                    new_text[:line_start]
                    + marker_line_prefix.rstrip()
                    + "\n"
                    + replace
                    + "\n"
                    + leading_whitespace
                    + new_text[b:]
                )
            else:
                new_text = (
                    new_text[:line_start] + replace + "\n" + new_text[line_start:]
                )
            num_applied += 1
            continue

        # ── replacements ────────────────────────────────────────────────────
        # Find the lines the search text matches, with indentation correction
        # if needed, and take the first match that lies in an editable region.
        # Region boundaries end a line, so code sharing a line with a marker
        # can be matched. Only the most literal matches count: a block that
        # names immutable code as written must not fall back to an editable
        # look-alike at another indentation.
        boundaries = [offset for span in mutable for offset in span]
        match: Optional[_LineMatch] = None
        matches: List[_LineMatch] = []
        if search.strip():
            search_lines = [line.rstrip() for line in search.split("\n")]
            lines, starts = _split_lines(new_text, boundaries)
            stripped = [line.rstrip() for line in lines]
            first_search_line = search_lines[0].strip()
            openers = _comment_openers(new_text)

            # Evaluate looseness tiers lazily: stop at the first tier that
            # yields any match (matching the previous behavior of discarding
            # all matches looser than matches[0].looseness) and stop scanning
            # that tier as soon as an editable match is found.
            tier_iters = [
                _iter_exact_line_matches(
                    search_lines, new_text, lines, starts, stripped
                ),
                _iter_comment_stripped_matches(
                    search_lines, new_text, lines, starts, stripped, openers
                ),
            ]
            if first_search_line:
                tier_iters.append(
                    _iter_reindented_matches(
                        search,
                        search_lines,
                        first_search_line,
                        new_text,
                        lines,
                        starts,
                        stripped,
                    )
                )
                tier_iters.append(
                    _iter_missing_indent_matches(
                        search_lines, new_text, lines, starts, stripped
                    )
                )

            for tier_iter in tier_iters:
                tier_matches: List[_LineMatch] = []
                for candidate in tier_iter:
                    if _inside((candidate.pos, candidate.end), mutable):
                        match = candidate
                        break
                    tier_matches.append(candidate)
                if match is not None:
                    break
                if tier_matches:
                    matches = tier_matches
                    break

        if match is None:
            if matches:
                msg = _create_evolve_block_error(
                    matches[0].text, matches[0].pos, new_text, mutable
                )
                raise PatchError(msg)
            if strict:
                msg = _create_search_not_found_error(search, new_text, mutable)
                raise PatchError(msg)
            continue

        # If we found an indented match, shift the replace text by the same
        # signed offset the search block was shifted by
        if match.indent_chars is not None:
            replace = _apply_indentation_to_replace(
                replace, match.indent_offset, match.indent_chars
            )
            logger.debug("Applied indentation correction to search/replace block")

        new_text = new_text[: match.pos] + replace + new_text[match.end :]
        num_applied += 1
    return new_text, num_applied


def write_git_diff(
    original: str,
    updated: str,
    filename: str,
    out_path: Union[str, Path],
    context: int = 9999,
) -> Path:
    """
    Save a unified-diff (Git patch) of *filename* to *out_path*.

    Parameters
    ----------
    original : str
        Pre-patch file contents.
    updated : str
        Post-patch file contents.
    filename : str
        Path shown inside the diff headers.
    out_path : Union[str, Path]
        Where to write the `.patch` file.
    context : int, default 3
        Number of unchanged context lines to include (-U).
    """
    patch_lines = difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        n=context,
    )
    out_path = Path(out_path)
    out_path.write_text("".join(patch_lines), encoding="utf-8")
    return out_path


def apply_diff_patch(
    patch_str: str,
    original_str: Optional[str] = None,
    patch_dir: Optional[Union[str, Path]] = None,
    original_path: Optional[Union[str, Path]] = None,
    language: str = "python",
    verbose: bool = True,
) -> tuple[str, int, Optional[Path], Optional[str], Optional[str], Optional[Path]]:
    """
    Apply SEARCH/REPLACE blocks to old string and optionally emit a `.patch`.
    Returns the updated string, number of patches applied, path to the new
    file (if patch_dir is specified), and an error message string if an
    error occurred (otherwise None).
    """
    if original_str is None and original_path is None:
        raise ValueError("Either original_str or original_path must be provided")
    if original_str is None:
        og_path = Path(str(original_path))
        original = og_path.read_text("utf-8")
    else:
        original = original_str

    # Normalize the editable regions only; immutable code is left untouched
    original = _normalize_mutable_whitespace(original)

    error_message: Optional[str] = None
    # Init with original content and 0 applied patches in case of error
    updated_content: str = original
    num_applied: int = 0
    output_path: Optional[Path] = None

    # Strip trailing whitespace from patch text
    patch_str = _strip_trailing_whitespace(patch_str)

    # Remove EVOLVE-BLOCK markers before parsing SEARCH/REPLACE sections.
    raw_patch_str = patch_str
    patch_str = _clean_evolve_markers(patch_str)

    if patch_dir is not None:
        patch_dir = Path(patch_dir)
        patch_dir.mkdir(parents=True, exist_ok=True)
        # Store the raw search/replace blocks
        patch_path = patch_dir / "search_replace.txt"
        patch_path.write_text(patch_str, "utf-8")

    try:
        # Checked on the text as written: with the markers removed, a
        # marker-only SEARCH can no longer be told from an empty one.
        _reject_marker_only_search(raw_patch_str, original)
        # Apply the patch
        applied_content, patches_count = apply_search_replace(patch_str, original)
        updated_content = applied_content
        num_applied = patches_count
    except PatchError as e:
        error_message = str(e)
        # Return original content, 0 applied, no output path, error msg
        return updated_content, 0, None, error_message, None, None

    # Validate the assembled file's EVOLVE-BLOCK markers. This is normally a
    # no-op for diff patches because the markers come from the original seed
    # and the SEARCH/REPLACE blocks operate strictly inside them — but a
    # malformed patch that injects bad comment delimiters around the markers
    # would otherwise reach the evaluator silently. See marker_validation.py.
    marker_err = validate_evolve_markers(updated_content, language)
    if marker_err is not None:
        if verbose:
            logger.info(f"Rejecting diff patch: {marker_err}")
        return original, 0, None, marker_err, None, None

    suffix = f".{get_language_extension(language)}"

    # If successful, proceed to write files if patch_dir is specified
    if patch_dir is not None:
        # Store the original string as a backup file
        backup_path = patch_dir / f"original{suffix}"
        backup_path.write_text(original, "utf-8")

        # Write the updated file
        output_path = patch_dir / f"main{suffix}"
        output_path.write_text(updated_content, "utf-8")

        # Write the git diff if requested
        write_git_diff(
            original,
            updated_content,
            filename=backup_path.name,
            out_path=patch_dir / "edit.diff",
        )
        patch_txt = (patch_dir / "edit.diff").read_text("utf-8")
        # Print the patch file
        if verbose:
            logger.debug(f"Patch file written to: {patch_dir / 'edit.diff'}")
            logger.debug(f"Patch file content:\n{patch_txt}")
        return (
            updated_content,
            num_applied,
            output_path,
            error_message,
            patch_txt,
            patch_dir / "edit.diff",
        )
    else:
        return (updated_content, num_applied, None, error_message, None, None)
