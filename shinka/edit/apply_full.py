from functools import lru_cache
import re
from pathlib import Path
from typing import Optional, Union
from .apply_diff import write_git_diff, EVOLVE_START, EVOLVE_END
from .marker_validation import validate_evolve_markers
from shinka.llm import extract_between
from shinka.utils.languages import (
    get_code_fence_languages,
    get_language_extension,
    has_block_comments,
)
import logging

logger = logging.getLogger(__name__)

# Skip descriptions and bare fenced blocks while looking for an envelope tag.
_REPLY_SECTION = re.compile(
    r"^[ \t]*(?:<DESCRIPTION>(?s:.*?)</DESCRIPTION>[ \t]*\r?$"
    r"|(?P<fence>`{3,})[^`\r\n]*\r?\n(?s:.*?)^[ \t]*(?P=fence)`*[ \t]*\r?$"
    r"|(?P<code><CODE>[ \t]*))",
    re.MULTILINE,
)

@lru_cache(maxsize=32)
def _opening_fence_pattern(fence_tags: tuple[str, ...]) -> re.Pattern[str]:
    tags = "|".join(re.escape(tag) for tag in fence_tags)
    return re.compile(rf"(?:[ \t]*\r?\n)*[ ]{{0,3}}(`{{3,}})(?:{tags})[ \t]*\r?\n")


@lru_cache(maxsize=16)
def _closing_fence_pattern(fence_width: int) -> re.Pattern[str]:
    return re.compile(
        rf"[ ]{{0,3}}`{{{fence_width},}}[ \t]*(?:\r?\n[ \t]*)*</CODE>[ \t]*\r?(?=\n|\Z)"
    )


def _code_section_block(
    section: str, fence_tags: tuple[str, ...], start_offset: int = 0
) -> Optional[str]:
    """Read a fenced rewrite from the text following the opening <CODE> tag.

    The program may contain code fences of its own (a Markdown document, a
    prompt in a string), so the first closing fence is not the end of it.
    """
    opening = _opening_fence_pattern(fence_tags).match(section, start_offset)
    if opening is None:
        return None

    fence_width = len(opening.group(1))
    body_start = opening.end()
    closing_pat = _closing_fence_pattern(fence_width)

    # Search directly on `section` from `body_start` without slicing/copying the
    # entire remaining reply, accepting only line-aligned closing fences.
    search_pos = body_start
    while True:
        closing = closing_pat.search(section, search_pos)
        if closing is None:
            return None
        if closing.start() == body_start or section[closing.start() - 1] == "\n":
            return section[body_start : closing.start()].strip()
        search_pos = closing.start() + 1


def _line_start(text: str, index: int) -> int:
    return text.rfind("\n", 0, index) + 1


def _line_end(text: str, index: int) -> int:
    newline = text.find("\n", index)
    return len(text) if newline == -1 else newline + 1


def _trim_line_aligned_suffix(text: str, suffix: str) -> Optional[str]:
    """Trim ``suffix`` from ``text`` only when it begins on a line boundary."""
    if not text.endswith(suffix):
        return None
    if not suffix:
        return text
    cut = len(text) - len(suffix)
    if not suffix.startswith(("\n", "\r\n")) and _line_start(text, cut) != cut:
        return None
    return text[:cut]


def _iter_marker_matches(text: str, literal: str, pattern: re.Pattern[str]):
    """Yield every match of ``pattern`` by jumping to ``literal`` via C str.find.

    ``EVOLVE_START`` and ``EVOLVE_END`` begin with an optional comment opener,
    which prevents ``re.finditer`` from using C substring search and forces
    character-by-character NFA matching across the whole file. Jumping directly
    to each ``literal`` occurrence yields the exact same match sequence while
    skipping all non-marker lines in C.
    """
    pos = text.find(literal)
    if pos == -1:
        return
    n = len(text)
    search = pattern.search
    lit_len = len(literal)
    min_pos = 0
    while pos != -1:
        line_start = text.rfind("\n", 0, pos) + 1
        start_at = line_start if line_start >= min_pos else min_pos
        nl = text.find("\n", pos)
        cr = text.find("\r", pos)
        if nl == -1:
            line_end = n if cr == -1 else cr
        elif cr == -1:
            line_end = nl
        else:
            line_end = nl if nl < cr else cr
        m = search(text, start_at, line_end)
        if m is not None:
            yield m
            min_pos = m.end()
            pos = text.find(literal, min_pos)
        else:
            pos = text.find(literal, pos + lit_len)


def _mutable_regions_with_matches(
    text: str,
) -> list[tuple[int, int, re.Match[str], re.Match[str]]]:
    """Return ``(span_start, span_end, start_match, end_match)`` tuples."""
    markers: list[tuple[int, bool, re.Match[str]]] = []
    for m in _iter_marker_matches(text, "EVOLVE-BLOCK-START", EVOLVE_START):
        markers.append((m.end(), True, m))
    for m in _iter_marker_matches(text, "EVOLVE-BLOCK-END", EVOLVE_END):
        markers.append((m.start(), False, m))
    if not markers:
        return []
    markers.sort(key=lambda item: item[0])

    spans: list[tuple[int, int, re.Match[str], re.Match[str]]] = []
    stack: list[tuple[int, re.Match[str]]] = []
    for _, is_start, m in markers:
        if is_start:
            stack.append((m.end(), m))
        elif stack:
            span_start, start_m = stack.pop()
            spans.append((span_start, m.start(), start_m, m))
    return spans


def _without_markers(text: str) -> str:
    """Take the EVOLVE markers out of text, and the lines holding only them."""
    if not text or "EVOLVE-BLOCK-" not in text:
        return text
    kept = []
    for line in text.splitlines(keepends=True):
        rest = EVOLVE_END.sub("", EVOLVE_START.sub("", line))
        if rest == line:
            kept.append(line)
        elif rest.strip():
            kept.append(rest.rstrip() + line[len(line.rstrip("\r\n")) :])
    return "".join(kept)


def _region_with_code_outside_markers(
    original: str,
    region: tuple[int, int, int, int],
    patch_code: str,
    patch_region: tuple[int, int, int, int],
) -> Optional[str]:
    """Region content for a rewrite whose EVOLVE markers moved inward.

    Models sometimes move the markers of a full rewrite, for example below
    the imports or into a function body. Text before the rewrite's START
    line beyond the original's fixed header, and text after its END line
    ahead of the original's fixed footer, is then code the model wrote for
    the editable region. Returns None when there is no such text.
    """
    start, end, _, _ = region
    patch_start, patch_end, _, _ = patch_region
    header_end = _line_start(original, start)
    header = original[:header_end] if header_end else ""
    footer = original[_line_end(original, end) :]
    patch_start_line = _line_start(patch_code, patch_start)
    before = patch_code[:patch_start_line] if patch_start_line else ""
    after = patch_code[_line_end(patch_code, patch_end) :]

    moved_before = before[len(header) :] if before.startswith(header) else ""
    moved_after = ""
    for fixed in (footer, footer.rstrip("\r\n")):
        candidate = _trim_line_aligned_suffix(after, fixed)
        if candidate is not None:
            moved_after = candidate
            break
    # A rewrite that repeats a marker (the original START on line 1 and
    # another below the imports) has the spare one in the moved text.
    moved_before = _without_markers(moved_before)
    moved_after = _without_markers(moved_after)
    if not (moved_before.strip() or moved_after.strip()):
        return None

    # What stands in front of each END marker on its line: the indentation,
    # a statement the marker trails, or a comment opener EVOLVE_END does not
    # know (`/* EVOLVE-BLOCK-END */`). Between two markers on one line there
    # is only what START's comment holds.
    end_line = _line_start(patch_code, patch_end)
    rewrite_lead = patch_code[end_line:patch_end] if end_line >= patch_start else ""
    original_lead = original[_line_start(original, end) : end]
    if rewrite_lead.strip():
        # The rewrite's END line stays one line, as it does when the markers
        # did not move, so code after it has no place in front of the marker.
        if moved_after.strip():
            return None
        moved_after = ""
    # Indentation is the original's; anything more is the rewrite's, since
    # the original's is part of the region being replaced.
    plain = not (rewrite_lead.strip() or original_lead.strip())
    end_lead = original_lead if plain else rewrite_lead

    inside = patch_code[_line_end(patch_code, patch_start) : end_line]
    body = moved_before + inside + moved_after
    if not body.endswith("\n"):
        body += "\n"
    return original[start : _line_end(original, start)] + body + end_lead


def apply_full_patch(
    patch_str: str,
    original_str: Optional[str] = None,
    patch_dir: Optional[Union[str, Path]] = None,
    original_path: Optional[Union[str, Path]] = None,
    language: str = "python",
    verbose: bool = True,
) -> tuple[str, int, Optional[Path], Optional[str], Optional[str], Optional[Path]]:
    if original_str is None and original_path is None:
        raise ValueError("Either original_str or original_path must be provided")
    if original_str is None:
        if original_path is None:
            raise ValueError("original_path cannot be None")
        og_path = Path(original_path)
        original = og_path.read_text("utf-8")
    else:
        original = original_str

    # Validate language early and derive shared metadata.
    suffix = f".{get_language_extension(language)}"
    language_fences = get_code_fence_languages(language)

    error_message: Optional[str] = None
    # Init with original content and 0 applied patches in case of error
    updated_content: str = original
    num_applied: int = 0
    output_path: Optional[Path] = None

    # Extract code from language fences (accept canonical and common aliases).
    section_start = next(
        (section for section in _REPLY_SECTION.finditer(patch_str) if section["code"]),
        None,
    )
    if section_start is not None:
        extracted_code = _code_section_block(
            patch_str, language_fences, section_start.end()
        )
    else:
        extracted_code = "none"
        for language_fence in language_fences:
            extracted_code = extract_between(
                patch_str,
                f"```{language_fence}",
                "```",
                False,
            )
            if (
                extracted_code is not None
                and not isinstance(extracted_code, dict)
                and extracted_code != "none"
            ):
                break

    # Handle the case where extract_between returns None, dict, or "none"
    if (
        extracted_code is None
        or isinstance(extracted_code, dict)
        or extracted_code == "none"
    ):
        error_message = "Could not extract code from patch string"
        return original, 0, None, error_message, None, None

    patch_code = str(extracted_code)

    if patch_dir is not None:
        patch_dir = Path(patch_dir)
        patch_dir.mkdir(parents=True, exist_ok=True)
        # Store the raw patch content
        patch_path = patch_dir / "rewrite.txt"
        patch_path.write_text(patch_code, "utf-8")

    try:
        # Scan original once (preserving exact match objects so markerless and
        # single-marker paths never re-scan `original`).
        mutable_regions = _mutable_regions_with_matches(original)

        if not mutable_regions:
            # No EVOLVE-BLOCK regions found, treat as error for full patch
            msg = "No EVOLVE-BLOCK regions found in original content"
            error_message = msg
            return original, 0, None, error_message, None, None

        # Use C-accelerated substring checks before running regexes on patch_code.
        patch_has_start = (
            "EVOLVE-BLOCK-START" in patch_code
            and EVOLVE_START.search(patch_code) is not None
        )
        patch_has_end = (
            "EVOLVE-BLOCK-END" in patch_code
            and EVOLVE_END.search(patch_code) is not None
        )
        patch_has_both = patch_has_start and patch_has_end
        patch_has_none = not patch_has_start and not patch_has_end

        if patch_has_both:
            patch_mutable_regions = _mutable_regions_with_matches(patch_code)
            if not patch_mutable_regions:
                error_message = (
                    "EVOLVE-BLOCK markers in patch are not properly ordered "
                    "(no mutable region found)"
                )
                return original, 0, None, error_message, None, None

            if has_block_comments(language):
                marker_err = validate_evolve_markers(patch_code, language)
                if marker_err is not None:
                    return original, 0, None, marker_err, None, None

            # Patch contains both EVOLVE-BLOCK markers, assemble in O(N) via list join.
            parts: list[str] = []
            last_end = 0
            for i, region in enumerate(mutable_regions):
                start, end, _, _ = region
                # Add immutable part before this mutable range
                parts.append(original[last_end:start])

                # Get corresponding mutable content from patch
                if i < len(patch_mutable_regions):
                    patch_region = patch_mutable_regions[i]
                    patch_start, patch_end, _, _ = patch_region
                    replacement_content = patch_code[patch_start:patch_end]
                    if len(mutable_regions) == len(patch_mutable_regions) == 1:
                        replacement_content = (
                            _region_with_code_outside_markers(
                                original,
                                region,
                                patch_code,
                                patch_region,
                            )
                            or replacement_content
                        )
                else:
                    # Not enough mutable regions in patch, keep original
                    replacement_content = original[start:end]

                parts.append(replacement_content)
                last_end = end

            # Add remaining immutable content after last mutable range
            parts.append(original[last_end:])
            updated_content = "".join(parts)
        elif patch_has_none:
            # Patch doesn't contain EVOLVE-BLOCK markers
            # Assume entire patch content should replace all mutable regions
            if len(mutable_regions) == 1:
                # Single mutable region. If the patch appears to be a full-file
                # rewrite that omitted EVOLVE markers, safely extract only the
                # content intended for the evolve block by matching immutable
                # prefix/suffix from the original file.
                start, end, start_match, end_match = mutable_regions[0]
                start_m_start = start_match.start()
                end_m_end = end_match.end()

                # Immutable portions that remain outside the evolve block
                immutable_prefix = original[:start]
                immutable_suffix = original[end:]

                # Also compute the portions strictly outside the marker lines
                # to detect full-file patches that omitted EVOLVE markers.
                prefix_outside = original[:start_m_start]
                suffix_outside = original[end_m_end:]

                # Heuristic: if patch includes the same immutable prefix/suffix
                # outside the markers, treat the middle part as the evolve-block
                # replacement. Be tolerant to a missing trailing newline in the
                # footer while requiring a line boundary at the footer start.
                trimmed_mid: Optional[str] = None
                if patch_code.startswith(prefix_outside):
                    for sfx in (suffix_outside, suffix_outside.rstrip("\r\n")):
                        trimmed = _trim_line_aligned_suffix(patch_code, sfx)
                        if trimmed is not None:
                            trimmed_mid = trimmed[len(prefix_outside) :]
                            break

                if trimmed_mid is not None:
                    replacement_content = trimmed_mid
                    # Ensure marker boundaries stay on their own lines.
                    # Add a leading newline only if there is a START marker.
                    if (
                        immutable_prefix
                        and replacement_content
                        and not replacement_content.startswith("\n")
                    ):
                        replacement_content = "\n" + replacement_content
                    # Add a trailing newline only if there is an END marker.
                    if (
                        immutable_suffix
                        and replacement_content
                        and not replacement_content.endswith("\n")
                    ):
                        replacement_content = replacement_content + "\n"
                    updated_content = (
                        immutable_prefix + replacement_content + immutable_suffix
                    )
                else:
                    # Otherwise, assume the patch_code represents only the
                    # evolve-block payload and insert it directly between markers.
                    # Ensure proper newline handling around the patch content.
                    payload = patch_code
                    if (
                        immutable_prefix
                        and payload
                        and not payload.startswith("\n")
                    ):
                        payload = "\n" + payload
                    if immutable_suffix and payload and not payload.endswith("\n"):
                        payload = payload + "\n"
                    updated_content = immutable_prefix + payload + immutable_suffix
            else:
                # Multiple EVOLVE-BLOCK regions found, ambiguous without markers
                error_message = (
                    "Multiple EVOLVE-BLOCK regions found but patch "
                    "doesn't specify which to replace"
                )
                return original, 0, None, error_message, None, None
        else:
            # Patch contains exactly one marker (START xor END).
            # Only safe to apply when original has a single evolve region.
            if len(mutable_regions) != 1:
                error_message = (
                    "Patch contains only one EVOLVE-BLOCK marker, but the original "
                    f"has {len(mutable_regions)} editable regions; cannot determine target"
                )
                return original, 0, None, error_message, None, None

            # Single target region in original
            start, end, start_match, end_match = mutable_regions[0]
            start_m_start = start_match.start()
            end_m_end = end_match.end()
            immutable_prefix = original[:start]
            immutable_suffix = original[end:]

            # Compute outside-of-markers prefix/suffix from original
            prefix_outside = original[:start_m_start]
            suffix_outside = original[end_m_end:]

            # Extract payload based on which single marker is present in patch
            if patch_has_start and not patch_has_end:
                m = EVOLVE_START.search(patch_code)
                payload = patch_code[m.end() :] if m else patch_code
                # Trim footer if the patch included it on a line boundary
                for sfx in (suffix_outside, suffix_outside.rstrip("\r\n")):
                    trimmed = _trim_line_aligned_suffix(payload, sfx)
                    if trimmed is not None:
                        payload = trimmed
                        break
            elif patch_has_end and not patch_has_start:
                m = next(
                    _iter_marker_matches(patch_code, "EVOLVE-BLOCK-END", EVOLVE_END),
                    None,
                )
                payload = patch_code[: m.start()] if m else patch_code
                # Trim header if the patch included it
                for pfx in (prefix_outside, prefix_outside.rstrip("\r\n")):
                    if pfx and payload.startswith(pfx):
                        payload = payload[len(pfx) :]
                        break
            else:
                payload = patch_code

            # Normalize newlines so markers remain on their own lines
            if immutable_prefix and payload and not payload.startswith("\n"):
                payload = "\n" + payload
            if immutable_suffix and payload and not payload.endswith("\n"):
                payload = payload + "\n"

            updated_content = immutable_prefix + payload + immutable_suffix

        num_applied = 1

    except Exception as e:
        error_message = f"Error applying full patch: {str(e)}"
        return original, 0, None, error_message, None, None

    # Validate marker placement in the assembled candidate. Block-comment
    # languages (Wolfram, Markdown) can silently fail when both markers end
    # up inside a single comment, hiding the body from the evaluator. The
    # fix-mode loop surfaces the returned error back to the LLM.
    marker_err = validate_evolve_markers(updated_content, language)
    if marker_err is not None:
        if verbose:
            logger.info(f"Rejecting full patch: {marker_err}")
        return original, 0, None, marker_err, None, None

    # If successful, proceed to write files if patch_dir is specified
    if patch_dir is not None:
        # Store the original string as a backup file
        backup_path = patch_dir / f"original{suffix}"
        backup_path.write_text(original, "utf-8")

        # Write the updated file
        output_path = patch_dir / f"main{suffix}"
        output_path.write_text(updated_content, "utf-8")

        # Write the git diff if requested
        diff_path = patch_dir / "edit.diff"
        write_git_diff(
            original,
            updated_content,
            filename=backup_path.name,
            out_path=diff_path,
        )
        patch_txt = diff_path.read_text("utf-8")
        # Print the patch file
        if verbose:
            logger.info(f"Patch file written to: {diff_path}")
            logger.info(f"Patch file content:\n{patch_txt}")
        return (
            updated_content,
            num_applied,
            output_path,
            error_message,
            patch_txt,
            diff_path,
        )
    else:
        return updated_content, num_applied, None, error_message, None, None
