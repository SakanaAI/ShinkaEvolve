"""Regression and edge-case tests for full-patch boundary trimming, marker ordering, and validation."""

from shinka.edit.apply_full import _code_section_block, apply_full_patch
from shinka.edit.marker_validation import validate_evolve_markers


def _wrap_code(code: str, lang: str = "python") -> str:
    return f"<NAME>\nrewrite\n</NAME>\n\n<CODE>\n```{lang}\n{code}```\n</CODE>"


def test_single_start_marker_does_not_trim_footer_mid_line():
    original = (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 1\n"
        "# EVOLVE-BLOCK-END main()\n"
    )
    # Comment ends with ' main()' which matches suffix_outside.rstrip('\r\n'),
    # but does NOT start on a line boundary — must not be sliced mid-comment.
    patch = _wrap_code(
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 2  # keep main()\n"
    )
    updated, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=patch, original_str=original, language="python", verbose=False
    )

    assert error is None
    assert num_applied == 1
    assert updated == (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 2  # keep main()\n"
        "# EVOLVE-BLOCK-END main()\n"
    )


def test_single_start_marker_trims_line_aligned_footer():
    original = (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 1\n"
        "# EVOLVE-BLOCK-END\n"
        "main()\n"
    )
    patch = _wrap_code(
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 2\n"
        "main()\n"
    )
    updated, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=patch, original_str=original, language="python", verbose=False
    )

    assert error is None
    assert num_applied == 1
    assert updated == (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 2\n"
        "# EVOLVE-BLOCK-END\n"
        "main()\n"
    )


def test_markerless_full_rewrite_does_not_trim_footer_mid_line():
    original = (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 1\n"
        "# EVOLVE-BLOCK-END main()\n"
    )
    patch = _wrap_code("def f():\n    return 2  # keep main()\n")
    updated, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=patch, original_str=original, language="python", verbose=False
    )

    assert error is None
    assert num_applied == 1
    assert updated == (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    return 2  # keep main()\n"
        "# EVOLVE-BLOCK-END main()\n"
    )


def test_misordered_markers_in_patch_return_error_instead_of_silent_noop():
    original = "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
    patch = _wrap_code("# EVOLVE-BLOCK-END\nx = 2\n# EVOLVE-BLOCK-START\n")

    updated, num_applied, output_path, error, patch_txt, diff_path = apply_full_patch(
        patch_str=patch, original_str=original, language="python", verbose=False
    )

    assert updated == original
    assert num_applied == 0
    assert output_path is None
    assert patch_txt is None
    assert diff_path is None
    assert error is not None
    assert "not properly ordered" in error


def test_multi_block_full_patch_preserves_immutable_segments_in_order():
    original = (
        "H0 = 0\n"
        "# EVOLVE-BLOCK-START\n"
        "A = 1\n"
        "# EVOLVE-BLOCK-END\n"
        "H1 = 1\n"
        "# EVOLVE-BLOCK-START\n"
        "B = 1\n"
        "# EVOLVE-BLOCK-END\n"
        "H2 = 2\n"
        "# EVOLVE-BLOCK-START\n"
        "C = 1\n"
        "# EVOLVE-BLOCK-END\n"
        "END = True\n"
    )
    patch = _wrap_code(
        "H0 = 0\n"
        "# EVOLVE-BLOCK-START\n"
        "A = 10\n"
        "# EVOLVE-BLOCK-END\n"
        "H1 = 1\n"
        "# EVOLVE-BLOCK-START\n"
        "B = 20\n"
        "# EVOLVE-BLOCK-END\n"
        "H2 = 2\n"
        "# EVOLVE-BLOCK-START\n"
        "C = 30\n"
        "# EVOLVE-BLOCK-END\n"
        "END = True\n"
    )
    updated, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=patch, original_str=original, language="python", verbose=False
    )

    assert error is None
    assert num_applied == 1
    assert updated == original.replace("A = 1", "A = 10").replace("B = 1", "B = 20").replace("C = 1", "C = 30")


def test_validate_evolve_markers_line_and_block_comment_contracts():
    valid_py = "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
    assert validate_evolve_markers(valid_py, "python") is None

    missing_end = "# EVOLVE-BLOCK-START\nx = 1\n"
    err = validate_evolve_markers(missing_end, "python")
    assert err is not None
    assert "No EVOLVE-BLOCK-END marker found" in err

    missing_both = "x = 1\n"
    err_both = validate_evolve_markers(missing_both, "python")
    assert err_both is not None
    assert "No EVOLVE-BLOCK-START marker found" in err_both
    assert "No EVOLVE-BLOCK-END marker found" in err_both

    # Block-comment language must still reject malformed marker lines even when both substrings exist.
    bad_wl = "(* EVOLVE-BLOCK-START\nsolve[] := 1;\nEVOLVE-BLOCK-END *)\n"
    err_wl = validate_evolve_markers(bad_wl, "wolfram")
    assert err_wl is not None
    assert "Line 1: malformed EVOLVE-BLOCK-START marker" in err_wl
    assert "Line 3: malformed EVOLVE-BLOCK-END marker" in err_wl

    good_wl = "(* EVOLVE-BLOCK-START *)\nsolve[] := 1;\n(* EVOLVE-BLOCK-END *)\n"
    assert validate_evolve_markers(good_wl, "wolfram") is None


def test_code_section_block_handles_start_offset_and_inner_fences():
    tail = "\n```python\ndef prompt():\n    return '''\n```text\nhi\n```\n'''\n```\n</CODE>"
    prefixed = "<CODE>" + tail
    assert _code_section_block(prefixed, ("python", "py"), len("<CODE>")) == (
        "def prompt():\n    return '''\n```text\nhi\n```\n'''"
    )
    assert _code_section_block("<CODE>\n```python\nno closing", ("python", "py"), len("<CODE>")) is None
