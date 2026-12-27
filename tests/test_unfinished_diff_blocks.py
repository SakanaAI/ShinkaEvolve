import pytest

from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.edit.apply_diff import PatchError, apply_diff_patch, apply_search_replace

ORIGINAL = """# EVOLVE-BLOCK-START
def score():
    return 1


limit = 10
# EVOLVE-BLOCK-END
"""

CALL_HELPER = """<<<<<<< SEARCH
    return 1
=======
    return helper(1)
>>>>>>> REPLACE

"""

ADD_HELPER = """<<<<<<< SEARCH
limit = 10
=======
limit = 10


def helper(x):
    return x + limit
>>>>>>> REPLACE"""

UNCLOSED = CALL_HELPER.replace(">>>>>>> REPLACE", "")

HALF_EDITS = {
    "ends in the SEARCH line": CALL_HELPER + "<<<<<<< SEAR",
    "ends in the SEARCH text": CALL_HELPER + "  <<<<<<< SEARCH\nlimit",
    "ends in the REPLACE text": CALL_HELPER + ADD_HELPER[:-20],
    "ends in the REPLACE line": CALL_HELPER + ADD_HELPER[:-1],
    "no separator": CALL_HELPER + ADD_HELPER.replace("=======\n", ""),
    "no separator before next block": CALL_HELPER.replace("=======\n", "") + ADD_HELPER,
    "no separator or REPLACE line before next block": UNCLOSED.replace("=======\n", "")
    + ADD_HELPER,
    "no REPLACE line": UNCLOSED + ADD_HELPER,
    "tag on the first line": f"<DIFF>{CALL_HELPER}{ADD_HELPER[:-1]}",
    "tag on the first line, no REPLACE text or line": "<DIFF>"
    + UNCLOSED.replace("    return helper(1)\n", "")
    + ADD_HELPER,
    "colon after SEARCH, no REPLACE line": UNCLOSED
    + ADD_HELPER.replace("SEARCH", "SEARCH:"),
    "six brackets, ends in the REPLACE line": CALL_HELPER + ADD_HELPER[1:-1],
}

COMPLETE_EDITS = {
    "new text and last line sent twice": CALL_HELPER
    + CALL_HELPER[CALL_HELPER.index("=======") :]
    + ADD_HELPER,
    "sentence that ends in SEARCH": f"{CALL_HELPER}{ADD_HELPER}\nUse <<<<<<< SEARCH\n",
    "conflict marker as the last line": CALL_HELPER
    + ADD_HELPER.replace("\n>>>>>>>", "\n\n\nCONFLICT = '''\n<<<<<<< HEAD\n>>>>>>>"),
}


def _apply(patch: str, original: str = ORIGINAL) -> tuple[str, int, str | None]:
    code, num_applied, _, error, _, _ = apply_diff_patch(
        patch_str=patch, original_str=original, verbose=False
    )
    return code, num_applied, error


@pytest.mark.parametrize("reply", HALF_EDITS.values(), ids=HALF_EDITS)
def test_an_edit_with_an_unfinished_block_is_rejected_as_a_whole(reply: str) -> None:
    code, num_applied, error = _apply(reply)

    assert (code, num_applied) == (ORIGINAL, 0)
    assert error is not None and "1 of 2" in error and "=======" in error


@pytest.mark.parametrize("reply", COMPLETE_EDITS.values(), ids=COMPLETE_EDITS)
def test_complete_blocks_are_applied(reply: str) -> None:
    code, num_applied, error = _apply(reply)

    assert (num_applied, error) == (2, None)
    assert "return helper(1)" in code and "def helper(x):" in code


@pytest.mark.parametrize(
    ("marker", "replacement"),
    [
        ("<<<<<<< SEARCH", "<<<<<<< SEARCH\nexact old lines"),
        (">>>>>>> REPLACE", "exact old lines"),
    ],
    ids=["SEARCH line", "REPLACE line"],
)
def test_a_program_that_contains_edit_markers_takes_complete_edits_only(
    marker: str, replacement: str
) -> None:
    program = f"""# EVOLVE-BLOCK-START
FORMAT = '''
{marker}
old lines
'''
# EVOLVE-BLOCK-END
"""
    patch = f"""<<<<<<< SEARCH
{marker}
old lines
=======
{replacement}
>>>>>>> REPLACE"""

    code, _, error = _apply(patch, program)
    assert error is None
    assert "exact old lines" in code

    code, _, error = _apply(f"{patch}\n\n{ADD_HELPER[:-1]}", program)
    assert error is not None
    assert code == program


def test_an_unfinished_block_is_reported_as_a_patch_that_does_not_apply() -> None:
    _, _, error = _apply(ADD_HELPER[:-1])
    runner = object.__new__(ShinkaEvolveRunner)

    failure_class = runner._classify_failed_proposal(
        failure_stage="proposal", failure_reason=error or "No changes applied"
    )

    assert failure_class == "patch_apply_failed"


def test_unfinished_block_before_complete_block_is_rejected_even_when_non_strict() -> (
    None
):
    patch = CALL_HELPER + UNCLOSED.replace("=======\n", "") + ADD_HELPER

    with pytest.raises(PatchError, match="2 of 3"):
        apply_search_replace(patch, ORIGINAL, strict=False)
