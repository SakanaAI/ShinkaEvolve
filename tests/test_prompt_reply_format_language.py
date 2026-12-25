"""A reply that follows the format in the system prompt is applied."""

import pytest

from shinka.core import sampler
from shinka.database import Program
from shinka.edit import apply_full_patch
from shinka.prompts.prompts_full import FULL_SYS_FORMAT_NAMES

SEED = "// EVOLVE-BLOCK-START\n// EVOLVE-BLOCK-END\n"


def _apply_shown_format(patch_type: str, language: str) -> tuple[int, str | None]:
    program = Program(id="a", code=SEED, correct=True, combined_score=1.0)
    prompt_sampler = sampler.PromptSampler(
        language=language, patch_types=[patch_type], patch_type_probs=[1.0]
    )
    system_prompt, _, _ = prompt_sampler.sample(
        parent=program, archive_inspirations=[program], top_k_inspirations=[]
    )
    start = system_prompt.index("<CODE>")
    reply = system_prompt[start : system_prompt.index("</CODE>") + len("</CODE>")]

    _, num_applied, _, error, _, _ = apply_full_patch(
        reply, original_str=SEED, language=language, verbose=False
    )
    return num_applied, error


@pytest.mark.parametrize("language", ["rust", "Go"])
@pytest.mark.parametrize("variant", sampler.FULL_SYS_FORMATS, ids=FULL_SYS_FORMAT_NAMES)
def test_reply_in_the_full_rewrite_format_is_applied(
    monkeypatch: pytest.MonkeyPatch, variant: str, language: str
) -> None:
    monkeypatch.setattr(sampler, "FULL_SYS_FORMATS", [variant])

    assert _apply_shown_format("full", language) == (1, None)


@pytest.mark.parametrize("language", ["rust", "Go"])
def test_reply_in_the_crossover_format_is_applied(language: str) -> None:
    assert _apply_shown_format("cross", language) == (1, None)
