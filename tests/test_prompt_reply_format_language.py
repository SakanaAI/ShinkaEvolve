"""A reply that follows the format in the system prompt is applied."""

import pytest

from shinka.core import sampler
from shinka.database import Program
from shinka.edit import apply_full_patch
from shinka.prompts.prompts_full import FULL_SYS_FORMAT_NAMES
from shinka.utils.languages import get_code_fence_languages

SEED = "// EVOLVE-BLOCK-START\n// EVOLVE-BLOCK-END\n"
LANGUAGES = ["rust", "Go", "C++"]


def _assert_shown_format_is_applied(system_prompt: str, language: str) -> None:
    start = system_prompt.index("<CODE>")
    reply = system_prompt[start : system_prompt.index("</CODE>") + len("</CODE>")]
    shown_tag = reply.splitlines()[1].removeprefix("```")
    assert shown_tag in get_code_fence_languages(language)

    _, num_applied, _, error, _, _ = apply_full_patch(
        reply, original_str=SEED, language=language, verbose=False
    )
    assert (num_applied, error) == (1, None)


def _sample_system_prompt(patch_type: str, language: str) -> str:
    program = Program(id="a", code=SEED, correct=True, combined_score=1.0)
    prompt_sampler = sampler.PromptSampler(
        language=language, patch_types=[patch_type], patch_type_probs=[1.0]
    )
    system_prompt, _, _ = prompt_sampler.sample(
        parent=program, archive_inspirations=[program], top_k_inspirations=[]
    )
    return system_prompt


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("variant", sampler.FULL_SYS_FORMATS, ids=FULL_SYS_FORMAT_NAMES)
def test_reply_in_the_full_rewrite_format_is_applied(
    monkeypatch: pytest.MonkeyPatch, variant: str, language: str
) -> None:
    monkeypatch.setattr(sampler, "FULL_SYS_FORMATS", [variant])

    _assert_shown_format_is_applied(_sample_system_prompt("full", language), language)


@pytest.mark.parametrize("language", [*LANGUAGES, " go "])
def test_reply_in_the_crossover_format_is_applied(language: str) -> None:
    _assert_shown_format_is_applied(_sample_system_prompt("cross", language), language)


@pytest.mark.parametrize("language", LANGUAGES)
def test_reply_in_the_fix_format_is_applied(language: str) -> None:
    program = Program(id="a", code=SEED, correct=False)
    system_prompt, _, _ = sampler.PromptSampler(language=language).sample_fix(program)

    _assert_shown_format_is_applied(system_prompt, language)


def test_reply_in_another_language_is_refused() -> None:
    updated, num_applied, _, error, _, _ = apply_full_patch(
        "```Goose\nvar x = 1\n```", original_str=SEED, language="Go", verbose=False
    )

    assert (updated, num_applied) == (SEED, 0)
    assert error == "Could not extract code from patch string"
