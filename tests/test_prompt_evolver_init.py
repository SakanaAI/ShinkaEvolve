import pytest

from shinka.core.prompt_evolver import AsyncSystemPromptEvolver, SystemPromptEvolver


@pytest.mark.parametrize(
    "evolver_cls", [SystemPromptEvolver, AsyncSystemPromptEvolver]
)
class TestPromptEvolverInit:
    def test_default_patch_types_and_probs(self, evolver_cls):
        evolver = evolver_cls(llm_client=object())
        assert evolver.patch_types == ["diff", "full"]
        assert evolver.patch_type_probs == pytest.approx([0.7, 0.3])
        assert evolver._sample_patch_type() in {"diff", "full"}

    @pytest.mark.parametrize(
        ("patch_types", "expected_probs"),
        [
            (["diff"], [1.0]),
            (["full"], [1.0]),
            (["diff", "full", "diff"], [0.35, 0.3, 0.35]),
        ],
    )
    def test_single_or_custom_patch_types_default_probs(
        self, evolver_cls, patch_types, expected_probs
    ):
        evolver = evolver_cls(llm_client=object(), patch_types=patch_types)
        assert evolver.patch_types == patch_types
        assert evolver.patch_type_probs == pytest.approx(expected_probs)
        assert sum(evolver.patch_type_probs) == pytest.approx(1.0)

    def test_empty_patch_types_raises(self, evolver_cls):
        with pytest.raises(ValueError, match="patch_types"):
            evolver_cls(llm_client=object(), patch_types=[])

    @pytest.mark.parametrize("bad_type", ["invalid", "rewrite"])
    def test_invalid_patch_type_raises(self, evolver_cls, bad_type):
        with pytest.raises(ValueError, match="Invalid patch type"):
            evolver_cls(llm_client=object(), patch_types=[bad_type])

    def test_mismatched_probs_length_raises(self, evolver_cls):
        with pytest.raises(ValueError, match="same length"):
            evolver_cls(
                llm_client=object(),
                patch_types=["diff"],
                patch_type_probs=[0.5, 0.5],
            )

    @pytest.mark.parametrize(
        "bad_probs",
        [[], [0.0, 0.0], [-0.2, 1.2], [float("nan"), 1.0], [float("inf"), 1.0]],
    )
    def test_invalid_probs_raise(self, evolver_cls, bad_probs):
        with pytest.raises(ValueError, match="patch_type_probs"):
            evolver_cls(llm_client=object(), patch_type_probs=bad_probs)

    def test_unnormalized_probs_are_normalized(self, evolver_cls):
        evolver = evolver_cls(
            llm_client=object(),
            patch_types=["diff", "full"],
            patch_type_probs=[2.0, 6.0],
        )
        assert evolver.patch_type_probs == pytest.approx([0.25, 0.75])
