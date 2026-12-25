import pytest

from shinka.database import Program
from shinka.prompts import perf_str
from shinka.prompts.prompts_prompt_evo import format_top_programs


@pytest.mark.parametrize(
    ("score", "better_score"),
    [
        (2.629093, 2.634292),
        (0.0011, 0.0042),
        (-0.0042, -0.0011),
        (1234567890123456.0, 1234567890123457.0),
    ],
)
@pytest.mark.parametrize("public_metrics", [{}, {"num_circles": 26}])
def test_different_scores_look_different(
    score: float, better_score: float, public_metrics: dict
) -> None:
    assert perf_str(score, public_metrics) != perf_str(better_score, public_metrics)


def test_a_score_without_public_metrics_is_shown_in_full() -> None:
    assert perf_str(0.97, {}) == "Combined score to maximize: 0.97"


def test_public_metrics_follow_the_score() -> None:
    metrics = {"error": 0.0042, "runs": 3, "stage": "compile"}

    assert perf_str(1.5, metrics) == (
        "Combined score to maximize: 1.5\nerror: 0.0042; runs: 3; stage: compile"
    )


def test_prompt_evolution_shows_all_digits() -> None:
    program = Program(
        id="a",
        code="",
        combined_score=0.00112,
        public_metrics={"error": 0.00114, "runs": 3},
    )

    shown = format_top_programs([program])

    assert "**Score**: 0.00112\n**Metrics**: error=0.00114, runs=3\n" in shown
