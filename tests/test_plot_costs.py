"""The cumulative cost lines must add up when programs have no meta_cost."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from shinka.plots import plot_costs, plot_evals_performance


def _run_df(with_meta: bool) -> pd.DataFrame:
    # Parallel jobs finish out of order, so generation 2 is stored before 1.
    programs = [
        {"generation": 0, "api_costs": 0.0},
        {"generation": 2, "api_costs": 2.0},
        {"generation": 1, "api_costs": 1.0},
        {"generation": 3, "api_costs": 4.0},
    ]
    if with_meta:
        # Only the program that triggers a meta summary is charged for it.
        programs[1]["meta_cost"] = 0.5
    df = pd.DataFrame(programs).assign(
        embed_cost=0.0, novelty_cost=0.0, correct=True, combined_score=0.5
    )
    return df.assign(id=df["generation"].astype(str), parent_id=None)


@pytest.mark.parametrize(
    "with_meta, expected",
    [(True, [0.0, 1.0, 3.5, 7.5]), (False, [0.0, 1.0, 3.0, 7.0])],
)
@pytest.mark.parametrize(
    "plot, line_label",
    [(plot_costs, "Total Cost"), (plot_evals_performance, "Cumulative Cost")],
)
def test_cost_line_is_the_running_total(plot, line_label, with_meta, expected):
    plt.switch_backend("Agg")
    fig, _ = plot(_run_df(with_meta))
    try:
        lines = [line for axis in fig.axes for line in axis.lines]
        (line,) = [
            line for line in lines if str(line.get_label()).startswith(line_label)
        ]
        assert list(line.get_xdata()) == [0, 1, 2, 3]
        assert list(line.get_ydata()) == pytest.approx(expected)
    finally:
        plt.close(fig)
