"""The lineage tree must draw on every matplotlib version the package allows."""

import matplotlib.pyplot as plt
import pandas as pd

from shinka.plots import plot_lineage_tree


def test_lineage_tree_draws_scored_programs():
    frame = pd.DataFrame(
        {
            "id": ["seed", "best", "other"],
            "parent_id": [None, "seed", "seed"],
            "generation": [0, 1, 2],
            "patch_type": ["init", "full", "diff"],
            "correct": [True, True, True],
            "combined_score": [0.1, 0.9, 0.5],
        }
    )

    plt.switch_backend("Agg")
    fig, _ = plot_lineage_tree(frame)
    try:
        labels = [axis.get_ylabel() for axis in fig.axes]
        assert "Combined Fitness Score" in labels
    finally:
        plt.close(fig)
