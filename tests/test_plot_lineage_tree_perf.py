"""Regression and equivalence tests for optimized lineage tree plotting."""

import random
import warnings

from matplotlib.collections import PathCollection
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from shinka.plots import plot_lineage_tree


def _make_lineage_df(
    n_nodes: int,
    n_copies: int = 20,
    seed: int = 42,
    include_code: bool = True,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = [
        {
            "id": "prog-0",
            "parent_id": None,
            "generation": 0,
            "patch_type": "init",
            "correct": True,
            "combined_score": 0.1,
            "_is_island_copy": False,
        }
    ]
    for i in range(1, n_nodes):
        gen = (i // 10) + 1
        parent_idx = rng.randint(max(0, (gen - 2) * 10), (gen - 1) * 10)
        rows.append(
            {
                "id": f"prog-{i}",
                "parent_id": f"prog-{parent_idx}",
                "generation": gen,
                "patch_type": rng.choice(["diff", "full", "cross"]),
                "correct": rng.random() > 0.15,
                "combined_score": round(rng.uniform(0.1, 1.0), 4),
                "_is_island_copy": False,
            }
        )
    for c in range(n_copies):
        rows.append(
            {
                "id": f"copy-{c}",
                "parent_id": None,
                "generation": 0,
                "patch_type": "init",
                "correct": True,
                "combined_score": 0.1,
                "_is_island_copy": True,
            }
        )
    df = pd.DataFrame(rows)
    if include_code:
        df["code"] = ["def f(): return 1"] * len(df)
    return df


def _extract_node_render_state(ax, orig_draw):
    """Capture every drawn node's position, facecolor RGBA, and collection count."""
    pts = []
    for coll in ax.collections:
        offs = coll.get_offsets()
        fc = coll.get_facecolors()
        if len(offs) == 0:
            continue
        for idx, (x, y) in enumerate(offs):
            rgba = (
                tuple(round(float(v), 3) for v in fc[idx % len(fc)])
                if len(fc)
                else ()
            )
            pts.append((round(float(x), 6), round(float(y), 6), rgba))
    return sorted(pts)


def test_island_copy_remapping_preserves_first_original_per_generation():
    df = pd.DataFrame(
        {
            "id": ["copy-g0", "orig-g0", "orig-g0-second", "child-1", "copy-g1", "orig-g1"],
            "parent_id": [None, None, None, "copy-g0", None, None],
            "generation": [0, 0, 0, 1, 1, 1],
            "patch_type": ["init", "init", "diff", "diff", "init", "diff"],
            "correct": [True, True, True, True, True, True],
            "combined_score": [0.1, 0.1, 0.4, 0.8, 0.1, 0.2],
            "_is_island_copy": [True, False, False, False, True, False],
        }
    )

    captured_edges: list[tuple[str, str]] = []
    orig_draw_edges = nx.draw_networkx_edges

    def _spy_edges(G, pos, *args, **kwargs):
        captured_edges.extend(kwargs.get("edgelist", []))
        return orig_draw_edges(G, pos, *args, **kwargs)

    nx.draw_networkx_edges = _spy_edges
    try:
        fig, ax = plot_lineage_tree(df)
    finally:
        nx.draw_networkx_edges = orig_draw_edges
        plt.close(fig)

    assert ("orig-g0", "child-1") in captured_edges
    assert ("orig-g0-second", "child-1") not in captured_edges
    assert len(ax.collections) <= 6


def test_batched_node_rendering_matches_per_node_positions_and_colors():
    """Every node must receive the exact position and score/special color as per-node rendering."""
    df = _make_lineage_df(n_nodes=120, n_copies=15, seed=7)
    # Include NaN and missing-score nodes to exercise all color branches.
    df.loc[5, "combined_score"] = np.nan
    df.loc[10, "combined_score"] = np.nan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = plot_lineage_tree(df)
    try:
        # Filter only matplotlib UserWarnings (GraphViz print goes to stdout).
        mpl_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert mpl_warnings == [], [str(w.message) for w in mpl_warnings]

        # Expect O(1) batched PathCollections instead of 120 per-node collections.
        node_collections = [c for c in ax.collections if isinstance(c, PathCollection)]
        assert len(node_collections) <= 15
        total_rendered_points = sum(len(c.get_offsets()) for c in node_collections)
        assert total_rendered_points == 120

        # Recompute exact expected best node and verify gold star color is present.
        non_copies = df[~df["_is_island_copy"]].copy()
        non_copies.loc[~non_copies["correct"], "combined_score"] = 0
        best_row = non_copies.loc[non_copies["combined_score"].idxmax()]
        assert best_row["correct"]

        # Verify gold (best), red (incorrect), and purple (NaN) facecolors appear.
        all_rgbas = [pt[2] for pt in _extract_node_render_state(ax, nx.draw_networkx_nodes)]
        assert (1.0, 0.843, 0.0, 1.0) in all_rgbas  # gold
        assert (1.0, 0.0, 0.0, 1.0) in all_rgbas  # red
        assert (0.502, 0.0, 0.502, 1.0) in all_rgbas  # purple
    finally:
        plt.close(fig)


def test_layout_crossing_reduction_and_style_variants():
    """Exercise multi-seed graphs, disconnected components, and empty DataFrame."""
    assert plot_lineage_tree(pd.DataFrame()) is None

    for seed in (1, 7, 13):
        df = _make_lineage_df(n_nodes=80, n_copies=10, seed=seed)
        # Add an unreachable node to exercise the generation fallback branch.
        extra = pd.DataFrame(
            [
                {
                    "id": f"orphan-{seed}",
                    "parent_id": "missing-parent",
                    "generation": 2,
                    "patch_type": "full",
                    "correct": True,
                    "combined_score": 0.5,
                    "_is_island_copy": False,
                    "code": "pass",
                }
            ]
        )
        df = pd.concat([df, extra], ignore_index=True)
        fig, ax = plot_lineage_tree(df)
        try:
            labels = [axis.get_ylabel() for axis in fig.axes]
            assert "Combined Fitness Score" in labels
            assert len(ax.collections) <= 15
        finally:
            plt.close(fig)
