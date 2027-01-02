import matplotlib.pyplot as plt
import pandas as pd
from typing import Optional, Tuple, List
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np
from .plot_evals import _wrap_text


def _descending_key(col: np.ndarray) -> np.ndarray:
    """Return an order-reversing sort key for any finite numeric 1D array.

    Uses bitwise NOT for integer dtypes so INT_MIN / INT_MAX never overflow
    under unary negation while preserving exact 64-bit ordering.
    """
    if np.issubdtype(col.dtype, np.integer):
        return ~col
    return -col


def _pareto_mask_2d(finite_points: np.ndarray) -> np.ndarray:
    """Exact O(N log N) vectorized Pareto mask for finite 2D maximization points."""
    n = finite_points.shape[0]
    if n <= 1:
        return np.ones(n, dtype=bool)

    # Sort by objective 0 descending, then objective 1 descending.
    order = np.lexsort(
        (_descending_key(finite_points[:, 1]), _descending_key(finite_points[:, 0]))
    )
    xs = finite_points[order, 0]
    ys = finite_points[order, 1]

    # Running maximum of y strictly before each position (across earlier x-groups).
    # Index 0 is always unbeaten, so initializing prev_max_y[0] = ys[0] keeps the
    # native dtype (works for integer as well as floating-point arrays).
    prev_max_y = np.empty(n, dtype=ys.dtype)
    prev_max_y[0] = ys[0]
    prev_max_y[1:] = np.maximum.accumulate(ys[:-1])

    # Inclusive running maximum of y across all positions up to k.
    group_best_y = np.maximum.accumulate(ys)

    is_new_x = np.empty(n, dtype=bool)
    is_new_x[0] = True
    is_new_x[1:] = xs[1:] != xs[:-1]
    group_id = np.cumsum(is_new_x) - 1

    # A group leader is unbeaten iff its y strictly exceeds every earlier x-group's y
    # (the very first group is always unbeaten, even when ys[0] is the dtype minimum).
    beats_prev = ys > prev_max_y
    beats_prev[0] = True

    unbeaten_group = np.maximum.accumulate(np.where(beats_prev, group_id, -1))
    sorted_keep = (ys == group_best_y) & (unbeaten_group == group_id)

    mask = np.empty(n, dtype=bool)
    mask[order] = sorted_keep
    return mask


def _dominated_by_matrix(
    dominators: np.ndarray, candidates: np.ndarray
) -> np.ndarray:
    """Return bool vector of `candidates` dominated by at least one row in `dominators`.

    Assumes `dominators` and `candidates` share no identical rows so `all(d >= c)`
    implies `any(d > c)`.
    """
    dim = dominators.shape[1]
    ge = dominators[:, 0:1] >= candidates[:, 0]
    for d in range(1, dim):
        ge &= dominators[:, d : d + 1] >= candidates[:, d]
        if not ge.any():
            return np.zeros(candidates.shape[0], dtype=bool)
    return ge.any(axis=0)


def _filter_dominated_by(
    candidates: np.ndarray, dominators: np.ndarray
) -> np.ndarray:
    """Return bool mask of `candidates` NOT dominated by any point in `dominators`.

    Both inputs must contain distinct finite rows so `all(d >= c)` implies `any(d > c)`.
    """
    n_cand = candidates.shape[0]
    if n_cand == 0:
        return np.empty(0, dtype=bool)
    n_dom = dominators.shape[0]
    if n_dom == 0:
        return np.ones(n_cand, dtype=bool)

    if n_dom * n_cand <= 32768:
        return ~_dominated_by_matrix(dominators, candidates)

    alive = np.ones(n_cand, dtype=bool)
    dom_block = 128
    cand_t = candidates.T  # (dim, n_cand)
    dom_t = dominators.T  # (dim, n_dom)

    for start in range(0, n_dom, dom_block):
        alive_idx = np.flatnonzero(alive)
        if alive_idx.size == 0:
            break
        end = min(start + dom_block, n_dom)
        if dom_t[0, start] < cand_t[0, alive_idx[-1]]:
            break
        dom = _dominated_by_matrix(dom_t[:, start:end], cand_t[:, alive_idx])
        if dom.any():
            sub_alive = alive[alive_idx]
            sub_alive[dom] = False
            alive[alive_idx] = sub_alive
    return alive


def _pareto_mask_nd(finite_points: np.ndarray) -> np.ndarray:
    """Exact vectorized batch-pruned skyline for finite D>=3 maximization points."""
    n, dim = finite_points.shape
    if n <= 1:
        return np.ones(n, dtype=bool)

    # Sort lexicographically descending so no later point can dominate an earlier one.
    order = np.lexsort(tuple(_descending_key(finite_points[:, d]) for d in range(dim - 1, -1, -1)))
    sorted_pts = finite_points[order]

    # Deduplicate adjacent identical rows in O(N * D) instead of O(N log N) void-sort.
    is_first = np.empty(n, dtype=bool)
    is_first[0] = True
    is_first[1:] = np.any(sorted_pts[1:] != sorted_pts[:-1], axis=1)

    num_unique = int(np.count_nonzero(is_first))
    if num_unique <= 1:
        return np.ones(n, dtype=bool)

    sorted_unique = sorted_pts[is_first]
    unique_keep = np.zeros(num_unique, dtype=bool)
    unique_keep[0] = True

    # Preallocated amortized-O(1) buffer for the active Pareto frontier.
    cap = min(num_unique, 128)
    front_buf = np.empty((cap, dim), dtype=sorted_unique.dtype)
    front_buf[0] = sorted_unique[0]
    front_len = 1

    def _append_front(rows: np.ndarray) -> None:
        nonlocal cap, front_buf, front_len
        k = rows.shape[0]
        needed = front_len + k
        if needed > cap:
            new_cap = max(cap * 2, needed)
            new_buf = np.empty((new_cap, dim), dtype=front_buf.dtype)
            new_buf[:front_len] = front_buf[:front_len]
            front_buf = new_buf
            cap = new_cap
        front_buf[front_len:needed] = rows
        front_len = needed

    # Process in cache-resident blocks: first prune intra-block dominated points
    # in one SIMD matrix comparison, then filter only the block's survivors
    # against the running frontier.
    block_size = 256
    for start in range(1, num_unique, block_size):
        chunk = sorted_unique[start : min(start + block_size, num_unique)]
        m = chunk.shape[0]
        if m > 1:
            # Intra-block dominance (rows are unique so diagonal is excluded).
            c_t = chunk.T
            ge = c_t[0, :, None] >= c_t[0, None, :]
            for d in range(1, dim):
                ge &= c_t[d, :, None] >= c_t[d, None, :]
                if not ge.any():
                    break
            if ge.any():
                np.fill_diagonal(ge, False)
                local_keep = ~ge.any(axis=0)
            else:
                local_keep = np.ones(m, dtype=bool)
            survivors_idx = np.flatnonzero(local_keep)
        else:
            survivors_idx = np.array([0], dtype=np.intp)

        if front_len > 0:
            not_dom = _filter_dominated_by(chunk[survivors_idx], front_buf[:front_len])
            final_idx = survivors_idx[not_dom]
        else:
            final_idx = survivors_idx

        if final_idx.size > 0:
            unique_keep[start + final_idx] = True
            _append_front(chunk[final_idx])

    # Propagate each unique representative's Pareto status to all its exact duplicates.
    rep_unique_idx = np.cumsum(is_first) - 1
    mask = np.empty(n, dtype=bool)
    mask[order] = unique_keep[rep_unique_idx]
    return mask


# Helper function to identify Pareto-optimal points
# Assumes higher values are better for all metrics
def get_pareto_mask(points: np.ndarray) -> np.ndarray:
    """
    Finds the Pareto-efficient points. Assumes all objectives are
    to be maximized. A point is Pareto efficient if it is not
    dominated by any other point. Point A dominates point B if A is
    at least as good as B on all objectives, and strictly better
    than B on at least one objective.

    :param points: An (n_points, n_objectives) NumPy array.
    :return: A (n_points, ) boolean NumPy array indicating Pareto optimality.
    """
    pts = np.asarray(points)
    num_points = pts.shape[0]
    if num_points <= 1:
        return np.ones(num_points, dtype=bool)
    num_objectives = pts.shape[1]
    if num_objectives == 0:
        return np.ones(num_points, dtype=bool)
    if num_objectives == 1:
        col = pts[:, 0]
        finite = ~np.isnan(col)
        mask = np.ones(num_points, dtype=bool)
        if finite.any():
            mask[finite] = col[finite] == np.max(col[finite])
        return mask

    # Any point with a NaN objective cannot dominate or be dominated under IEEE-754
    # comparisons (`NaN >= x` and `x >= NaN` are both False), so it is always kept.
    finite_mask = ~np.isnan(pts).any(axis=1)
    is_pareto = np.ones(num_points, dtype=bool)
    if not finite_mask.all():
        if not finite_mask.any():
            return is_pareto
        finite_indices = np.flatnonzero(finite_mask)
        finite_pts = pts[finite_indices]
        if num_objectives == 2:
            is_pareto[finite_indices] = _pareto_mask_2d(finite_pts)
        else:
            is_pareto[finite_indices] = _pareto_mask_nd(finite_pts)
        return is_pareto

    if num_objectives == 2:
        return _pareto_mask_2d(pts)
    return _pareto_mask_nd(pts)


def _place_pareto_annotations_with_connections(
    ax, pareto_df, x_col, y_col, x_maximize=True
):
    """
    Place patch name annotations for Pareto points using adjustText for
    optimal positioning. Deduplicates based on coordinates and patch_name
    to avoid multiple annotations for the same point.
    """
    # Force axis limits to be updated after any inversion
    ax.figure.canvas.draw_idle()

    annotations = []

    # Deduplicate based on coordinates and patch_name to avoid multiple
    # annotations for the same program point (e.g., island copies)
    unique_points = {}
    for _, row in pareto_df.iterrows():
        patch_name_val = str(row.get("patch_name", ""))
        if (
            pd.notna(patch_name_val)
            and patch_name_val != ""
            and patch_name_val not in ["nan", "none"]
        ):
            x_pos = float(row[x_col])
            y_pos = float(row[y_col])

            # Create a key based on coordinates and patch name
            key = (x_pos, y_pos, patch_name_val)

            # Only keep the first occurrence of each unique point
            if key not in unique_points:
                unique_points[key] = row

    # Now create annotations for unique points only
    for (x_pos, y_pos, patch_name_val), row in unique_points.items():
        # Wrap long patch names
        patch_name_to_plot = _wrap_text(patch_name_val, max_length=12)

        # Calculate initial offset position based on x_maximize
        # Use smaller, more conservative offsets to stay within bounds
        x_range = abs(ax.get_xlim()[1] - ax.get_xlim()[0])
        y_range = abs(ax.get_ylim()[1] - ax.get_ylim()[0])

        # Get axis limits for constraint checking
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()

        if x_maximize:
            # For maximization, place labels to the left (worse direction)
            x_offset = -x_range * 0.15  # Reduced from 0.3 to 0.15
        else:
            # For minimization, place labels to the right (worse direction)
            x_offset = x_range * 0.15  # Reduced from 0.3 to 0.15

        # Calculate proposed text position
        text_x = x_pos + x_offset
        text_y = y_pos

        # Ensure text position stays within bounds with margin
        margin_x = x_range * 0.05  # 5% margin
        margin_y = y_range * 0.05  # 5% margin

        text_x = max(x_min + margin_x, min(x_max - margin_x, text_x))
        text_y = max(y_min + margin_y, min(y_max - margin_y, text_y))

        # Create annotation with constrained position
        annotation = ax.annotate(
            patch_name_to_plot,
            xy=(x_pos, y_pos),  # Point to connect arrow to
            xytext=(text_x, text_y),  # Constrained text position
            fontsize=20,
            fontweight="bold",
            color="darkgreen",
            bbox=dict(
                boxstyle="round,pad=0.3",
                fc="lightyellow",
                ec="black",
                alpha=0.7,
            ),
            zorder=4.0,
            arrowprops=dict(
                arrowstyle="->",
                shrinkA=5,
                shrinkB=5,
                # connectionstyle="arc3,rad=0.4",
                color="black",
                linewidth=3,  # Make arrow thick
            ),
        )
        annotations.append(annotation)

    # Simple grid-based positioning to avoid overlaps completely
    if annotations:
        # Set clipping on annotations to ensure they don't extend beyond axes
        for annotation in annotations:
            annotation.set_clip_on(True)

        # Sort annotations by x-coordinate of their data points for consistent ordering
        annotations_with_points = []
        for annotation in annotations:
            # Get the xy position (data point) from the annotation
            xy_pos = annotation.xy
            annotations_with_points.append((xy_pos[0], annotation))

        # Sort by x-coordinate
        annotations_with_points.sort(key=lambda x: x[0])

        # Position annotations close to points but with smart vertical spacing
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()
        x_range = x_max - x_min
        y_range = y_max - y_min

        # Create vertical slots to prevent overlaps
        n_annotations = len(annotations_with_points)

        # Calculate vertical spacing for labels
        label_zone_height = y_range * 0.6  # Use 60% of plot height for labels
        label_zone_bottom = y_min + y_range * 0.15  # Start 15% from bottom

        if n_annotations > 1:
            y_spacing = label_zone_height / (n_annotations - 1)
        else:
            y_spacing = 0

        # Position each annotation
        for i, (data_x, annotation) in enumerate(annotations_with_points):
            # Get the original data point position
            data_point_x, data_point_y = annotation.xy

            # Calculate y position in the vertical slot system
            if n_annotations == 1:
                label_y = label_zone_bottom + label_zone_height / 2
            else:
                label_y = label_zone_bottom + i * y_spacing

            # Position horizontally close to the data point but with some offset
            if x_maximize:
                # For maximization, place labels to the left
                label_x = data_point_x - x_range * 0.03
            else:
                # For minimization, place labels to the right
                label_x = data_point_x + x_range * 0.03

            # Ensure labels stay within bounds
            margin_x = x_range * 0.05
            margin_y = y_range * 0.05

            label_x = data_point_x - min(x_range * 0.03, margin_x)
            # + max(x_min + margin_x, min(x_max - margin_x, label_x))
            label_y = max(y_min + margin_y, min(y_max - margin_y, label_y))

            # Set the new position
            annotation.set_position((label_x, label_y))


def plot_pareto_curve(
    df: pd.DataFrame,
    x_variable: str,
    y_variable: str,
    x_maximize: bool = True,
    y_maximize: bool = True,
    x_lim: Optional[Tuple[float, float]] = None,
    y_lim: Optional[Tuple[float, float]] = None,
    title: str = "Pareto Front Analysis",
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    fig: Optional[Figure] = None,
    ax: Optional[Axes] = None,
    annotate: bool = True,
    scatter_improvements_only: bool = False,
):
    """
    Plots a 2D Pareto front with lineage connections, aiming for
    clarity and aesthetics. Axes are inverted as needed so that better
    is always higher and to the right.

    Args:
        df: DataFrame containing program data with metrics
        x_variable: Name of the column for x-axis metric
        y_variable: Name of the column for y-axis metric
        x_maximize: If True, higher x values are better
        y_maximize: If True, higher y values are better
        x_lim: Optional tuple of (min, max) for x-axis limits
        y_lim: Optional tuple of (min, max) for y-axis limits
        title: Plot title
        xlabel: Label for x-axis (defaults to x_variable if not provided)
        ylabel: Label for y-axis (defaults to y_variable if not provided)
        fig: Optional existing figure to plot on
        ax: Optional existing axes to plot on
        annotate: If True, annotate Pareto points with patch names.
            If False, no annotations are shown.
        scatter_improvements_only: If True, only plot Pareto-optimal points
            and the Pareto front line. If False, plot all points.
    """
    x_metric_col_name, y_metric_col_name = x_variable, y_variable

    # Set labels
    if xlabel is None:
        xlabel = x_variable.replace("_", " ").title()
    if ylabel is None:
        ylabel = y_variable.replace("_", " ").title()

    # Determine axis labels
    final_xlabel = xlabel if xlabel is not None else x_metric_col_name
    final_ylabel = ylabel if ylabel is not None else y_metric_col_name

    required_plotting_cols = [x_metric_col_name, y_metric_col_name]
    missing_metrics = [col for col in required_plotting_cols if col not in df.columns]
    if missing_metrics:
        raise ValueError(
            f"DataFrame missing required metric columns: {missing_metrics}"
        )

    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=(12, 9))

    if x_lim is not None:
        ax.set_xlim(x_lim)
    if y_lim is not None:
        ax.set_ylim(*y_lim)

    df_plot = df.copy()

    if "correct" in df_plot.columns:
        try:
            df_plot["correct"] = df_plot["correct"].astype(bool)
        except Exception as e:
            print(
                f"Warning: Could not convert 'correct' column to boolean: "
                f"{e}. Using as is."
            )

        original_row_count = len(df_plot)
        df_plot = df_plot[df_plot["correct"]]
        if len(df_plot) < original_row_count:
            print(
                f"Filtered to {len(df_plot)} 'correct' rows from "
                f"{original_row_count} total."
            )
        if df_plot.empty:
            print("No 'correct' points found to plot.")
            ax.set_title(title, fontsize=32, fontweight="bold", pad=15)
            ax.set_xlabel(final_xlabel, fontsize=25, fontweight="bold", labelpad=15)
            ax.set_ylabel(final_ylabel, fontsize=25, fontweight="bold", labelpad=15)
            ax.grid(
                True, linestyle=":", alpha=0.9, color="lightgray"
            )  # User preference for grid alpha
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if fig:
                fig.tight_layout()
            return fig, ax
    else:
        print("Warning: 'correct' column not found. Plotting all points.")

    for col in [x_variable, y_variable]:
        df_plot[col] = pd.to_numeric(df_plot[col], errors="coerce")
    df_plot = df_plot.dropna(subset=[x_variable, y_variable])
    ax.tick_params(axis="both", which="major", labelsize=20)
    if df_plot.empty:
        print("No data to plot after processing metric columns.")
        ax.set_title(title, fontsize=32, fontweight="bold", pad=15)
        ax.set_xlabel(final_xlabel, fontsize=25, fontweight="bold", labelpad=15)
        ax.set_ylabel(final_ylabel, fontsize=25, fontweight="bold", labelpad=15)
        ax.grid(
            True, linestyle=":", alpha=0.9, color="lightgray"
        )  # User preference for grid alpha
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if fig:
            fig.tight_layout()
        return fig, ax

    # Prepare metric values for Pareto calculation
    # Invert values for minimization objectives so higher is always better
    metric_values = df_plot[[x_variable, y_variable]].values.copy()
    if not x_maximize:
        metric_values[:, 0] = -metric_values[:, 0]
    if not y_maximize:
        metric_values[:, 1] = -metric_values[:, 1]

    pareto_mask = get_pareto_mask(metric_values)
    df_plot["is_pareto"] = pareto_mask

    pareto_df = df_plot[df_plot["is_pareto"]].copy()
    non_pareto_df = df_plot[~df_plot["is_pareto"]].copy()

    # Plot non-Pareto points (unless scatter_improvements_only is True)
    if not scatter_improvements_only and not non_pareto_df.empty:
        ax.scatter(
            non_pareto_df[x_metric_col_name],
            non_pareto_df[y_metric_col_name],
            color="dimgray",
            s=100,
            alpha=1.0,
            zorder=1,
            label="Dominated/Other",
        )

    # Plot Pareto points on top
    if not pareto_df.empty:
        # Use different styling when scatter_improvements_only is True
        if scatter_improvements_only:
            marker_style = "*"
            marker_size = 250
            marker_color = "red"
        else:
            marker_style = "o"
            marker_size = 200
            marker_color = "orangered"

        ax.scatter(
            pareto_df[x_metric_col_name],
            pareto_df[y_metric_col_name],
            color=marker_color,
            s=marker_size,
            alpha=1.0,
            marker=marker_style,
            edgecolor="black",
            linewidth=1,
            zorder=3,
            # label="Pareto Optimal",
        )
    # Draw connections for Pareto frontier
    if not pareto_df.empty and len(pareto_df) > 1:
        # Sort Pareto points by x-coordinate to form proper frontier
        pareto_sorted = pareto_df.sort_values(x_metric_col_name)

        # Connect consecutive points along the sorted frontier
        x_coords = pareto_sorted[x_metric_col_name].values
        y_coords = pareto_sorted[y_metric_col_name].values

        ax.plot(
            x_coords,
            y_coords,
            color="red",
            linewidth=4,
            alpha=0.7,
            zorder=2,
        )

    # Invert axes BEFORE annotations if needed so better is always higher
    # and to the right
    if not x_maximize:
        ax.invert_xaxis()
    if not y_maximize:
        ax.invert_yaxis()

    # Annotate Pareto points with patch names using optimization
    if annotate and not pareto_df.empty and "patch_name" in pareto_df.columns:
        _place_pareto_annotations_with_connections(
            ax, pareto_df, x_metric_col_name, y_metric_col_name, x_maximize
        )

    ax.set_xlabel(final_xlabel, fontsize=30, fontweight="bold", labelpad=15)
    ax.set_ylabel(final_ylabel, fontsize=30, fontweight="bold", labelpad=15)
    ax.set_title(title, fontsize=40, fontweight="bold", pad=15)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), loc="best", fontsize=25)

    ax.grid(
        True, linestyle=":", alpha=0.9, color="lightgray"
    )  # User preference for grid alpha
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if fig:
        fig.tight_layout()
    return fig, ax


def plot_pareto_compare(
    dfs: List[pd.DataFrame],
    labels: List[str],
    x_variable: str,
    y_variable: str,
    x_maximize: bool = True,
    y_maximize: bool = True,
    x_lim: Optional[Tuple[float, float]] = None,
    y_lim: Optional[Tuple[float, float]] = None,
    title: str = "Pareto Front Analysis",
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    fig: Optional[Figure] = None,
    ax: Optional[Axes] = None,
    colors: Optional[List[str]] = None,
):
    """
    Plots comparison of Pareto fronts from multiple runs.

    Args:
        dfs: List of DataFrames with columns for x_variable and y_variable
        labels: List of labels for each dataset
        x_variable: Column name for x-axis
        y_variable: Column name for y-axis
        x_maximize: If True, higher x values are better
        y_maximize: If True, higher y values are better
        x_lim: Optional tuple for x-axis limits
        y_lim: Optional tuple for y-axis limits
        title: Plot title
        xlabel: Label for x-axis (defaults to x_variable name)
        ylabel: Label for y-axis (defaults to y_variable name)
        fig: Optional existing figure
        ax: Optional existing axes
        colors: Optional list of colors for each dataset

    Returns:
        Tuple of (figure, axes)
    """
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=(20, 10))

    # Default colors if not provided
    if colors is None:
        colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]

    # Set labels
    if xlabel is None:
        xlabel = x_variable.replace("_", " ").title()
    if ylabel is None:
        ylabel = y_variable.replace("_", " ").title()

    for idx, (df, label) in enumerate(zip(dfs, labels)):
        color = colors[idx % len(colors)]

        # Filter for valid data
        df_filtered = df[df[x_variable].notna() & df[y_variable].notna()].copy()
        try:
            df_filtered["correct"] = df_filtered["correct"].astype(bool)
        except Exception as e:
            print(
                f"Warning: Could not convert 'correct' column to boolean: "
                f"{e}. Using as is."
            )

        df_filtered = df_filtered[df_filtered["correct"]]

        if df_filtered.empty:
            continue

        # Extract x and y values
        x_vals = df_filtered[x_variable].values
        y_vals = df_filtered[y_variable].values

        # Adjust signs for minimization objectives
        x_adjusted = x_vals if x_maximize else -x_vals
        y_adjusted = y_vals if y_maximize else -y_vals

        # Stack into points array for Pareto calculation
        points = np.column_stack([x_adjusted, y_adjusted])

        # Get Pareto mask
        pareto_mask = get_pareto_mask(points)
        pareto_df = df_filtered[pareto_mask].copy()

        # Sort Pareto front for connected line
        pareto_df_sorted = pareto_df.sort_values(
            by=x_variable, ascending=not x_maximize
        )

        # Plot Pareto line
        ax.plot(
            pareto_df_sorted[x_variable],
            pareto_df_sorted[y_variable],
            linewidth=3,
            color=color,
            label=f"{label}",
            alpha=0.8,
            zorder=5,
        )

        # Plot Pareto points
        ax.scatter(
            pareto_df[x_variable],
            pareto_df[y_variable],
            s=150,
            color=color,
            marker="*",
            edgecolors="black",
            linewidths=1.5,
            alpha=0.8,
            zorder=6,
        )

    # Set axis limits
    if x_lim is not None:
        ax.set_xlim(x_lim)
    if y_lim is not None:
        ax.set_ylim(y_lim)

    # Invert axes if minimizing
    if not x_maximize:
        ax.invert_xaxis()
    if not y_maximize:
        ax.invert_yaxis()

    # Customize plot
    ax.set_xlabel(xlabel, fontsize=30, weight="bold")
    ax.set_ylabel(ylabel, fontsize=30, weight="bold", labelpad=25)
    ax.set_title(title, fontsize=40, weight="bold")
    ax.tick_params(axis="both", which="major", labelsize=20)
    ax.grid(True, linestyle=":", alpha=0.9, color="lightgray")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add legend
    ax.legend(fontsize=25, loc="best")

    if fig:
        fig.tight_layout()

    return fig, ax
