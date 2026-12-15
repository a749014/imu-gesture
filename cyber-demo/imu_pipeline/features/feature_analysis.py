#!/usr/bin/env python3
"""Feature distribution explorer for the IMU sliding-window feature set.

What this script does
---------------------
* Reads every ``*.csv`` file in ``./features``; blank lines separate samples.
* Draws one figure per feature and saves it as a PNG in ``./features/charts``.
* Assigns one colour per ``MovementId`` (matplotlib ``tab10`` by default) and
  always shows a legend, so a class keeps the same colour in every chart.
* Treats a ``seq_*`` feature (for example ``lin_acc_x``) as ONE feature made of
  400 time samples: the x axis is time, the y axis is the feature value.  All
  groups are plotted; no random subset is taken.
* Treats every column of a ``global_*`` file as one feature: the x axis is the
  group index (row order in the CSV).
* Draws ``global_stage4.csv`` as a class-coloured step curve by default.
* Optionally writes PCA and t-SNE overview charts for each CSV file.

Run with::

    /home/arisa/anaconda3/envs/guanganzhiyi/bin/python features/feature_analysis.py

Every option is controlled by :data:`CONFIG` below.
"""

from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    # Input / output -------------------------------------------------------
    # Paths are resolved relative to this file, so the script can be started
    # from any working directory.
    "feature_dir": Path(__file__).resolve().parent,
    "output_dir": Path(__file__).resolve().parent / "charts",
    # None means "all *.csv files in feature_dir".  A list of names can be
    # used to restrict the run, for example ["global_scalars.csv"].
    "csv_files": None,
    # Remove existing PNG files in output_dir before plotting.
    "clean_output": True,

    # Plot appearance ------------------------------------------------------
    "figsize": (12.0, 6.0),
    "dpi": 150,
    "palette": "tab10",
    # Scatter settings for sequence charts (488k points per chart).
    "seq_point_size": 1.5,
    "seq_point_alpha": 0.12,
    # Scatter settings for global (one point per group) charts.
    "point_size": 14.0,
    "point_alpha": 0.65,
    # "none" | "mean" | "mean_std" | "median_iqr".  Default keeps raw points.
    "stats_overlay": "none",
    # "step" draws class-coloured step segments for global_stage4.csv;
    # "scatter" falls back to the normal scatter style.
    "stage4_style": "step",

    # Data handling --------------------------------------------------------
    "fs_hz": 200.0,
    "skip_all_nan": True,
    # False keeps constant columns, matching the "plot every column" request.
    "skip_constant": False,
    # Testing aids; None disables them.
    "max_groups": None,
    "limit_charts": None,

    # Projections ----------------------------------------------------------
    "run_pca": True,
    "run_tsne": True,
    "tsne_perplexity": 30.0,
    "tsne_max_iter": 1000,
    "tsne_pca_dims": 50,
    "random_state": 42,

    # Miscellaneous --------------------------------------------------------
    "write_manifest": True,
    "verbose": True,
}


# ---------------------------------------------------------------------------
# Data structures and CSV loading
# ---------------------------------------------------------------------------
_SEQ_COLUMN_RE = re.compile(r"^(?P<name>.+)_(?P<index>\d{4})$")


class SequenceFeature(NamedTuple):
    """A time-ordered feature made of several columns of a seq_* CSV file.

    Attributes:
        name: Feature name without the trailing time index (e.g. ``lin_acc_x``).
        time_index: Integer time indices taken from the column names.
        column_index: Zero-based column positions in the value matrix (the
            ``MovementId`` column is excluded).

    Example:
        >>> feature = SequenceFeature("lin_acc_x", np.arange(3), np.arange(3))
        >>> feature.name
        'lin_acc_x'
    """

    name: str
    time_index: np.ndarray
    column_index: np.ndarray


def sanitize_name(name: str) -> str:
    """Convert a CSV column name into a safe PNG file stem.

    Args:
        name: Raw column or feature name.

    Returns:
        A string containing only letters, digits, dots, dashes and underscores.

    Example:
        >>> sanitize_name("lin_acc x/0001")
        'lin_acc_x_0001'
    """

    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", name).strip("_")
    return cleaned or "feature"


def read_feature_table(path: Path) -> Tuple[List[str], np.ndarray]:
    """Read a blank-line separated feature CSV into a numeric matrix.

    The first column is ``MovementId``; every following column is a feature.
    Blank lines are ignored because they only separate gesture groups.

    Args:
        path: CSV file to read.

    Returns:
        A tuple ``(header, data)`` where ``header[0] == "MovementId"`` and
        ``data`` has shape ``(n_groups, n_columns)``.

    Raises:
        ValueError: If the file is empty, a row width differs from the header,
            or a cell is not numeric.

    Example:
        >>> header, data = read_feature_table(Path("features/global_events.csv"))
        >>> header[0]
        'MovementId'
    """

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path}: file is empty")
        header = [cell.strip() for cell in header]
        rows: List[List[str]] = []
        line_number = 1
        for row in reader:
            line_number += 1
            if not row or not any(cell.strip() for cell in row):
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"{path}:{line_number}: expected {len(header)} columns, "
                    f"found {len(row)}"
                )
            rows.append(row)

    if not rows:
        raise ValueError(f"{path}: no data rows")

    try:
        data = np.asarray(
            [[float(cell) for cell in row] for row in rows], dtype=np.float64
        )
    except ValueError as exc:
        raise ValueError(f"{path}: non-numeric cell ({exc})") from exc

    if not np.all(np.isfinite(data[:, 0])):
        raise ValueError(f"{path}: MovementId column contains non-finite values")
    integral = np.rint(data[:, 0])
    if not np.allclose(data[:, 0], integral, rtol=0.0, atol=1e-9):
        raise ValueError(f"{path}: MovementId column is not integral")
    data[:, 0] = integral

    return header, data


def parse_sequence_features(header: List[str]) -> List[SequenceFeature]:
    """Group time-indexed columns such as ``lin_acc_x_0000`` by feature name.

    Args:
        header: Full CSV header, including ``MovementId`` at position 0.

    Returns:
        One :class:`SequenceFeature` per distinct prefix, in first-seen order.

    Raises:
        ValueError: If a seq_* column does not follow ``<name>_<4 digits>``.

    Example:
        >>> parse_sequence_features(["MovementId", "jerk_x_0000", "jerk_x_0001"])[0].name
        'jerk_x'
    """

    grouped: Dict[str, List[Tuple[int, int]]] = {}
    unmatched: List[str] = []
    for column, name in enumerate(header[1:]):
        match = _SEQ_COLUMN_RE.match(name)
        if match is None:
            unmatched.append(name)
            continue
        grouped.setdefault(match.group("name"), []).append(
            (int(match.group("index")), column)
        )

    if unmatched:
        preview = ", ".join(unmatched[:5])
        raise ValueError(
            f"sequence file has {len(unmatched)} non-indexed columns: {preview}"
        )

    features: List[SequenceFeature] = []
    for name, pairs in grouped.items():
        pairs.sort(key=lambda item: item[0])
        features.append(
            SequenceFeature(
                name=name,
                time_index=np.asarray([pair[0] for pair in pairs], dtype=np.int64),
                column_index=np.asarray([pair[1] for pair in pairs], dtype=np.int64),
            )
        )
    return features


# ---------------------------------------------------------------------------
# Colours, legends and axis styling
# ---------------------------------------------------------------------------
def build_color_map(classes: List[int], palette: str) -> Dict[int, Tuple[float, ...]]:
    """Map every MovementId to a stable colour from a matplotlib palette.

    Args:
        classes: Sorted MovementId values.
        palette: Matplotlib colormap name, normally ``tab10``.

    Returns:
        Dictionary ``{MovementId: RGBA tuple}``.

    Example:
        >>> colors = build_color_map([1, 2, 3], "tab10")
        >>> len(colors)
        3
    """

    colormap = plt.get_cmap(palette)
    available = getattr(colormap, "N", 256)
    if len(classes) > available:
        print(
            f"warning: {len(classes)} classes exceed the {available} colours of "
            f"{palette!r}; colours will wrap around"
        )
    return {movement: colormap(i % available) for i, movement in enumerate(classes)}


def class_legend_handles(
    classes: List[int], colors: Dict[int, Tuple[float, ...]]
) -> List[Line2D]:
    """Build legend proxies so every chart shows all MovementId colours.

    Args:
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.

    Returns:
        A list of :class:`matplotlib.lines.Line2D` handles for ``ax.legend``.

    Example:
        >>> handles = class_legend_handles([1, 2], build_color_map([1, 2], "tab10"))
        >>> [handle.get_label() for handle in handles]
        ['MovementId 1', 'MovementId 2']
    """

    return [
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=6,
            markerfacecolor=colors[movement],
            markeredgecolor="none",
            label=f"MovementId {movement}",
        )
        for movement in classes
    ]


def finish_axes(
    ax: plt.Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
) -> None:
    """Apply titles, labels, grid and legend shared by all chart types.

    Args:
        ax: Target axes.
        title: Figure title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.

    Returns:
        None.  The axes is modified in place.

    Example:
        >>> fig, ax = plt.subplots()
        >>> finish_axes(ax, "demo", "x", "y", [1], {1: "C0"})
        >>> ax.get_xlabel()
        'x'
    """

    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(
        handles=class_legend_handles(classes, colors),
        loc="upper right",
        ncol=2 if len(classes) > 6 else 1,
        fontsize=7,
        framealpha=0.9,
    )
    ax.margins(x=0.01, y=0.03)


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    """Save a figure as a white-background PNG and release its memory.

    Args:
        fig: Figure to write.
        path: Destination PNG path.
        dpi: Output resolution.

    Returns:
        None.  The file is written and the figure is closed.

    Example:
        >>> fig, ax = plt.subplots()
        >>> save_figure(fig, Path("/tmp/example.png"), 150)  # doctest: +SKIP
    """

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Statistical overlays (disabled by default)
# ---------------------------------------------------------------------------
def overlay_global_stats(
    ax: plt.Axes,
    values: np.ndarray,
    groups: np.ndarray,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
    mode: str,
) -> None:
    """Draw per-class horizontal statistics on a group-index scatter chart.

    Args:
        ax: Target axes.
        values: One-dimensional feature values, one per group.
        groups: MovementId for each value.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.
        mode: One of ``mean``, ``mean_std`` or ``median_iqr``.

    Returns:
        None.  Lines and bands are added to the axes.

    Example:
        >>> fig, ax = plt.subplots()
        >>> overlay_global_stats(ax, np.arange(4.0), np.array([1, 1, 2, 2]),
        ...                      [1, 2], {1: "C0", 2: "C1"}, "mean")
    """

    if mode == "none":
        return
    for movement in classes:
        sample = values[groups == movement]
        sample = sample[np.isfinite(sample)]
        if sample.size == 0:
            continue
        color = colors[movement]
        if mode in ("mean", "mean_std"):
            mean = float(sample.mean())
            if mode == "mean_std":
                std = float(sample.std(ddof=0))
                ax.axhspan(mean - std, mean + std, color=color, alpha=0.07, linewidth=0)
            ax.axhline(mean, color=color, linewidth=1.0, alpha=0.9)
        elif mode == "median_iqr":
            q25, median, q75 = np.percentile(sample, [25.0, 50.0, 75.0])
            ax.axhspan(q25, q75, color=color, alpha=0.07, linewidth=0)
            ax.axhline(median, color=color, linewidth=1.0, alpha=0.9)
        else:
            raise ValueError(f"unknown stats overlay mode: {mode!r}")


def overlay_sequence_stats(
    ax: plt.Axes,
    values: np.ndarray,
    groups: np.ndarray,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
    times: np.ndarray,
    mode: str,
) -> None:
    """Draw per-class mean or median curves on a sequence chart.

    Args:
        ax: Target axes.
        values: Matrix of shape ``(n_groups, n_times)``.
        groups: MovementId for each row of ``values``.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.
        times: Time axis in seconds, length ``n_times``.
        mode: One of ``mean``, ``mean_std`` or ``median_iqr``.

    Returns:
        None.  Curves and bands are added to the axes.

    Example:
        >>> fig, ax = plt.subplots()
        >>> overlay_sequence_stats(ax, np.zeros((4, 3)), np.array([1, 1, 2, 2]),
        ...                        [1, 2], {1: "C0", 2: "C1"}, np.arange(3), "mean")
    """

    if mode == "none":
        return
    for movement in classes:
        stack = values[groups == movement]
        if stack.size == 0:
            continue
        color = colors[movement]
        if mode in ("mean", "mean_std"):
            mean_curve = np.nanmean(stack, axis=0)
            ax.plot(times, mean_curve, color=color, linewidth=1.2)
            if mode == "mean_std":
                std_curve = np.nanstd(stack, axis=0)
                ax.fill_between(
                    times,
                    mean_curve - std_curve,
                    mean_curve + std_curve,
                    color=color,
                    alpha=0.10,
                    linewidth=0,
                )
        elif mode == "median_iqr":
            p25, p50, p75 = np.nanpercentile(stack, [25.0, 50.0, 75.0], axis=0)
            ax.fill_between(times, p25, p75, color=color, alpha=0.10, linewidth=0)
            ax.plot(times, p50, color=color, linewidth=1.2)
        else:
            raise ValueError(f"unknown stats overlay mode: {mode!r}")


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def plot_global_scatter(
    path: Path,
    dataset: str,
    feature: str,
    values: np.ndarray,
    groups: np.ndarray,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
    config: dict,
) -> int:
    """Plot one global feature against group index, coloured by MovementId.

    Args:
        path: Destination PNG path.
        dataset: CSV stem used in the title and file name.
        feature: Column name being plotted.
        values: One-dimensional feature values.
        groups: MovementId for each value.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.
        config: Global :data:`CONFIG` dictionary.

    Returns:
        Number of points drawn.

    Example:
        >>> cfg = dict(CONFIG, output_dir=Path("/tmp"))
        >>> plot_global_scatter(Path("/tmp/x.png"), "global_events", "zcr_hz",
        ...                     np.arange(6.0), np.array([1, 1, 2, 2, 3, 3]),
        ...                     [1, 2, 3], build_color_map([1, 2, 3], "tab10"), cfg)
        6
    """

    fig, ax = plt.subplots(figsize=config["figsize"], dpi=config["dpi"])
    x_values = np.arange(values.size, dtype=np.float64)
    for movement in classes:
        mask = groups == movement
        if not np.any(mask):
            continue
        ax.scatter(
            x_values[mask],
            values[mask],
            s=config["point_size"],
            alpha=config["point_alpha"],
            color=colors[movement],
            linewidths=0,
            rasterized=True,
        )
    overlay_global_stats(
        ax, values, groups, classes, colors, config["stats_overlay"]
    )
    finish_axes(
        ax,
        f"{dataset} :: {feature}",
        "Group index (CSV row order)",
        "Feature value",
        classes,
        colors,
    )
    save_figure(fig, path, config["dpi"])
    return int(values.size)


def plot_sequence_scatter(
    path: Path,
    dataset: str,
    feature: str,
    values: np.ndarray,
    groups: np.ndarray,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
    times: np.ndarray,
    config: dict,
) -> int:
    """Plot a 400-sample sequence feature with time on the x axis.

    Every group contributes one point per time sample.  All groups are used;
    no random sampling is performed.

    Args:
        path: Destination PNG path.
        dataset: CSV stem used in the title and file name.
        feature: Sequence name (e.g. ``lin_acc_x``).
        values: Matrix of shape ``(n_groups, n_times)``.
        groups: MovementId for each row of ``values``.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.
        times: Time axis in seconds, length ``n_times``.
        config: Global :data:`CONFIG` dictionary.

    Returns:
        Number of points drawn.

    Example:
        >>> cfg = dict(CONFIG, output_dir=Path("/tmp"))
        >>> plot_sequence_scatter(Path("/tmp/s.png"), "seq_jerk", "jerk_x",
        ...                       np.zeros((4, 3)), np.array([1, 1, 2, 2]),
        ...                       [1, 2], build_color_map([1, 2], "tab10"),
        ...                       np.arange(3) / 200.0, cfg)
        12
    """

    fig, ax = plt.subplots(figsize=config["figsize"], dpi=config["dpi"])
    x_full = np.broadcast_to(times, values.shape)
    for movement in classes:
        mask = groups == movement
        if not np.any(mask):
            continue
        ax.scatter(
            x_full[mask].ravel(),
            values[mask].ravel(),
            s=config["seq_point_size"],
            alpha=config["seq_point_alpha"],
            color=colors[movement],
            linewidths=0,
            rasterized=True,
        )
    overlay_sequence_stats(
        ax, values, groups, classes, colors, times, config["stats_overlay"]
    )
    finish_axes(
        ax,
        f"{dataset} :: {feature}",
        "Time (s)",
        "Feature value",
        classes,
        colors,
    )
    if times.size > 1:
        ax.set_xlim(float(times[0]), float(times[-1]))
    save_figure(fig, path, config["dpi"])
    return int(values.size)


def plot_step_feature(
    path: Path,
    dataset: str,
    feature: str,
    values: np.ndarray,
    groups: np.ndarray,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
    config: dict,
) -> int:
    """Draw one global_stage4 feature as a class-coloured step curve.

    The curve uses ``where="post"`` semantics: each group keeps its value
    until the next group starts.  Horizontal and vertical segments inherit the
    MovementId colour of the group they belong to, so the legend still maps
    colours to classes.

    Args:
        path: Destination PNG path.
        dataset: CSV stem used in the title and file name.
        feature: Column name being plotted.
        values: One-dimensional feature values.
        groups: MovementId for each value.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.
        config: Global :data:`CONFIG` dictionary.

    Returns:
        Number of data points represented by the step curve.

    Example:
        >>> cfg = dict(CONFIG, output_dir=Path("/tmp"))
        >>> plot_step_feature(Path("/tmp/st.png"), "global_stage4", "stage1_rms_am",
        ...                   np.arange(5.0), np.array([1, 1, 2, 2, 2]),
        ...                   [1, 2], build_color_map([1, 2], "tab10"), cfg)
        5
    """

    fig, ax = plt.subplots(figsize=config["figsize"], dpi=config["dpi"])
    x_values = np.arange(values.size, dtype=np.float64)
    segments: List[List[Tuple[float, float]]] = []
    segment_colors: List[Tuple[float, ...]] = []
    for i in range(values.size - 1):
        if not (np.isfinite(values[i]) and np.isfinite(values[i + 1])):
            continue
        color = colors[groups[i]]
        segments.append(
            [(x_values[i], values[i]), (x_values[i + 1], values[i])]
        )
        segment_colors.append(color)
        segments.append(
            [(x_values[i + 1], values[i]), (x_values[i + 1], values[i + 1])]
        )
        segment_colors.append(color)

    if segments:
        collection = LineCollection(
            segments, colors=segment_colors, linewidths=0.9, alpha=0.9
        )
        ax.add_collection(collection)

    finite = values[np.isfinite(values)]
    if finite.size:
        low, high = float(finite.min()), float(finite.max())
        pad = (high - low) * 0.05 if high > low else 0.5
        ax.set_ylim(low - pad, high + pad)
    if values.size > 1:
        ax.set_xlim(-0.5, values.size - 0.5)

    overlay_global_stats(
        ax, values, groups, classes, colors, config["stats_overlay"]
    )
    finish_axes(
        ax,
        f"{dataset} :: {feature} (step)",
        "Group index (CSV row order)",
        "Feature value",
        classes,
        colors,
    )
    save_figure(fig, path, config["dpi"])
    return int(values.size)


# ---------------------------------------------------------------------------
# PCA / t-SNE overview charts
# ---------------------------------------------------------------------------
def prepare_projection_matrix(
    values: np.ndarray, config: dict
) -> Optional[np.ndarray]:
    """Impute non-finite values and drop constant columns before projections.

    Args:
        values: Raw matrix of shape ``(n_groups, n_features)``.
        config: Global :data:`CONFIG` dictionary.

    Returns:
        A finite matrix with constant columns removed, or ``None`` when no
        usable column remains.

    Example:
        >>> prepare_projection_matrix(np.array([[1.0, 2.0], [3.0, 2.0]]),
        ...                           CONFIG).shape
        (2, 1)
    """

    matrix = values.astype(np.float64, copy=True)
    matrix[~np.isfinite(matrix)] = np.nan
    if np.any(np.isnan(matrix)):
        column_median = np.nanmedian(matrix, axis=0)
        column_median = np.where(np.isfinite(column_median), column_median, 0.0)
        rows, cols = np.where(np.isnan(matrix))
        matrix[rows, cols] = column_median[cols]
    std = matrix.std(axis=0)
    matrix = matrix[:, std > 0]
    if matrix.shape[1] == 0:
        return None
    return matrix


def plot_projection(
    path: Path,
    coordinates: np.ndarray,
    groups: np.ndarray,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
    config: dict,
    title: str,
    xlabel: str,
    ylabel: str,
) -> int:
    """Scatter a two-dimensional projection coloured by MovementId.

    Args:
        path: Destination PNG path.
        coordinates: Array of shape ``(n_groups, 2)``.
        groups: MovementId for each row.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.
        config: Global :data:`CONFIG` dictionary.
        title: Chart title.
        xlabel: X-axis label.
        ylabel: Y-axis label.

    Returns:
        Number of points drawn.

    Example:
        >>> cfg = dict(CONFIG, output_dir=Path("/tmp"))
        >>> plot_projection(Path("/tmp/p.png"), np.array([[0.0, 1.0], [1.0, 0.0]]),
        ...                 np.array([1, 2]), [1, 2],
        ...                 build_color_map([1, 2], "tab10"), cfg,
        ...                 "demo", "PC 1", "PC 2")
        2
    """

    fig, ax = plt.subplots(figsize=config["figsize"], dpi=config["dpi"])
    for movement in classes:
        mask = groups == movement
        if not np.any(mask):
            continue
        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=20,
            alpha=0.75,
            color=colors[movement],
            linewidths=0,
            rasterized=True,
        )
    finish_axes(ax, title, xlabel, ylabel, classes, colors)
    save_figure(fig, path, config["dpi"])
    return int(coordinates.shape[0])


def run_projections(
    out_dir: Path,
    dataset: str,
    values: np.ndarray,
    groups: np.ndarray,
    classes: List[int],
    colors: Dict[int, Tuple[float, ...]],
    config: dict,
) -> List[Tuple[str, str, str, int, str]]:
    """Write PCA and t-SNE overview charts for one feature CSV file.

    Args:
        out_dir: Directory that receives the PNG files.
        dataset: CSV stem used in titles and file names.
        values: Feature matrix of shape ``(n_groups, n_features)``.
        groups: MovementId for each row.
        classes: Sorted MovementId values.
        colors: Colour map returned by :func:`build_color_map`.
        config: Global :data:`CONFIG` dictionary.

    Returns:
        Manifest rows as ``(dataset, feature, style, n_points, chart_path)``.

    Example:
        >>> run_projections(Path("/tmp"), "demo", np.random.rand(20, 5),
        ...                 np.ones(20, dtype=int), [1],
        ...                 build_color_map([1], "tab10"),
        ...                 dict(CONFIG, run_tsne=False))  # doctest: +SKIP
    """

    if not (config["run_pca"] or config["run_tsne"]):
        return []

    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("warning: scikit-learn is not installed; skipping PCA/t-SNE")
        return []

    matrix = prepare_projection_matrix(values, config)
    n_groups = matrix.shape[0] if matrix is not None else 0
    if matrix is None or n_groups < 3 or matrix.shape[1] < 2:
        print(f"    {dataset}: not enough usable data for projections; skipped")
        return []

    scaled = StandardScaler().fit_transform(matrix)
    rows: List[Tuple[str, str, str, int, str]] = []

    if config["run_pca"]:
        n_components = min(2, scaled.shape[1], n_groups)
        pca = PCA(n_components=n_components, random_state=config["random_state"])
        coordinates = pca.fit_transform(scaled)
        if coordinates.shape[1] == 2:
            ratio = pca.explained_variance_ratio_ * 100.0
            path = out_dir / f"{dataset}__pca.png"
            plot_projection(
                path,
                coordinates,
                groups,
                classes,
                colors,
                config,
                f"{dataset} :: PCA ({n_groups} groups)",
                f"PC 1 ({ratio[0]:.1f}%)",
                f"PC 2 ({ratio[1]:.1f}%)",
            )
            rows.append((dataset, "PCA", "projection", n_groups, str(path)))
            if config["verbose"]:
                print(f"    PCA -> {path.name}")

    if config["run_tsne"] and n_groups >= 10:
        n_pca = max(2, min(config["tsne_pca_dims"], scaled.shape[1], n_groups - 1))
        if n_pca < scaled.shape[1]:
            reduced = PCA(
                n_components=n_pca, random_state=config["random_state"]
            ).fit_transform(scaled)
        else:
            reduced = scaled
        perplexity = float(
            min(config["tsne_perplexity"], max(5.0, (n_groups - 1) / 3.0))
        )
        try:
            tsne = TSNE(
                n_components=2,
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
                max_iter=config["tsne_max_iter"],
                random_state=config["random_state"],
            )
            coordinates = tsne.fit_transform(reduced)
        except Exception as exc:  # pragma: no cover - depends on sklearn build
            print(f"warning: {dataset}: t-SNE failed ({exc}); skipped")
            return rows
        path = out_dir / f"{dataset}__tsne.png"
        plot_projection(
            path,
            coordinates,
            groups,
            classes,
            colors,
            config,
            f"{dataset} :: t-SNE (perplexity={perplexity:.0f}, {n_groups} groups)",
            "t-SNE 1",
            "t-SNE 2",
        )
        rows.append((dataset, "t-SNE", "projection", n_groups, str(path)))
        if config["verbose"]:
            print(f"    t-SNE -> {path.name}")

    return rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def is_skippable(values: np.ndarray, config: dict) -> bool:
    """Decide whether a feature column should be omitted from plotting.

    Args:
        values: One-dimensional values or a ``(n_groups, n_times)`` matrix.
        config: Global :data:`CONFIG` dictionary.

    Returns:
        ``True`` when the feature is entirely non-finite (and skipping is
        enabled) or constant (and constant skipping is enabled).

    Example:
        >>> is_skippable(np.array([1.0, 1.0]), CONFIG)
        False
    """

    finite = values[np.isfinite(values)]
    if finite.size == 0 and config["skip_all_nan"]:
        return True
    if config["skip_constant"] and finite.size and float(np.ptp(finite)) == 0.0:
        return True
    return False


def limit_reached(config: dict, current: int) -> bool:
    """Return whether the optional chart limit has been reached.

    Args:
        config: Global :data:`CONFIG` dictionary.
        current: Number of charts already written.

    Returns:
        ``True`` when ``limit_charts`` is set and ``current`` reached it.

    Example:
        >>> limit_reached(dict(CONFIG, limit_charts=2), 2)
        True
    """

    limit = config["limit_charts"]
    return limit is not None and current >= int(limit)


def process_file(
    path: Path,
    out_dir: Path,
    config: dict,
) -> List[Tuple[str, str, str, int, str]]:
    """Plot every feature of one CSV file and return manifest rows.

    Args:
        path: Feature CSV file.
        out_dir: Chart output directory.
        config: Global :data:`CONFIG` dictionary.

    Returns:
        Manifest rows as ``(dataset, feature, style, n_points, chart_path)``.

    Example:
        >>> rows = process_file(Path("features/global_events.csv"),
        ...                     Path("/tmp/charts"), CONFIG)  # doctest: +SKIP
    """

    dataset = path.stem
    if config["verbose"]:
        print(f"[file] {path.name}: reading ...", flush=True)
    header, data = read_feature_table(path)

    values = data[:, 1:]
    groups = np.rint(data[:, 0]).astype(np.int64)
    if config["max_groups"] is not None and data.shape[0] > int(config["max_groups"]):
        keep = int(config["max_groups"])
        values = values[:keep]
        groups = groups[:keep]

    classes = [int(movement) for movement in np.unique(groups)]
    colors = build_color_map(classes, config["palette"])
    rows: List[Tuple[str, str, str, int, str]] = []

    if dataset.startswith("seq_"):
        sequence_features = parse_sequence_features(header)
        if config["verbose"]:
            print(
                f"    {len(sequence_features)} sequence features, "
                f"{values.shape[0]} groups, {values.shape[1]} columns"
            )
        for sequence in sequence_features:
            if limit_reached(config, len(rows)):
                break
            sequence_values = values[:, sequence.column_index]
            if is_skippable(sequence_values, config):
                continue
            times = sequence.time_index.astype(np.float64) / float(config["fs_hz"])
            chart_path = out_dir / f"{dataset}__{sanitize_name(sequence.name)}.png"
            n_points = plot_sequence_scatter(
                chart_path,
                dataset,
                sequence.name,
                sequence_values,
                groups,
                classes,
                colors,
                times,
                config,
            )
            rows.append((dataset, sequence.name, "sequence-scatter", n_points, str(chart_path)))
    else:
        step_style = dataset.startswith("global_stage4") and config["stage4_style"] == "step"
        if config["verbose"]:
            print(
                f"    {values.shape[1]} features, {values.shape[0]} groups"
                + (" (step style)" if step_style else "")
            )
        for column, feature in enumerate(header[1:]):
            if limit_reached(config, len(rows)):
                break
            feature_values = values[:, column]
            if is_skippable(feature_values, config):
                continue
            chart_path = out_dir / f"{dataset}__{sanitize_name(feature)}.png"
            if step_style:
                n_points = plot_step_feature(
                    chart_path,
                    dataset,
                    feature,
                    feature_values,
                    groups,
                    classes,
                    colors,
                    config,
                )
                style = "step"
            else:
                n_points = plot_global_scatter(
                    chart_path,
                    dataset,
                    feature,
                    feature_values,
                    groups,
                    classes,
                    colors,
                    config,
                )
                style = "scatter"
            rows.append((dataset, feature, style, n_points, str(chart_path)))

    rows.extend(
        run_projections(out_dir, dataset, values, groups, classes, colors, config)
    )
    return rows


def main() -> int:
    """Run the complete analysis using :data:`CONFIG`.

    Returns:
        Process exit code: 0 on success, 1 when no CSV file is found.

    Example:
        >>> raise SystemExit(main())  # doctest: +SKIP
    """

    started = time.time()
    feature_dir = Path(CONFIG["feature_dir"]).resolve()
    out_dir = Path(CONFIG["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if CONFIG["clean_output"]:
        for png in out_dir.glob("*.png"):
            png.unlink()

    if CONFIG["csv_files"] is None:
        csv_files = sorted(feature_dir.glob("*.csv"))
    else:
        csv_files = [
            Path(name) if Path(name).is_absolute() else feature_dir / name
            for name in CONFIG["csv_files"]
        ]
    if not csv_files:
        print(f"error: no CSV files found in {feature_dir}")
        return 1

    print(f"feature dir : {feature_dir}")
    print(f"output dir  : {out_dir}")
    print(f"csv files   : {len(csv_files)}")

    all_rows: List[Tuple[str, str, str, int, str]] = []
    for index, path in enumerate(csv_files, start=1):
        print(f"\n[{index}/{len(csv_files)}] {path.name}")
        rows = process_file(path, out_dir, CONFIG)
        all_rows.extend(rows)
        print(f"    -> {len(rows)} charts")
        if limit_reached(CONFIG, len(all_rows)):
            print("    chart limit reached; stopping")
            break

    if CONFIG["write_manifest"]:
        manifest = out_dir / "chart_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dataset", "feature", "style", "n_points", "chart"])
            writer.writerows(all_rows)
        print(f"\nmanifest    : {manifest}")

    elapsed = time.time() - started
    print(f"done        : {len(all_rows)} charts in {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
