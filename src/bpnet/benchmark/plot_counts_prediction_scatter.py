#!/usr/bin/env python3
"""Plot observed versus predicted BPNet counts for one saved prediction NPZ.

The input NPZ is produced by:
    python src/bpnet/benchmark/benchmark_bpnet.py -e ENCSR882DWM --save-output

Examples:
    python src/bpnet/benchmark/plot_counts_prediction_scatter.py -e ENCSR882DWM
    python src/bpnet/benchmark/plot_counts_prediction_scatter.py -e ENCSR882DWM --scatter
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_PREDICTIONS_DIR = REPO_ROOT / "predictions" / "bpnet"
DEFAULT_OUT_DIR = REPO_ROOT / "figures" / "preprint_v2" / "fig1"
FOLD_RE = re.compile(r"^(predict|expt)_fold(\d+)$")
sys.path.insert(0, str(REPO_ROOT / "src" / "analysis"))
import figure_style as fs  # noqa: E402

# Physical layout (mm) of the Figure 1b scatter; matches its artboard placement.
FIG_SIZE_MM = (51.0, 41.4)
AXES_MM = 29.4  # square main axes
MARGIN_LEFT_MM = 8.5
MARGIN_BOTTOM_MM = 7.5
COLORBAR_GAP_MM = 1.5
COLORBAR_WIDTH_MM = 1.8
COLORBAR_HEIGHT_MM = 17.0

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-e",
        "--experiment",
        default="ENCSR882DWM",
        help="experiment accession ID (default: ENCSR882DWM)",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=DEFAULT_PREDICTIONS_DIR,
        help=f"directory containing saved BPNet prediction NPZs (default: {DEFAULT_PREDICTIONS_DIR})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"directory for plot output (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=80,
        help="hexbin grid size for density plot (default: 80)",
    )
    parser.add_argument(
        "--scatter",
        action="store_true",
        help="draw raw points instead of a hexbin density plot",
    )
    parser.add_argument(
        "--format",
        action="append",
        default=None,
        choices=["png", "pdf", "svg"],
        help="output format; may be repeated (default: png and pdf)",
    )
    return parser.parse_args()


def fold_keys(npz: np.lib.npyio.NpzFile) -> list[int]:
    predict_folds = set()
    expt_folds = set()

    for key in npz.files:
        match = FOLD_RE.match(key)
        if match is None:
            continue
        prefix, fold = match.groups()
        if prefix == "predict":
            predict_folds.add(int(fold))
        else:
            expt_folds.add(int(fold))

    folds = sorted(predict_folds & expt_folds)
    if not folds:
        raise SystemExit(
            "No matching predict_foldN/expt_foldN arrays found in prediction NPZ."
        )
    return folds


def total_counts(array: np.ndarray, label: str) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim < 2:
        raise SystemExit(f"{label} must have at least 2 dimensions, got shape {values.shape}.")

    counts = values.reshape(values.shape[0], -1).sum(axis=1)
    return np.asarray(counts, dtype=float)


def pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def load_counts(path: Path) -> tuple[np.ndarray, np.ndarray, list[int]]:
    with np.load(path) as npz:
        folds = fold_keys(npz)
        observed = []
        predicted = []

        for fold in folds:
            pred_key = f"predict_fold{fold}"
            expt_key = f"expt_fold{fold}"
            predicted.append(total_counts(npz[pred_key], pred_key))
            observed.append(total_counts(np.abs(npz[expt_key]), expt_key))

    return np.concatenate(observed), np.concatenate(predicted), folds


def fixed_scatter_figure(plt):
    width_mm, height_mm = FIG_SIZE_MM
    fig = plt.figure(figsize=fs.size(width_mm, height_mm))
    ax = fig.add_axes([
        MARGIN_LEFT_MM / width_mm,
        MARGIN_BOTTOM_MM / height_mm,
        AXES_MM / width_mm,
        AXES_MM / height_mm,
    ])
    cax = fig.add_axes([
        (MARGIN_LEFT_MM + AXES_MM + COLORBAR_GAP_MM) / width_mm,
        (MARGIN_BOTTOM_MM + (AXES_MM - COLORBAR_HEIGHT_MM) / 2) / height_mm,
        COLORBAR_WIDTH_MM / width_mm,
        COLORBAR_HEIGHT_MM / height_mm,
    ])
    return fig, ax, cax


def nice_tick_step(raw_step: float) -> float:
    if raw_step <= 0:
        return 1.0
    exponent = np.floor(np.log10(raw_step))
    fraction = raw_step / (10**exponent)
    if fraction <= 1:
        nice_fraction = 1
    elif fraction <= 2:
        nice_fraction = 2
    elif fraction <= 2.5:
        nice_fraction = 2.5
    elif fraction <= 5:
        nice_fraction = 5
    else:
        nice_fraction = 10
    return nice_fraction * (10**exponent)


def shared_axis_ticks(lims: list[float], target_ticks: int = 5) -> np.ndarray:
    step = nice_tick_step((lims[1] - lims[0]) / max(target_ticks - 1, 1))
    start = np.ceil(lims[0] / step) * step
    stop = np.floor(lims[1] / step) * step
    ticks = np.arange(start, stop + step * 0.5, step)
    ticks = np.round(ticks, 10)
    ticks[np.isclose(ticks, 0)] = 0
    return ticks


def plot_counts(
    observed_counts: np.ndarray,
    predicted_counts: np.ndarray,
    folds: list[int],
    experiment: str,
    out_dir: Path,
    formats: list[str],
    bins: int,
    scatter: bool,
):
    x = np.log1p(observed_counts)
    y = np.log1p(predicted_counts)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) == 0:
        raise SystemExit("No finite log1p observed/predicted count pairs to plot.")
    r = pearsonr(x, y)

    fig, ax, cax = fixed_scatter_figure(plt)
    if scatter:
        ax.scatter(x, y, s=1, alpha=0.12, color=fs.COLORS["ink"], linewidths=0)
        cax.set_visible(False)
    else:
        hb = ax.hexbin(x, y, gridsize=bins, bins="log", mincnt=1, cmap="viridis",
                       linewidths=0)
        cbar = fig.colorbar(hb, cax=cax)
        cbar.set_label("Loci per bin", labelpad=1.5)
        # Plain tick labels (1, 10, 100) keep the PDF text in core Helvetica.
        cbar.ax.yaxis.set_major_locator(LogLocator(base=10))
        cbar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        cbar.ax.yaxis.set_minor_formatter(NullFormatter())
        cbar.outline.set_linewidth(fs.AXIS_PT)

    lim_min = float(min(x.min(), y.min()))
    lim_max = float(max(x.max(), y.max()))
    pad = 0.03 * (lim_max - lim_min) if lim_max > lim_min else 0.1
    lims = [lim_min - pad, lim_max + pad]
    ax.plot(lims, lims, color="0.35", linestyle="dashed", linewidth=fs.AXIS_PT * 1.5, zorder=3)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ticks = shared_axis_ticks(lims)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Observed log(1 + counts)")
    ax.set_ylabel("Predicted log(1 + counts)")
    fs.strip_title(ax, f"{experiment} count predictions")
    ax.text(
        0.04,
        0.96,
        f"r = {r:.3f}\nn = {len(x):,} loci\nfolds {min(folds)}–{max(folds)}"
        if folds == list(range(min(folds), max(folds) + 1))
        else f"r = {r:.3f}\nn = {len(x):,} loci\nfolds {','.join(map(str, folds))}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=fs.SMALL_PT,
        linespacing=1.15,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "scatter" if scatter else "hexbin"
    for fmt in formats:
        out_path = out_dir / f"{experiment}_counts_prediction_{suffix}.{fmt}"
        fig.savefig(out_path)
        print(f"Wrote {out_path}")
    plt.close(fig)


def main():
    args = parse_args()
    fs.apply()
    formats = args.format or ["png", "pdf"]
    pred_path = args.predictions_dir / f"{args.experiment}.npz"
    if not pred_path.exists():
        raise SystemExit(
            f"Prediction NPZ not found: {pred_path}\n"
            "Create it with: python src/bpnet/benchmark/benchmark_bpnet.py "
            f"-e {args.experiment} --save-output"
        )

    observed_counts, predicted_counts, folds = load_counts(pred_path)
    plot_counts(
        observed_counts,
        predicted_counts,
        folds,
        args.experiment,
        args.out_dir,
        formats,
        args.bins,
        args.scatter,
    )


if __name__ == "__main__":
    main()
