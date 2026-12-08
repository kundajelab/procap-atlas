#!/usr/bin/env python3
"""Plot a profile JSD CDF for one BPNet experiment.

The input NPZ is produced by:
    python src/bpnet/benchmark/benchmark_bpnet.py -e ENCSR882DWM --save-output

Examples:
    python src/bpnet/benchmark/plot_profile_jsd_cdf.py -e ENCSR882DWM
    python src/bpnet/benchmark/plot_profile_jsd_cdf.py -e ENCSR882DWM --bounds-npz performance_metrics/bpnet_bounds/per_locus/ENCSR882DWM.npz
    python src/bpnet/benchmark/plot_profile_jsd_cdf.py -e ENCSR882DWM --format png
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_PREDICTIONS_DIR = REPO_ROOT / "predictions" / "bpnet"
DEFAULT_OUT_DIR = REPO_ROOT / "figures" / "preprint_v2" / "fig1"
FOLD_RE = re.compile(r"^(predict|expt)_fold(\d+)$")
sys.path.insert(0, str(REPO_ROOT / "src" / "analysis"))
import figure_style as fs  # noqa: E402

# Physical layout (mm) of the Figure 1c CDF; matches its artboard placement.
FIG_SIZE_MM = (48.9, 41.4)
MARGIN_MM = {"left": 10.0, "right": 2.5, "bottom": 7.5, "top": 4.5}
MODEL_COLOR = fs.COLORS["ink"]
# Same baseline colours as the Figure 1c strip (plot_jitter.py BOUND_COLORS).
BOUND_COLORS = {"replicate": "#25824F", "average": "#B86B00"}

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-e",
        "--experiment",
        required=True,
        help="experiment accession ID (e.g. ENCSR882DWM)",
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
        "--bounds-npz",
        type=Path,
        default=None,
        help="optional per-locus bounds NPZ from generate_profile_jsd_bounds.py",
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


def normalize_profiles(values: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    if values.ndim < 2:
        raise SystemExit(f"{label} must have at least 2 dimensions, got shape {values.shape}.")

    flat = values.reshape(values.shape[0], -1)
    totals = flat.sum(axis=1, keepdims=True)
    valid = np.isfinite(flat).all(axis=1) & np.isfinite(totals[:, 0]) & (totals[:, 0] > 0)
    normalized = np.zeros_like(flat, dtype=float)
    normalized[valid] = flat[valid] / totals[valid]
    return normalized, valid


def jensen_shannon_distance(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    pred, pred_valid = normalize_profiles(predicted, "predicted profiles")
    obs, obs_valid = normalize_profiles(np.abs(observed), "observed profiles")
    valid = pred_valid & obs_valid

    jsd = np.full(pred.shape[0], np.nan, dtype=float)
    if not valid.any():
        return jsd

    p = pred[valid]
    q = obs[valid]
    m = 0.5 * (p + q)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_kl = np.where(p > 0, p * np.log(p / m), 0.0).sum(axis=1)
        q_kl = np.where(q > 0, q * np.log(q / m), 0.0).sum(axis=1)

    jsd[valid] = np.sqrt(0.5 * (p_kl + q_kl))
    return jsd


def load_profile_jsd(path: Path) -> tuple[np.ndarray, list[int]]:
    jsds = []
    with np.load(path) as npz:
        folds = fold_keys(npz)
        for fold in folds:
            jsds.append(
                jensen_shannon_distance(
                    npz[f"predict_fold{fold}"],
                    npz[f"expt_fold{fold}"],
                )
            )

    values = np.concatenate(jsds)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise SystemExit("No finite profile JSD values found in prediction NPZ.")
    return values, folds


def load_bound_values(path: Path) -> dict[str, np.ndarray]:
    arrays = {
        "replicate": [],
        "average": [],
    }
    with np.load(path) as npz:
        for key in npz.files:
            if key.startswith("replicate_js_distance_fold"):
                arrays["replicate"].append(npz[key])
            elif key.startswith("average_profile_js_distance_fold"):
                arrays["average"].append(npz[key])

    values = {}
    for label, parts in arrays.items():
        if not parts:
            continue
        combined = np.concatenate(parts)
        values[label] = combined[np.isfinite(combined)]
    return values


def draw_cdf(ax, values: np.ndarray, **kwargs):
    sorted_values = np.sort(values)
    cumulative = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    ax.plot(sorted_values, cumulative, **kwargs)


def fixed_cdf_figure(plt):
    width_mm, height_mm = FIG_SIZE_MM
    fig = plt.figure(figsize=fs.size(width_mm, height_mm))
    ax = fig.add_axes([
        MARGIN_MM["left"] / width_mm,
        MARGIN_MM["bottom"] / height_mm,
        (width_mm - MARGIN_MM["left"] - MARGIN_MM["right"]) / width_mm,
        (height_mm - MARGIN_MM["bottom"] - MARGIN_MM["top"]) / height_mm,
    ])
    return fig, ax


def plot_cdf(
    values: np.ndarray,
    folds: list[int],
    experiment: str,
    out_dir: Path,
    formats: list[str],
    bounds_npz: Path | None,
):
    sorted_values = np.sort(values)
    median = float(np.median(sorted_values))

    fig, ax = fixed_cdf_figure(plt)
    draw_cdf(ax, values, color=MODEL_COLOR, linewidth=fs.LINE_PT, label="Model", zorder=3)
    ax.axvline(median, color=MODEL_COLOR, linestyle="dashed", linewidth=fs.AXIS_PT, zorder=2)

    if bounds_npz is not None:
        if not bounds_npz.exists():
            raise SystemExit(f"bounds NPZ not found: {bounds_npz}")
        bounds = load_bound_values(bounds_npz)
        if "replicate" in bounds:
            draw_cdf(ax, bounds["replicate"], color=BOUND_COLORS["replicate"],
                     linewidth=fs.LINE_PT, label="Replicate")
        if "average" in bounds:
            draw_cdf(ax, bounds["average"], color=BOUND_COLORS["average"],
                     linewidth=fs.LINE_PT, label="Average profile")

    ax.set_xlabel("Profile JSD")
    ax.set_ylabel("Cumulative fraction")
    fs.strip_title(ax, f"{experiment} profile JSD")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    fold_text = (f"folds {min(folds)}–{max(folds)}"
                 if folds == list(range(min(folds), max(folds) + 1))
                 else f"folds {','.join(map(str, folds))}")
    # Legend and summary stack in the upper-left, the one region no curve enters.
    legend = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.2,
                       handletextpad=0.4, borderaxespad=0.2)
    fig.canvas.draw()
    legend_bottom = ax.transAxes.inverted().transform(
        (0, legend.get_window_extent().y0))[1]
    ax.text(
        0.03,
        legend_bottom - 0.02,
        f"n = {len(sorted_values):,} loci\nmedian = {median:.3f}\n{fold_text}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=fs.SMALL_PT,
        linespacing=1.15,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out_path = out_dir / f"{experiment}_profile_jsd_cdf.{fmt}"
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

    values, folds = load_profile_jsd(pred_path)
    plot_cdf(values, folds, args.experiment, args.out_dir, formats, args.bounds_npz)


if __name__ == "__main__":
    main()
