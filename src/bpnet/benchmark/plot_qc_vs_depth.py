#!/usr/bin/env python3
"""Plot BPNet prediction QC against PRO-cap library size (Figure 1d).

Two square panels, one per metric, each with experiments as points:

* "Counts prediction QC": fold-averaged log-counts Pearson r.
* "Profile prediction QC": fold-averaged profile Jensen-Shannon distance
  (square root of the stored divergence).

Regular libraries are circles coloured by read-depth bin (<10M, 10-20M, >20M,
the thresholds used by configs/model_warning_flags.tsv). Flagged libraries are
grey: triangle = perturbation, square = uncapped, cross = manually flagged for
faulty / problematic TSS positioning (``red_manual``, ENCSR973QQI). A separate
legend strip explains the colours and marker shapes.

Ported from notebooks/performance_to_read_depth.ipynb (cells 1-8).

Examples:
    python src/bpnet/benchmark/plot_qc_vs_depth.py
    python src/bpnet/benchmark/plot_qc_vs_depth.py --format pdf
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "analysis"))
import figure_style as fs  # noqa: E402

METRICS_PATH = REPO_ROOT / "performance_metrics" / "bpnet" / "procap-atlas_performance_metrics.tsv"
FLAGS_PATH = REPO_ROOT / "configs" / "model_warning_flags.tsv"
DEFAULT_OUT_DIR = REPO_ROOT / "figures" / "preprint_v2" / "fig1"

# Each panel keeps the 128.3 pt (45.3 mm) square footprint of the notebook output.
PANEL_MM = 128.3 / 72 * 25.4
MARGIN_MM = {"left": 9.0, "right": 3.3, "bottom": 7.5, "top": 4.8}
LEGEND_SIZE_MM = (2 * PANEL_MM, 7.0)

# Each threshold line takes the colour of the depth bin it opens, so the
# labels stay legible (the <10M colour is too light for text).
READ_THRESHOLDS = [(10_000_000, "depth_mid"), (20_000_000, "depth_high")]
FLAGGED = fs.COLORS["flagged"]
MANUAL_FLAG = "red_manual"

PANELS = [
    {
        "metric": "log_counts_pearson",
        "title": "Counts prediction QC",
        "ylabel": "Pearson r",
        "ylim": (0.0, 0.85),
        "stem": "bpnet_log_counts_pearson_vs_read_depth",
    },
    {
        "metric": "profile_jsd",
        "title": "Profile prediction QC",
        "ylabel": "Profile JSD",
        "ylim": (0.5, 0.75),
        "stem": "bpnet_profile_jsd_vs_read_depth",
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-tsv", type=Path, default=METRICS_PATH)
    parser.add_argument("--flags-tsv", type=Path, default=FLAGS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--format",
        action="append",
        default=None,
        choices=["png", "pdf", "svg"],
        help="output format; may be repeated (default: png and pdf)",
    )
    return parser.parse_args()


def load_plot_df(metrics_tsv: Path, flags_tsv: Path) -> pd.DataFrame:
    metrics = pd.read_csv(metrics_tsv, sep="\t")
    # Stored value is the divergence; plot Jensen-Shannon distance.
    metrics["profile_jsd"] = np.sqrt(metrics["profile_jsd"])
    flags = pd.read_csv(flags_tsv, sep="\t")
    flag_cols = ["experiment", "is_perturbation", "is_uncapped", "flags"]
    df = metrics.merge(flags[flag_cols], on="experiment", how="left")
    df["is_perturbation"] = df["is_perturbation"].fillna(False).astype(bool)
    df["is_uncapped"] = df["is_uncapped"].fillna(False).astype(bool)
    df["is_manual"] = df["flags"].fillna("").str.split(";").apply(lambda f: MANUAL_FLAG in f)
    df["is_regular"] = ~(df["is_perturbation"] | df["is_uncapped"] | df["is_manual"])
    df["read_depth_millions"] = df["total_reads"] / 1e6
    df["log10_total_reads"] = np.log10(df["total_reads"])
    df["depth_color"] = df["read_depth_millions"].map(fs.depth_color)
    return df


def panel_figure():
    fig = plt.figure(figsize=fs.size(PANEL_MM, PANEL_MM))
    ax = fig.add_axes([
        MARGIN_MM["left"] / PANEL_MM,
        MARGIN_MM["bottom"] / PANEL_MM,
        (PANEL_MM - MARGIN_MM["left"] - MARGIN_MM["right"]) / PANEL_MM,
        (PANEL_MM - MARGIN_MM["bottom"] - MARGIN_MM["top"]) / PANEL_MM,
    ])
    return fig, ax


def format_read_depth_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(1.5e5, 1.5e8)
    # Decades only: 20 and 50 collided with 10/100 at 6 pt, and the dashed
    # 10M/20M threshold lines carry their own labels.
    ax.set_xticks([1e6, 1e7, 1e8])
    ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("Reads (millions)")


def annotate_thresholds(ax):
    ymin, ymax = ax.get_ylim()
    # Labels sit right of their line, stacked so 10M and 20M do not collide.
    for (value, role), y_frac in zip(READ_THRESHOLDS, (0.02, 0.085)):
        color = fs.COLORS[role]
        ax.axvline(value, color=color, linestyle="--", linewidth=fs.LINE_PT * 0.75, zorder=1)
        ax.annotate(
            f"{value / 1e6:.0f}M",
            xy=(value, ymin + y_frac * (ymax - ymin)),
            xytext=(1.5, 0),
            textcoords="offset points",
            color=color,
            fontsize=fs.SMALL_PT,
            va="bottom",
            ha="left",
        )
    ax.set_ylim(ymin, ymax)


def draw_points(ax, df: pd.DataFrame, metric: str):
    regular = df[df["is_regular"]]
    ax.scatter(regular["total_reads"], regular[metric], c=regular["depth_color"],
               marker="o", s=9, alpha=0.85, linewidths=0.25, edgecolors="white", zorder=3)
    for mask, marker, size in [("is_perturbation", "^", 11), ("is_uncapped", "s", 9),
                               ("is_manual", "X", 16)]:
        rows = df[df[mask]]
        ax.scatter(rows["total_reads"], rows[metric], c=FLAGGED, marker=marker, s=size,
                   alpha=0.9, linewidths=0.25, edgecolors="white", zorder=4)


def plot_panel(df: pd.DataFrame, spec: dict, out_dir: Path, formats: list[str]):
    metric = spec["metric"]
    fig, ax = panel_figure()
    draw_points(ax, df, metric)
    format_read_depth_axis(ax)
    ax.set_ylabel(spec["ylabel"])
    ax.set_ylim(*spec["ylim"])
    annotate_thresholds(ax)
    fs.strip_title(ax, spec["title"])

    pearson = pearsonr(df["log10_total_reads"], df[metric])
    spearman = spearmanr(df["total_reads"], df[metric])
    # Correlation with log10 library size; lower-left is empty in both panels.
    # Sits above the 10M label row; a white box keeps it clear of the 10M line.
    # n per group is given in the legend strip. No Greek rho: the core-14
    # Helvetica text has no glyph for it, and mathtext would embed DejaVu.
    ax.text(
        0.03,
        0.10,
        f"Pearson r = {pearson.statistic:.2f}\nSpearman = {spearman.statistic:.2f}",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=fs.SMALL_PT,
        linespacing=1.15,
        zorder=5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out_path = out_dir / f"{spec['stem']}.{fmt}"
        fig.savefig(out_path)
        print(f"Wrote {out_path}")
    plt.close(fig)


def plot_legend(df: pd.DataFrame, out_dir: Path, formats: list[str]):
    regular = df[df["is_regular"]]
    depth_handles = []
    lower = 0.0
    for upper, role, label in fs.DEPTH_BINS:
        n = int(((regular["read_depth_millions"] >= lower)
                 & (regular["read_depth_millions"] < upper)).sum())
        depth_handles.append(Line2D([], [], marker="o", linestyle="none", markersize=3.4,
                                    markerfacecolor=fs.COLORS[role], markeredgewidth=0,
                                    label=f"{label.replace('-', '–')} reads (n = {n})"))
        lower = upper
    flag_specs = [("is_perturbation", "^", 3.6, "Perturbation"),
                  ("is_uncapped", "s", 3.0, "Uncapped"),
                  ("is_manual", "X", 4.0, "Faulty TSS positioning")]
    flag_handles = [
        Line2D([], [], marker=marker, linestyle="none", markersize=ms, markerfacecolor=FLAGGED,
               markeredgewidth=0, label=f"{label} (n = {int(df[col].sum())})")
        for col, marker, ms, label in flag_specs
    ]

    fig = plt.figure(figsize=fs.size(*LEGEND_SIZE_MM))
    common = dict(ncol=3, loc="center left", handlelength=0.8, handletextpad=0.3,
                  columnspacing=1.0, borderaxespad=0.0, borderpad=0.0)
    leg1 = fig.legend(handles=depth_handles, bbox_to_anchor=(0.0, 0.72), **common)
    fig.legend(handles=flag_handles, bbox_to_anchor=(0.0, 0.25), **common)
    fig.add_artist(leg1)

    for fmt in formats:
        out_path = out_dir / f"bpnet_qc_vs_read_depth_legend.{fmt}"
        fig.savefig(out_path)
        print(f"Wrote {out_path}")
    plt.close(fig)


def main():
    args = parse_args()
    fs.apply()
    formats = args.format or ["png", "pdf"]
    df = load_plot_df(args.metrics_tsv, args.flags_tsv)
    print(
        f"{len(df)} experiments: {int(df['is_regular'].sum())} regular, "
        f"{int(df['is_perturbation'].sum())} perturbation, {int(df['is_uncapped'].sum())} "
        f"uncapped, manual: {', '.join(df.loc[df['is_manual'], 'experiment'])}"
    )
    for spec in PANELS:
        values = df[spec["metric"]]
        lo, hi = spec["ylim"]
        if values.min() < lo or values.max() > hi:
            print(f"WARNING: {spec['metric']} range [{values.min():.3f}, {values.max():.3f}] "
                  f"is clipped by ylim {spec['ylim']}", file=sys.stderr)
        plot_panel(df, spec, args.out_dir, formats)
    plot_legend(df, args.out_dir, formats)


if __name__ == "__main__":
    main()
