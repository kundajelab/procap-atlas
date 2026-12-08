#!/usr/bin/env python3
"""Assemble the cross-cell-type prediction supplementary figure.

Five panels, all from files cross_celltype_prediction.py already wrote, so
this does no analysis of its own and can be re-run freely while iterating on
layout -- exactly the same division of labour as plot_figure2.py:

  a   cross_celltype_topk.tsv                     -> draw_topk
  b1  cross_celltype_differential_pairs.tsv        -> draw_differential_tiers
  b2  cross_celltype_differential_ceiling.tsv      -> draw_differential_ceiling
  c   cross_celltype_homogenization_{specific,ubiquitous}.tsv
                                                    -> draw_homogenization x2
  d   cross_celltype_matrix.tsv (+ experiment_config.yaml for tissue groups)
                                                    -> draw_matrix

cross_celltype_prediction.py's own plot_*() functions each open, draw, and
save one standalone figure; this script instead calls the underlying
draw_*(ax, ...) helpers directly against axes carved out of one shared
GridSpec, and never touches the per-panel PDFs those functions still write on
every run -- both outputs coexist so the per-panel files stay available for
manual rearrangement.

`--layout s3` instead assembles preprint Supplementary Figure S3 (2x2, 183 mm,
shared figure_style), again purely from saved tables:

  a   motif_concentration_count_tissue.tsv     -> draw_concentration (tissue)
  b   motif_concentration_count_biosample.tsv  -> draw_concentration (biosample)
  c   cross_celltype_topk.tsv                  -> draw_topk
  d   cross_celltype_differential_ceiling.tsv  -> draw_differential_ceiling

The concentration tables come from motif_group_concentration.py run on the
ENCODE v30 compendium (--concentration-dir, default
figures/motif_atlas/encode_v30).

Usage:
    python src/analysis/plot_cross_celltype_figure.py \\
        --in-dir figures/cross_celltype_all198
    python src/analysis/plot_cross_celltype_figure.py --layout s3 \\
        --in-dir figures/cross_celltype_all198 \\
        --concentration-dir figures/motif_atlas/encode_v30 \\
        --out-stem figures/preprint_v2/figS3/figS3
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as fs  # noqa: E402
from _biosample_groups import load_group_map  # noqa: E402
from cross_celltype_prediction import (  # noqa: E402
    draw_differential_ceiling,
    draw_differential_tiers,
    draw_homogenization,
    draw_matrix,
    draw_topk,
)
from motif_group_concentration import draw_concentration  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "experiment_config.yaml"


def load_groups(experiments: list[str], biosample_groups: Path | None) -> dict[str, str]:
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)["experiments"]
    tissue, _ = load_group_map(cfg, biosample_groups, quiet=True)
    return {e: tissue.get(e) for e in experiments}


# S3 type sizes, set so the printed sizes match the preprint S3's a/b panels when
# the 183 mm page is placed at 6.5 in: ticks and axis labels 6.7 pt, legends and
# annotations 6.0 pt, letters 11.0 pt. (The preprint's c/d were drawn at a
# larger scale; one scale is used for all four panels here.)
S3_PLACED = 6.5 * 72 / (fs.WIDTH_2COL_MM / 25.4 * 72)
S3_TICK_PT = 6.7 / S3_PLACED
S3_ANN_PT = 6.0 / S3_PLACED
S3_LETTER_PT = 11.0 / S3_PLACED


def assemble_s3(in_dir: Path, concentration_dir: Path, out_stem: Path) -> None:
    """Supplementary Figure S3: discovery concentration (a, b), top-k tissue
    naming (c) and differential accuracy against its ceiling (d)."""
    def read(path: Path) -> pd.DataFrame:
        if not path.exists():
            print(f"ERROR: {path} missing", file=sys.stderr)
            sys.exit(1)
        return pd.read_csv(path, sep="\t")

    conc = {lvl: read(concentration_dir / f"motif_concentration_count_{lvl}.tsv")
            for lvl in ("tissue", "biosample")}
    topk = read(in_dir / "cross_celltype_topk.tsv")
    ceiling = read(in_dir / "cross_celltype_differential_ceiling.tsv")

    fs.apply()
    rc = {"xtick.labelsize": S3_TICK_PT, "ytick.labelsize": S3_TICK_PT,
          "axes.labelsize": S3_TICK_PT, "legend.fontsize": S3_ANN_PT}
    small_pt = fs.SMALL_PT  # the drawing helpers read fs.SMALL_PT for annotations
    fs.SMALL_PT = S3_ANN_PT
    try:
        with plt.rc_context(rc):
            _draw_s3(conc, topk, ceiling, out_stem)
    finally:
        fs.SMALL_PT = small_pt


def _draw_s3(conc, topk, ceiling, out_stem: Path) -> None:
    fig = plt.figure(figsize=fs.size(183, 140))
    # left leaves room for panel c's tick-row names ("peaks retained"), which
    # sit left of its y axis below the y label.
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.985, bottom=0.09, top=0.965,
                          hspace=0.36, wspace=0.26)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    for ax, lvl in ((ax_a, "tissue"), (ax_b, "biosample")):
        shown = draw_concentration(ax, conc[lvl], lvl)
        fs.strip_title(ax, f"{lvl.capitalize()} level")
        n_exp = int(conc[lvl]["prevalence"].max())
        print(f"{lvl}: legend n = {shown}; {len(conc[lvl])} clusters "
              f"(prevalence >= {int(conc[lvl]['prevalence'].min())}); "
              f"max prevalence {n_exp}", file=sys.stderr)
    # Same y range shape is not meaningful across levels (21 vs ~110 groups),
    # but the shared x range keeps the prevalence axes comparable.
    lo = min(ax_a.get_xlim()[0], ax_b.get_xlim()[0])
    hi = max(ax_a.get_xlim()[1], ax_b.get_xlim()[1])
    for ax in (ax_a, ax_b):
        ax.set_xlim(lo, hi)
    draw_topk(ax_c, topk)
    slope = draw_differential_ceiling(ax_d, ceiling)
    print(f"ceiling through-origin slope = {slope:.3f}", file=sys.stderr)

    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
        fs.panel_letter(ax, letter).set_fontsize(S3_LETTER_PT)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    print(f"Saved {out_stem}.{{pdf,png}}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--in-dir", type=Path, default=REPO_ROOT / "figures" / "cross_celltype_all198",
        metavar="DIR", help="directory cross_celltype_prediction.py wrote its "
        "TSVs to (default: figures/cross_celltype_all198)",
    )
    parser.add_argument(
        "--out-stem", type=Path, default=None, metavar="PATH",
        help="output path stem, writes {stem}.{pdf,png} (default: "
        "{in-dir}/cross_celltype_figure)",
    )
    parser.add_argument(
        "--biosample-groups", type=Path, default=None, metavar="PATH",
        help="curated biosample<TAB>group override table, must match whatever "
        "cross_celltype_prediction.py was run with",
    )
    parser.add_argument("--figsize", type=float, nargs=2, default=(14.0, 17.0),
                        metavar=("W", "H"))
    parser.add_argument(
        "--layout", default="full", choices=["full", "s3"],
        help="'full' (default) is the five-panel cross-cell-type figure; 's3' "
        "is preprint Supp. Fig. S3 (concentration a-b, top-k c, ceiling d)",
    )
    parser.add_argument(
        "--concentration-dir", type=Path,
        default=REPO_ROOT / "figures" / "motif_atlas" / "encode_v30", metavar="DIR",
        help="--layout s3: directory holding motif_concentration_count_"
        "{tissue,biosample}.tsv (default: figures/motif_atlas/encode_v30)",
    )
    args = parser.parse_args()

    if args.layout == "s3":
        assemble_s3(
            args.in_dir, args.concentration_dir,
            args.out_stem or (REPO_ROOT / "figures" / "preprint_v2" / "figS3" / "figS3"),
        )
        return

    def read(name: str) -> pd.DataFrame:
        path = args.in_dir / name
        if not path.exists():
            print(
                f"ERROR: {path} missing -- rerun cross_celltype_prediction.py "
                f"against --in-dir {args.in_dir} first",
                file=sys.stderr,
            )
            sys.exit(1)
        return pd.read_csv(path, sep="\t")

    topk = read("cross_celltype_topk.tsv")
    diff_pairs = read("cross_celltype_differential_pairs.tsv")
    ceiling = read("cross_celltype_differential_ceiling.tsv")
    homog_specific = read("cross_celltype_homogenization_specific.tsv")
    homog_ubiquitous = read("cross_celltype_homogenization_ubiquitous.tsv")
    matrix = pd.read_csv(args.in_dir / "cross_celltype_matrix.tsv", sep="\t", index_col=0)
    groups = load_groups(list(matrix.index), args.biosample_groups)

    fig = plt.figure(figsize=tuple(args.figsize))
    # Each draw_*() helper was tuned for its own standalone axes size (roughly
    # 4x3in for a/b1/b2, 3.3x2.9in per homogenization sub-panel); giving the
    # composite generous absolute inches per cell -- rather than shrinking
    # fonts to fit -- is what keeps their legends/annotations from colliding.
    gs = fig.add_gridspec(3, 2, height_ratios=(1, 1, 1.4), hspace=0.65, wspace=0.4)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 0])
    gs_c = gs[1, 1].subgridspec(1, 2, wspace=0.2)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)
    ax_d = fig.add_subplot(gs[2, :])

    draw_topk(ax_a, topk)
    draw_differential_tiers(ax_b1, diff_pairs)
    draw_differential_ceiling(ax_b2, ceiling)
    draw_homogenization(ax_c1, homog_specific, "Tissue-specific peaks", annotate_gap=True)
    draw_homogenization(ax_c2, homog_ubiquitous, "Ubiquitous peaks")
    ax_c2.set_ylabel("")
    legend = ax_c2.get_legend()
    if legend is not None:
        legend.remove()
    draw_matrix(ax_d, matrix, groups)

    # Above each panel's own title (loc="left", y~1.0), not overlapping it.
    for ax, label in ((ax_a, "a"), (ax_b1, "b1"), (ax_b2, "b2"), (ax_c1, "c"), (ax_d, "d")):
        ax.text(-0.15, 1.18, label, transform=ax.transAxes, fontsize=fs.LETTER_PT,
                fontweight="bold", va="bottom")

    out_stem = args.out_stem or (args.in_dir / "cross_celltype_figure")
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_stem}.{{pdf,png}}", file=sys.stderr)
    print(
        "Per-panel PDFs from cross_celltype_prediction.py are untouched in "
        f"{args.in_dir} for manual rearrangement.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
