"""Supplementary Notes Fig 4: predicted peak strength of shuffled references.

Assembles the per-locus results of ``src/bpnet/attribute/reference_peak_strength.py``
(``reference_peak_strength_all.npz``) into one loci x metrics grid: rows are
loci, columns are peak-strength metrics, x-axes are shared within a column.
Histograms show the dinucleotide-shuffled references (fold-averaged); vertical
lines mark the frequency reference and the genomic input.

Usage:
    python src/analysis/plot_reference_peak_strength_grid.py \
        figures/preprint_v2/supp_notes/data/peak_strength/reference_peak_strength_all.npz \
        -o figures/preprint_v2/supp_notes/notes_fig4_reference_peak_strength.pdf
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "analysis"))
import figure_style as fs  # noqa: E402

# (npz locus key, row label). Coordinates are 1-based points as passed to --loci.
DEFAULT_LOCI = [
    ("chrX_48786589", "GATA1 promoter"),
    ("chr8_127735434", "MYC promoter"),
    ("chr7_5530601", "ACTB promoter\n(CpG island)"),
    ("chr12_54301181", "NFE2 promoter\n(no CpG island)"),
    ("chr11_5301000", "HS2 enhancer"),
]

# (metric key, column header, x label, log10?)
METRICS = [
    ("max_prob", "Maximum predicted probability", "Maximum probability", False),
    ("counts", "Predicted total counts", "log$_{10}$ total counts", True),
    ("max_signal", "Maximum count-scaled signal", "log$_{10}$ maximum signal", True),
]

SHUFFLED_COLOR = fs.COLORS["null"]
FREQUENCY_COLOR = fs.COLORS["cat_a"]
GENOMIC_COLOR = fs.COLORS["observed"]
N_BINS = 50


def _transform(values, use_log):
    values = np.asarray(values, dtype=float)
    return np.log10(np.maximum(values, 1e-6)) if use_log else values


def load_grid(npz_path, loci):
    data = np.load(npz_path)
    grid = {}
    for key, _ in loci:
        for metric, _, _, use_log in METRICS:
            grid[key, metric] = {
                ref: _transform(data[f"{key}_{ref}_{metric}"], use_log)
                for ref in ("shuffled", "frequency", "genomic")
            }
    return grid


def column_range(grid, loci, metric):
    vals = []
    for key, _ in loci:
        cell = grid[key, metric]
        vals.append(np.percentile(cell["shuffled"], [0.5, 99.5]))
        vals.append(np.atleast_1d(cell["frequency"]))
        vals.append(np.atleast_1d(cell["genomic"]))
    vals = np.concatenate(vals)
    lo, hi = vals.min(), vals.max()
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def plot_grid(grid, loci, n_shuffled, output):
    fs.apply()
    n_rows, n_cols = len(loci), len(METRICS)
    fig = plt.figure(figsize=fs.size(183, 30 + 24 * n_rows))
    gs = fig.add_gridspec(
        n_rows, n_cols, left=0.19, right=0.99, top=1 - 14 / (30 + 24 * n_rows),
        bottom=12 / (30 + 24 * n_rows), wspace=0.22, hspace=0.25,
    )
    axes = np.empty((n_rows, n_cols), dtype=object)
    for c, (metric, header, xlabel, _) in enumerate(METRICS):
        lo, hi = column_range(grid, loci, metric)
        bins = np.linspace(lo, hi, N_BINS + 1)
        for r, (key, _) in enumerate(loci):
            ax = fig.add_subplot(gs[r, c], sharex=axes[0, c] if r else None)
            axes[r, c] = ax
            cell = grid[key, metric]
            ax.hist(cell["shuffled"], bins=bins, density=True,
                    color=SHUFFLED_COLOR, edgecolor="none")
            ax.axvline(float(cell["frequency"]), color=FREQUENCY_COLOR,
                       lw=fs.LINE_PT, ls="-")
            ax.axvline(float(cell["genomic"]), color=GENOMIC_COLOR,
                       lw=fs.LINE_PT, ls=(0, (3, 1.5)))
            ax.set_xlim(lo, hi)
            ax.locator_params(axis="y", nbins=3)
            if r < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(xlabel)
            if r == 0:
                ax.set_title(header, pad=4)
            if c == 0:
                ax.set_ylabel("Density")

    for r, (_, label) in enumerate(loci):
        ax = axes[r, 0]
        ax.annotate(label, xy=(0, 0.5), xycoords="axes fraction",
                    xytext=(-30, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=fs.TEXT_PT)

    handles = [
        Patch(facecolor=SHUFFLED_COLOR, edgecolor="none",
              label=f"Dinucleotide-shuffled (n={n_shuffled})"),
        Line2D([], [], color=FREQUENCY_COLOR, lw=fs.LINE_PT, label="Frequency reference"),
        Line2D([], [], color=GENOMIC_COLOR, lw=fs.LINE_PT, ls=(0, (3, 1.5)),
               label="Genomic input"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3,
               bbox_to_anchor=(0.57, 1.0), frameon=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Wrote {output} (+ .png)")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path,
                        help="reference_peak_strength_all.npz from reference_peak_strength.py")
    parser.add_argument(
        "-o", "--output", type=Path,
        default=REPO_ROOT / "figures" / "preprint_v2" / "supp_notes"
        / "notes_fig4_reference_peak_strength.pdf",
    )
    args = parser.parse_args()

    grid = load_grid(args.input, DEFAULT_LOCI)
    n_shuffled = len(grid[DEFAULT_LOCI[0][0], "max_prob"]["shuffled"])
    plot_grid(grid, DEFAULT_LOCI, n_shuffled, args.output)


if __name__ == "__main__":
    main()
