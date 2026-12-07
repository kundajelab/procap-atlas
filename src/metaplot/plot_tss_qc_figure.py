#!/usr/bin/env python3
"""
Supplementary Figure S1: TSS-centred PRO-cap metaplots for QC exemplars.

Reads the mean strand-oriented RPM profiles written by
``metaplot_tss.py --save-profile`` and assembles two alternative layouts:

  figS1_tss_qc_panels.{pdf,png}   panels a-d, one axes per experiment, all on
                                  one shared y-range (RPM) so TSS enrichment
                                  depth is directly comparable.
  figS1_tss_qc_overlay.{pdf,png}  one axes with all six profiles; ENCSR220XSM
                                  is the black reference, the others are
                                  coloured by QC category (sense above zero,
                                  antisense below).

Read depths come from configs/n_reads.txt.

Usage:
    python src/metaplot/plot_tss_qc_figure.py
    python src/metaplot/plot_tss_qc_figure.py --profile-dir data/metaplot_profiles \\
        --out-dir figures/preprint_v2/figS1
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "analysis"))
import figure_style as fs  # noqa: E402

N_READS_PATH = REPO / "configs" / "n_reads.txt"
HEAD_PT = 20  # height of the letter/heading row above each axes, in points

# Panel grouping: (letter, heading, [experiment IDs]).
PANELS = [
    ("a", "K562, good and acceptable", ["ENCSR220XSM", "ENCSR261KBX"]),
    ("b", "K562, uncapped-RNA enrichment", ["ENCSR114HGS", "ENCSR882DWM"]),
    ("c", "Low depth", ["ENCSR282IJP"]),
    ("d", "Manually excluded", ["ENCSR973QQI"]),
]

REFERENCE = "ENCSR220XSM"
# QC category per experiment for the overlay: (label, colour, linestyle).
# Strand red/blue are reserved, so categories use non-strand palette entries.
CATEGORY = {
    "ENCSR220XSM": ("Good, reference", fs.COLORS["qc_good"], "-"),
    "ENCSR261KBX": ("Acceptable", fs.COLORS["qc_acceptable"], "-"),
    "ENCSR114HGS": ("Uncapped", fs.COLORS["qc_uncapped"], "-"),
    "ENCSR882DWM": ("Uncapped", fs.COLORS["qc_uncapped"], (0, (3, 1.5))),
    "ENCSR282IJP": ("Low depth", fs.COLORS["qc_low_depth"], "-"),
    "ENCSR973QQI": ("Manually excluded", fs.COLORS["qc_excluded"], "-"),
}


def load_n_reads(path: Path) -> dict[str, float]:
    reads = {}
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                reads[parts[0]] = float(parts[4])
    return reads


def load_profile(profile_dir: Path, exp_id: str) -> dict:
    path = profile_dir / f"{exp_id}_tss_profile.npz"
    if not path.exists():
        sys.exit(
            f"ERROR: missing {path}; run metaplot_tss.py --save-profile {profile_dir}"
        )
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def nice_ceiling(x: float) -> float:
    """Round up to 1, 2, 2.5 or 5 x 10^k."""
    exp = math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if x <= m * 10**exp:
            return m * 10**exp
    return 10 ** (exp + 1)


def reads_label(n: float) -> str:
    return f"{n / 1e6:.1f}M reads"


abs_fmt = FuncFormatter(lambda v, _: f"{abs(v):g}")


def plot_panels(profiles, n_reads, ylim, out_stem: Path) -> None:
    fig = plt.figure(figsize=fs.size(183, 52))
    n_axes = sum(len(e) for _, _, e in PANELS)
    gap = 0.45  # gap between groups, in axes widths
    widths = []
    for gi, (_, _, exps) in enumerate(PANELS):
        if gi:
            widths.append(gap)
        widths.extend([1] * len(exps))
    gs = fig.add_gridspec(
        1, len(widths), width_ratios=widths, left=0.055, right=0.995,
        top=0.76, bottom=0.2, wspace=0.15,
    )

    col = 0
    first_ax = None
    for gi, (letter, heading, exps) in enumerate(PANELS):
        if gi:
            col += 1
        for ei, exp_id in enumerate(exps):
            ax = fig.add_subplot(gs[0, col], sharey=first_ax)
            first_ax = first_ax or ax
            col += 1
            p = profiles[exp_id]
            x, s, a = p["position"], p["sense"], p["antisense"]
            ax.fill_between(x, s, color=fs.COLORS["sense"], alpha=0.8, lw=0)
            ax.fill_between(x, -a, color=fs.COLORS["antisense"], alpha=0.8, lw=0)
            ax.plot(x, s, color=fs.COLORS["sense_line"], lw=0.5)
            ax.plot(x, -a, color=fs.COLORS["antisense_line"], lw=0.5)
            ax.axhline(0, color=fs.COLORS["ink"], lw=fs.AXIS_PT)
            ax.axvline(0, color=fs.COLORS["ink"], lw=fs.AXIS_PT, ls=(0, (2, 2)),
                       alpha=0.5)
            w = float(p["window"])
            ax.set_xlim(-w, w)
            ax.set_xticks([-w, 0, w])
            labels = ax.set_xticklabels([f"{-w:.0f}", "0", f"+{w:.0f}"])
            labels[0].set_ha("left")
            labels[-1].set_ha("right")
            ax.set_ylim(-ylim[0], ylim[1])
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
            ax.yaxis.set_major_formatter(abs_fmt)
            if ei:
                ax.tick_params(labelleft=False)
            if gi == 0 and ei == 0:
                ax.set_ylabel("Mean signal (RPM)")
            ax.set_title(f"{exp_id}\n{p['biosample']}", fontsize=fs.SMALL_PT,
                         loc="center", pad=2, linespacing=1.1)
            ax.text(0.04, 0.97, reads_label(n_reads[exp_id]),
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=fs.SMALL_PT)
            if ei == 0:
                # Letter and group heading share a row above the experiment titles.
                t = fs.panel_letter(ax, letter)
                t.set_transform(ax.transAxes + ScaledTranslation(
                    -14 / 72, HEAD_PT / 72, fig.dpi_scale_trans))
                ax.annotate(heading, xy=(0, 1), xycoords="axes fraction",
                            xytext=(-14 + 8, HEAD_PT), textcoords="offset points",
                            fontsize=fs.TEXT_PT, ha="left", va="bottom")
    fig.supxlabel("Position relative to TSS (bp)", fontsize=fs.TEXT_PT, y=0.02)
    handles = [Patch(facecolor=fs.COLORS["sense"], edgecolor=fs.COLORS["sense_line"],
                     lw=0.5, label="Sense"),
               Patch(facecolor=fs.COLORS["antisense"],
                     edgecolor=fs.COLORS["antisense_line"], lw=0.5, label="Antisense")]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.995, 0.0),
               ncol=2, handlelength=1.0, handleheight=0.7, columnspacing=1.0)
    save(fig, out_stem)


def plot_overlay(profiles, n_reads, out_stem: Path) -> None:
    fig = plt.figure(figsize=fs.size(183, 62))
    ax = fig.add_axes([0.065, 0.17, 0.5, 0.78])
    order = [REFERENCE] + [e for _, _, exps in PANELS for e in exps if e != REFERENCE]
    handles = []
    for exp_id in reversed(order):  # reference drawn last, on top
        p = profiles[exp_id]
        label, color, ls = CATEGORY[exp_id]
        lw = 1.0 if exp_id == REFERENCE else 0.8
        ax.plot(p["position"], p["sense"], color=color, ls=ls, lw=lw)
        ax.plot(p["position"], -p["antisense"], color=color, ls=ls, lw=lw)
    for exp_id in order:
        p = profiles[exp_id]
        label, color, ls = CATEGORY[exp_id]
        handles.append(Line2D(
            [], [], color=color, ls=ls, lw=1.0,
            label=f"{exp_id}  {p['biosample']}, {reads_label(n_reads[exp_id])}"
                  f"  ({label.lower()})"))
    ax.axhline(0, color=fs.COLORS["ink"], lw=fs.AXIS_PT)
    ax.axvline(0, color=fs.COLORS["ink"], lw=fs.AXIS_PT, ls=(0, (2, 2)), alpha=0.5)
    w = float(profiles[REFERENCE]["window"])
    ax.set_xlim(-w, w)
    ylim = shared_ylim(profiles)
    ax.set_ylim(-ylim[0], ylim[1])
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(abs_fmt)
    ax.set_xlabel("Position relative to TSS (bp)")
    ax.set_ylabel("Mean signal (RPM)")
    ax.text(0.01, 0.98, "Sense", transform=ax.transAxes, ha="left", va="top",
            fontsize=fs.SMALL_PT)
    ax.text(0.01, 0.02, "Antisense", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=fs.SMALL_PT)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.6, 0.56),
               handlelength=2.2)
    save(fig, out_stem)


def shared_ylim(profiles) -> tuple[float, float]:
    """(antisense depth, sense height) shared by every panel, rounded up."""
    s_peak = max(p["sense"].max() for p in profiles.values())
    a_peak = max(p["antisense"].max() for p in profiles.values())
    return nice_ceiling(a_peak * 1.05), nice_ceiling(s_peak * 1.05)


def save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--profile-dir", type=Path, default=REPO / "data" / "metaplot_profiles")
    ap.add_argument("--out-dir", type=Path, default=REPO / "figures" / "preprint_v2" / "figS1")
    args = ap.parse_args()

    fs.apply()
    n_reads = load_n_reads(N_READS_PATH)
    exps = [e for _, _, ee in PANELS for e in ee]
    missing = [e for e in exps if e not in n_reads]
    if missing:
        sys.exit(f"ERROR: no read count in {N_READS_PATH} for {missing}")
    profiles = {e: load_profile(args.profile_dir, e) for e in exps}
    for e, p in profiles.items():
        p["biosample"] = str(p["biosample"])

    ylim = shared_ylim(profiles)
    print(f"shared y-range: antisense {ylim[0]:g}, sense {ylim[1]:g} RPM", file=sys.stderr)
    plot_panels(profiles, n_reads, ylim, args.out_dir / "figS1_tss_qc_panels")
    plot_overlay(profiles, n_reads, args.out_dir / "figS1_tss_qc_overlay")


if __name__ == "__main__":
    main()
