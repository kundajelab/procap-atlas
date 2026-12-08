#!/usr/bin/env python3
"""
Supplementary Figure S1: TSS-centred PRO-cap metaplots for QC exemplars.

Reads the mean strand-oriented RPM profiles written by
``metaplot_tss.py --save-profile`` and assembles two alternative layouts:

  figS1_tss_qc_panels.{pdf,png}   panels a-d in one row, one axes per experiment, on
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
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "analysis"))
import figure_style as fs  # noqa: E402

N_READS_PATH = REPO / "configs" / "n_reads.txt"
HEAD_PT = 20  # height of the letter/heading row above each axes, in points

# Type sizes for the panels layout, set so the printed sizes match the preprint's
# S1 (ticks 5.6 pt, in-panel text 6.7 pt, letters 11.6 pt) when the 183 mm page
# is placed at the manuscript's 6.5 in text width.
PLACED = 6.5 * 72 / (fs.WIDTH_2COL_MM / 25.4 * 72)
TICK_PT = 5.6 / PLACED
ANN_PT = 6.7 / PLACED
LETTER_PT = 11.6 / PLACED

# Panel grouping: (letter, heading, [experiment IDs]).
PANELS = [
    ("a", "K562, good and acceptable", ["ENCSR220XSM", "ENCSR261KBX"]),
    ("b", "K562, uncapped-RNA enrichment", ["ENCSR114HGS", "ENCSR882DWM"]),
    ("c", "Low depth", ["ENCSR282IJP"]),
    ("d", "Manually excluded", ["ENCSR973QQI"]),
]
# Experiments whose panel gets a zoom inset on the sense summit: the reason
# ENCSR973QQI was excluded is a summit a few bp downstream of the annotated
# TSS, too small to see on a +/-200 bp axis. The inset draws the reference
# (good K562) sense profile as an outline and brackets the offset.
INSET_SUMMIT = {"ENCSR973QQI"}
INSET_XLIM = (-12, 14)  # bp
INSET_WIDTH = 1.6  # that panel's axes width, in units of the others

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
    # One row of six equal-width axes (mm), panels a-d left to right, with a
    # wider gap between panels than between the two experiments of a panel.
    W, LEFT, RIGHT, GROUP_GAP, INNER = fs.WIDTH_2COL_MM, 11.0, 1.5, 5.0, 2.5
    TOP_PAD, HEAD, TITLE, AX_H, TICKS, XLAB = 1.0, 5.0, 6.5, 30.0, 3.2, 4.0
    # The inset panel is wider, so the zoom can be read at print size.
    weight = {e: INSET_WIDTH if e in INSET_SUMMIT else 1.0 for _, _, ee in PANELS for e in ee}
    n_ax = len(weight)
    unit = (W - LEFT - RIGHT - (len(PANELS) - 1) * GROUP_GAP
            - (n_ax - len(PANELS)) * INNER) / sum(weight.values())
    H = TOP_PAD + HEAD + TITLE + AX_H + TICKS + XLAB + 0.5
    ax_top = TOP_PAD + HEAD + TITLE
    fig = plt.figure(figsize=fs.size(W, H))
    box = lambda x, top, w, h: [x / W, 1 - (top + h) / H, w / W, h / H]  # noqa: E731

    first_ax = None
    x_mm = LEFT
    for letter, heading, exps in PANELS:
        for ei, exp_id in enumerate(exps):
            ax_w = unit * weight[exp_id]
            ax = fig.add_axes(box(x_mm, ax_top, ax_w, AX_H), sharey=first_ax)
            leftmost = first_ax is None
            first_ax = first_ax or ax
            x_mm += ax_w + INNER
            p = profiles[exp_id]
            draw_profile(ax, p)
            w = float(p["window"])
            ax.set_xlim(-w, w)
            ax.set_xticks([-w, 0, w])
            labels = ax.set_xticklabels([f"{-w:.0f}", "0", f"+{w:.0f}"])
            labels[0].set_ha("left")
            labels[-1].set_ha("right")
            ax.set_ylim(-ylim[0], ylim[1])
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
            ax.yaxis.set_major_formatter(abs_fmt)
            ax.tick_params(labelsize=TICK_PT)
            if not leftmost:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("Mean signal (RPM)")
                ax.text(0.97, 0.62, "Sense", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=ANN_PT, color=fs.COLORS["sense_line"])
                ax.text(0.97, 0.03, "Antisense", transform=ax.transAxes, ha="right",
                        va="bottom", fontsize=ANN_PT, color=fs.COLORS["antisense_line"])
            ax.set_title(f"{exp_id}\n{p['biosample']}", fontsize=ANN_PT,
                         loc="center", pad=2, linespacing=1.1)
            ax.text(0.03, 0.97, reads_label(n_reads[exp_id]),
                    transform=ax.transAxes, ha="left", va="top", fontsize=ANN_PT)
            if exp_id in INSET_SUMMIT:
                summit_inset(ax, p, profiles[REFERENCE])
            if ei == 0:
                # Letter and group heading share a row above the experiment titles.
                t = fs.panel_letter(ax, letter)
                t.set_fontsize(LETTER_PT)
                t.set_transform(ax.transAxes + ScaledTranslation(
                    -9 / 72, HEAD_PT / 72, fig.dpi_scale_trans))
                ax.annotate(heading, xy=(0, 1), xycoords="axes fraction",
                            xytext=(-9 + 10, HEAD_PT), textcoords="offset points",
                            fontsize=ANN_PT, ha="left", va="bottom")
        x_mm += GROUP_GAP - INNER
    span = x_mm - (GROUP_GAP - INNER) - INNER
    fig.text((LEFT + span) / 2 / W, 1 - (ax_top + AX_H + TICKS + XLAB - 0.6) / H,
             "Position relative to TSS (bp)", fontsize=fs.TEXT_PT,
             ha="center", va="bottom")
    save(fig, out_stem)


def draw_profile(ax, p) -> None:
    x, s, a = p["position"], p["sense"], p["antisense"]
    ax.fill_between(x, s, color=fs.COLORS["sense"], alpha=0.8, lw=0)
    ax.fill_between(x, -a, color=fs.COLORS["antisense"], alpha=0.8, lw=0)
    ax.plot(x, s, color=fs.COLORS["sense_line"], lw=0.5)
    ax.plot(x, -a, color=fs.COLORS["antisense_line"], lw=0.5)
    ax.axhline(0, color=fs.COLORS["ink"], lw=fs.AXIS_PT)
    ax.axvline(0, color=fs.COLORS["ink"], lw=fs.AXIS_PT, ls=(0, (2, 2)), alpha=0.5)


def summit_bp(p) -> int:
    """Sense summit in bp: bins are [k, k+1) bp, centred at k + 0.5."""
    return math.floor(p["position"][int(np.argmax(p["sense"]))])


def summit_inset(ax, p, ref) -> None:
    """Zoom on the sense summit, with the reference's sense profile as an
    outline and a bracket from the reference summit to this one."""
    lo, hi = INSET_XLIM
    peak = max(p["sense"].max(), ref["sense"].max())
    ins = ax.inset_axes([0.58, 0.42, 0.40, 0.46])
    for prof, kw in ((ref, dict(color=fs.COLORS["ink"], alpha=0.5)),
                     (p, dict(color=fs.COLORS["sense_line"]))):
        keep = (prof["position"] >= lo - 1) & (prof["position"] <= hi + 1)
        if prof is p:
            ins.fill_between(prof["position"][keep], prof["sense"][keep], step="mid",
                             color=fs.COLORS["sense"], alpha=0.8, lw=0)
        ins.step(prof["position"][keep], prof["sense"][keep], where="mid", lw=0.5, **kw)
    ins.plot([0, 0], [0, peak * 1.04], color=fs.COLORS["ink"], lw=fs.AXIS_PT,
             ls=(0, (2, 2)), alpha=0.5)
    ins.set_xlim(lo, hi)
    ins.set_ylim(0, peak * 1.5)
    ins.set_xticks([0, summit_bp(p)])
    ins.set_xticklabels(["0", f"+{summit_bp(p)}"])
    ins.set_yticks([])
    ins.tick_params(labelsize=TICK_PT, length=1.5, pad=1)
    for side in ("top", "right", "left"):
        ins.spines[side].set_visible(False)
    ins.patch.set_alpha(0)
    # Bracket: reference summit -> this summit, labelled with the offset.
    r0, s0, y = summit_bp(ref) + 0.5, summit_bp(p) + 0.5, peak * 1.12
    ins.annotate("", xy=(s0, y), xytext=(r0, y),
                 arrowprops=dict(arrowstyle="-|>", lw=0.5, color=fs.COLORS["ink"],
                                 shrinkA=0, shrinkB=0, mutation_scale=4))
    ins.plot([r0, r0], [y - peak * 0.05, y + peak * 0.05], color=fs.COLORS["ink"], lw=0.5)
    ins.text((r0 + s0) / 2, y + peak * 0.07, f"+{summit_bp(p) - summit_bp(ref)} bp",
             ha="center", va="bottom", fontsize=ANN_PT)
    ins.text(-2, ref["sense"].max() * 0.55, "K562", ha="right", va="center",
             fontsize=TICK_PT, color=fs.COLORS["ink"], alpha=0.6)
    # Light box on the main axes marking the zoomed window.
    ax.add_patch(Rectangle((lo, 0), hi - lo, p["sense"].max() * 1.08, fill=False,
                           lw=0.4, edgecolor=fs.COLORS["ink"], alpha=0.45))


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
