"""Shared manuscript figure style: one type scale, line weight and colour-role
table for every preprint/supplementary panel.

Targets the Nature format: 89 or 183 mm wide, Helvetica 5-7 pt, panel letters
8 pt bold lowercase, lines 0.25-1 pt. Text stays live in the PDF (core
Helvetica), so labels remain editable in Illustrator.

Usage:
    sys.path.insert(0, str(REPO_ROOT / "src" / "analysis"))
    import figure_style as fs
    fs.apply()                       # or: with plt.rc_context(fs.RC): ...
    fig = plt.figure(figsize=fs.size(183, 120))
    fs.panel_letter(ax, "a")

Colours are assigned by role, and a role keeps its colour in every figure.
Red/blue are reserved for PRO-cap sense/antisense strand; nothing else uses them.
"""

from __future__ import annotations

import matplotlib as mpl

MM = 1 / 25.4  # inches per mm
WIDTH_1COL_MM = 89
WIDTH_2COL_MM = 183

TEXT_PT = 7.0
SMALL_PT = 6.0  # tick labels, legends, in-plot annotations
LETTER_PT = 8.0
LINE_PT = 1.0  # data lines
AXIS_PT = 0.5  # spines, ticks, rules

RC = {
    "pdf.fonttype": 42,
    "pdf.use14corefonts": True,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.default": "regular",
    "axes.unicode_minus": False,
    "font.size": TEXT_PT,
    "axes.titlesize": TEXT_PT,
    "axes.titleweight": "normal",
    "axes.labelsize": TEXT_PT,
    "xtick.labelsize": SMALL_PT,
    "ytick.labelsize": SMALL_PT,
    "legend.fontsize": SMALL_PT,
    "legend.title_fontsize": SMALL_PT,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.borderaxespad": 0.3,
    "figure.titlesize": TEXT_PT,
    "axes.linewidth": AXIS_PT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelpad": 2.0,
    "axes.titlepad": 3.0,
    "xtick.major.width": AXIS_PT,
    "ytick.major.width": AXIS_PT,
    "xtick.minor.width": AXIS_PT * 0.8,
    "ytick.minor.width": AXIS_PT * 0.8,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.minor.size": 1.2,
    "ytick.minor.size": 1.2,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "lines.linewidth": LINE_PT,
    "lines.markersize": 3.0,
    "lines.markeredgewidth": 0.5,
    "patch.linewidth": AXIS_PT,
    "hatch.linewidth": AXIS_PT,
    "grid.linewidth": AXIS_PT * 0.6,
    "savefig.dpi": 600,
    "figure.dpi": 150,
}

# Colour roles. One meaning per colour across the manuscript.
COLORS = {
    # PRO-cap strands (metaplots, browser tracks): the only red/blue.
    "sense": "#e04b4b",
    "sense_line": "#c02020",
    "antisense": "#4b7be0",
    "antisense_line": "#2050c0",
    # Library read depth (ordinal, light = shallow): <10M, 10-20M, >20M.
    "depth_low": "#fec44f",
    "depth_mid": "#ec7014",
    "depth_high": "#8c2d04",
    "flagged": "#7f7f7f",  # manually flagged / special-case libraries
    # Experiment-sampling schemes (lexicon growth).
    "diverse": "#1b7837",
    "uniform": "#7f7f7f",
    "redundant": "#762a83",
    # Comparisons: null/background vs the observed value or reference case.
    "null": "#bdbdbd",
    "observed": "#000000",
    "reference": "#000000",
    "context": "#bdbdbd",
    # Two-level categories that carry no other meaning (e.g. matched/unmatched,
    # same/different tissue): a dark and a light neutral-teal pair.
    "cat_a": "#01665e",
    "cat_b": "#80cdc1",
    # Ordered series (e.g. top-1/3/5): dark -> light teal.
    "series": ["#01665e", "#35978f", "#80cdc1"],
    # Library QC categories (Fig S1 overlay). Low depth reuses depth_low, since
    # it means the same thing (<10M reads); the rest are used for nothing else.
    "qc_good": "#000000",
    "qc_acceptable": "#35978f",
    "qc_uncapped": "#7f7f7f",
    "qc_low_depth": "#fec44f",
    "qc_excluded": "#808000",
    # Annotation shading on browser tracks.
    "motif_shade": "#f7eaf5",
    "ink": "#231f20",
}

DEPTH_BINS = [(10, "depth_low", "<10M"), (20, "depth_mid", "10-20M"),
              (float("inf"), "depth_high", ">20M")]


def apply() -> None:
    """Set the manuscript style globally."""
    mpl.rcParams.update(RC)


def size(width_mm: float = WIDTH_2COL_MM, height_mm: float = 100) -> tuple[float, float]:
    """figsize in inches from millimetres."""
    return width_mm * MM, height_mm * MM


def depth_color(million_reads: float) -> str:
    for upper, role, _ in DEPTH_BINS:
        if million_reads < upper:
            return COLORS[role]
    return COLORS["depth_high"]


def panel_letter(ax, letter: str, x: float = -0.02, y: float = 1.0, fig_coords: bool = False):
    """8 pt bold lowercase letter at the axes' top-left, outside the plot."""
    from matplotlib.transforms import ScaledTranslation
    fig = ax.figure
    if fig_coords:
        return fig.text(x, y, letter.lower(), fontsize=LETTER_PT, fontweight="bold",
                        va="top", ha="left")
    # Offset in points so letters line up across panels regardless of axes size.
    off = ScaledTranslation(-14 / 72, 4 / 72, fig.dpi_scale_trans)
    return ax.text(0, 1, letter.lower(), transform=ax.transAxes + off, fontsize=LETTER_PT,
                   fontweight="bold", va="bottom", ha="left")


def strip_title(ax, text: str):
    """Short noun-phrase panel heading, left-aligned, regular weight."""
    return ax.set_title(text, loc="left", fontsize=TEXT_PT, pad=3)
