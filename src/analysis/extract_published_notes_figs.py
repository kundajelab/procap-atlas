"""Recover the plotted values of Supplementary Notes Figs 3 and 5 from the v1 PDF.

The published panels were drawn by matplotlib and embedded as vectors, so the
values can be read exactly from the page geometry. This avoids recomputing them:
profile-head DeepLIFT is not reproducible run to run under default CUDA settings.

- Fig 3 (page 4): each logo glyph is a filled path. Its colour gives the base
  (classic scheme), its x centre gives the position, and its height gives the
  information-content height in bits. Inner sub-paths, such as the hole of an
  A, are narrower than a column and are skipped.
- Fig 5 (page 6): each histogram bar is a rectangle whose bottom sits on the
  axis. Its x extent gives the bin and its height gives the count. In the
  frequency-reference panels a few edge bins were drawn in the inter-seed
  colour although that reference has no inter-seed comparison. The two sets
  are complementary (they never share a bin), and together they sum to the
  50,000 pairs of every other histogram, so they are merged into the single
  inter-fold histogram.

Axis calibrations are the published tick positions in PDF points, measured
from the tick marks on those pages.

Writes configs/supp_notes_published/{fig3_argmax_pwm_heights,fig5_cosine_hist}.tsv,
which plot_reference_stability.py --published reads.

Needs pdfminer.six, which is not a project dependency. Run it in a throwaway env:
    uv run --no-project --with pdfminer.six python \
        src/analysis/extract_published_notes_figs.py preprint/v1/supplementary-notes.pdf
"""

import argparse
import csv
from pathlib import Path

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTCurve

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "configs" / "supp_notes_published"

# Fig 3: x ticks -50 / 50 and y ticks 0 / 2.0 bits.
FIG3 = dict(page=3, x=(95.32, 531.9), xv=(-50, 50), y=(654.15, 708.41), yv=(0.0, 2.0))
BASE_COLOR = {(0.0, 0.5, 0.0): "A", (0.0, 0.0, 1.0): "C", (1.0, 0.65, 0.0): "G",
              (1.0, 0.0, 0.0): "T"}

# Fig 5: x ticks -1.00 / 1.00 and the bottom and top labelled y ticks of each axes.
FIG5_PAGE = 5
FIG5_AXES = {
    ("profile", "shuffled"): dict(box=(106.95, 577.65, 303.47, 693.35),
                                  x=(115.88, 294.53), y=(577.65, 676.42), yv=(0, 2500)),
    ("profile", "frequency"): dict(box=(337.37, 577.65, 533.88, 693.35),
                                   x=(346.3, 524.95), y=(577.65, 685.02), yv=(0, 10000)),
    ("count", "shuffled"): dict(box=(106.95, 430.81, 303.47, 546.51),
                                x=(115.88, 294.53), y=(430.81, 532.01), yv=(0, 25000)),
    ("count", "frequency"): dict(box=(337.37, 430.81, 533.88, 546.51),
                                 x=(346.3, 524.95), y=(430.81, 535.11), yv=(0, 12000)),
}
SEED_COLOR, FOLD_COLOR = (0.122, 0.467, 0.706), (1.0, 0.498, 0.055)
N_BINS, N_PAIRS = 50, 50000


def lin(p, p0, p1, v0, v1):
    return v0 + (v1 - v0) * (p - p0) / (p1 - p0)


def filled_paths(pdf, page_index):
    page = next(iter(extract_pages(pdf, page_numbers=[page_index])))
    out = []

    def walk(o):
        if isinstance(o, LTCurve):  # LTRect and LTLine are subclasses
            if o.fill and isinstance(o.non_stroking_color, tuple):
                out.append((o.bbox, tuple(round(c, 3) for c in o.non_stroking_color)))
        elif hasattr(o, "__iter__"):
            for c in o:
                walk(c)
    walk(page)
    return out


def extract_fig3(pdf):
    c = FIG3
    col_w = (c["x"][1] - c["x"][0]) / (c["xv"][1] - c["xv"][0])
    heights = {}
    for (x0, y0, x1, y1), color in filled_paths(pdf, c["page"]):
        base = BASE_COLOR.get(color)
        if base is None or (x1 - x0) < 0.8 * col_w or not (c["y"][0] - 0.1 <= y0 <= c["y"][1]):
            continue
        pos = round(lin((x0 + x1) / 2, *c["x"], *c["xv"]))
        h = lin(y1, *c["y"], *c["yv"]) - lin(y0, *c["y"], *c["yv"])
        heights.setdefault(pos, {})[base] = heights.get(pos, {}).get(base, 0.0) + h
    return heights


def extract_fig5(pdf):
    paths = filled_paths(pdf, FIG5_PAGE)
    rows = []
    for (head, ref), a in FIG5_AXES.items():
        bx0, by0, bx1, by1 = a["box"]
        hist = {"inter_seed": [0.0] * N_BINS, "inter_fold": [0.0] * N_BINS}
        for (x0, y0, x1, y1), color in paths:
            if color not in (SEED_COLOR, FOLD_COLOR):
                continue
            if not (bx0 - 0.5 <= x0 <= bx1 and abs(y0 - by0) < 0.05):
                continue
            lo = lin(x0, *a["x"], -1.0, 1.0)
            b = int(round((lo + 1.0) / (2.0 / N_BINS)))
            kind = "inter_seed" if color == SEED_COLOR else "inter_fold"
            if ref == "frequency":
                kind = "inter_fold"  # see module docstring
            hist[kind][b] += lin(y1, *a["y"], *a["yv"])
        for kind, h in hist.items():
            if not any(h):
                continue
            # Remove the sub-point baseline offset so the bins sum to N_PAIRS.
            off = (sum(h) - N_PAIRS) / N_BINS
            counts = [max(0, round(v - off)) if v > 0.25 else 0 for v in h]
            print(f"Fig 5 {head}/{ref}/{kind}: sum {sum(h):.1f} -> {sum(counts)}")
            for b, n in enumerate(counts):
                rows.append((head, ref, kind, -1 + b * 2 / N_BINS,
                             -1 + (b + 1) * 2 / N_BINS, n))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdf", type=Path, help="v1 supplementary-notes.pdf")
    p.add_argument("-o", "--output-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    heights = extract_fig3(args.pdf)
    path = args.output_dir / "fig3_argmax_pwm_heights.tsv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["position", "A", "C", "G", "T"])
        for pos in range(FIG3["xv"][0], FIG3["xv"][1] + 1):
            h = heights.get(pos, {})
            w.writerow([pos] + [f"{h.get(b, 0.0):.4f}" for b in "ACGT"])
    print(f"Wrote {path} ({len(heights)} positions with glyphs)")

    path = args.output_dir / "fig5_cosine_hist.tsv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["head", "reference", "comparison", "bin_lo", "bin_hi", "count"])
        for r in extract_fig5(args.pdf):
            w.writerow([r[0], r[1], r[2], f"{r[3]:.2f}", f"{r[4]:.2f}", r[5]])
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
