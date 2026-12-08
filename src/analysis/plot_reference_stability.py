"""Plot reference peak strength distributions and stability correlations.

Reads outputs from reference_stability.py and generates supplementary note panels:
  - Panel A: Distribution of predicted peak strength (shuffled vs frequency inputs)
  - Panel B: Distribution of predicted total counts (shuffled vs frequency)
  - Panel C: Scatter of peak strength variation vs inter-seed attribution cosine
  - argmax_pwm: Supplementary Notes Fig 3, information-content logo of shuffled
    references aligned at their predicted argmax (``--pwm-half-width`` crops it)
  - attribution_cosine: Supplementary Notes Fig 5, 2x2 histograms of inter-seed
    and inter-fold attribution cosine (needs ``reference_stability.py
    --attributions --inter-fold``)

Usage:
    python src/analysis/plot_reference_stability.py \
        analysis/reference_stability/ENCSR220XSM.npz
    python src/analysis/plot_reference_stability.py \
        analysis/reference_stability/ENCSR220XSM.npz \
        -o figures/reference_stability/ --format pdf
    python src/analysis/plot_reference_stability.py \
        figures/preprint_v2/supp_notes/data/reference_stability/ENCSR220XSM.npz \
        -o figures/preprint_v2/supp_notes/ --format pdf png \
        --only argmax_pwm attribution_cosine --prefix notes_
    # Published v1 values (no GPU rerun), as used for the preprint v2 notes:
    python src/analysis/plot_reference_stability.py --published \
        --pwm-half-width 30 --format pdf png svg --prefix notes_
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "analysis"))
import figure_style as fs  # noqa: E402


SHUFFLED_COLOR = "#4C72B0"
FREQUENCY_COLOR = "#DD8452"
GENOMIC_COLOR = "#55A868"


def load_results(path):
    data = dict(np.load(path, allow_pickle=True))
    for key in ("experiment", "seeds"):
        if key in data and data[key].ndim == 0:
            data[key] = data[key].item()
    return data


def plot_peak_strength_distributions(data, output_dir, fmt):
    """Histograms of max predicted probability and counts for shuffled vs frequency."""
    shuf_mp = data["shuffled_max_prob"].ravel()
    freq_mp = data["frequency_max_prob"].ravel()
    genomic_mp = data["genomic_max_prob"].ravel()

    shuf_ct = data["shuffled_counts"].ravel()
    freq_ct = data["frequency_counts"].ravel()
    genomic_ct = data["genomic_counts"].ravel()

    shuf_ms = data["shuffled_max_signal"].ravel()
    freq_ms = data["frequency_max_signal"].ravel()
    genomic_ms = data["genomic_max_signal"].ravel()

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))

    panels = [
        (shuf_mp, freq_mp, genomic_mp, "Maximum predicted probability", False),
        (shuf_ct, freq_ct, genomic_ct, "Predicted total counts", True),
        (shuf_ms, freq_ms, genomic_ms, "Maximum count-scaled signal", True),
    ]

    for ax, (shuf, freq, gen, title, use_log) in zip(axes, panels):
        if use_log:
            shuf = np.log10(np.maximum(shuf, 1e-6))
            freq = np.log10(np.maximum(freq, 1e-6))
            gen = np.log10(np.maximum(gen, 1e-6))
            xlabel = f"log₁₀({title.lower()})"
        else:
            xlabel = title

        lo = min(np.percentile(freq, 1), np.percentile(shuf, 1))
        hi = max(np.percentile(gen, 99), np.percentile(shuf, 99))
        bins = np.linspace(lo, hi, 80)

        ax.hist(
            shuf, bins=bins, density=True, alpha=0.5,
            color=SHUFFLED_COLOR, label="Shuffled",
        )
        ax.hist(
            freq, bins=bins, density=True, alpha=0.5,
            color=FREQUENCY_COLOR, label="Frequency",
        )
        ax.axvline(
            np.median(gen), color=GENOMIC_COLOR, linewidth=1.2,
            linestyle="--", label="Genomic (median)",
        )
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False)

    fig.tight_layout()
    path = output_dir / f"peak_strength_distributions.{fmt}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def _save(fig, output_dir, name, fmts):
    for fmt in fmts:
        path = output_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=400 if fmt == "png" else None)
        print(f"Wrote {path}")
    plt.close(fig)


def plot_argmax_pwm(data, output_dir, fmts, half_width=None, name="argmax_pwm"):
    """Information-content logo of the PWM at shuffled-reference prediction argmax."""
    import pandas as pd

    pwm = np.asarray(data["argmax_pwm"], dtype=float)
    half = pwm.shape[1] // 2
    x = np.arange(pwm.shape[1]) - half
    ic = np.log2(4) + (pwm * np.log2(np.maximum(pwm, 1e-12))).sum(axis=0)
    heights = pd.DataFrame((pwm * ic).T, columns=list("ACGT"), index=x)
    draw_argmax_logo(heights, int(data["n_pwm"]), output_dir, fmts, half_width, name)


def draw_argmax_logo(heights, n_pwm, output_dir, fmts, half_width=None, name="argmax_pwm"):
    """Draw a (position x ACGT) table of letter heights in bits as a logo."""
    import logomaker

    x = heights.index.to_numpy()
    if half_width is not None and half_width < np.abs(x).max():
        heights = heights.loc[np.abs(x) <= half_width]
        x = heights.index.to_numpy()

    with plt.rc_context(fs.RC):
        width_mm = 89 if len(x) <= 61 else 183
        fig, ax = plt.subplots(figsize=fs.size(width_mm, 32))
        logomaker.Logo(heights, ax=ax, color_scheme="classic", baseline_width=0)
        ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
        ax.set_ylim(0, max(0.5, float(np.ceil(heights.sum(axis=1).max() * 4) / 4)))
        step = 5 if len(x) <= 41 else 10
        ax.set_xticks([t for t in x if t % step == 0])
        ax.set_xlabel("Position relative to predicted argmax (bp)")
        ax.set_ylabel("Bits")
        ax.text(0.99, 0.97, f"n = {n_pwm:,} shuffled sequences", transform=ax.transAxes,
                ha="right", va="top", fontsize=fs.SMALL_PT)
        fig.tight_layout(pad=0.3)
        _save(fig, output_dir, name, fmts)


HEADS = (("profile", "Profile head"), ("count", "Counts head"))
REFS = ("shuffled", "frequency")


def plot_attribution_cosine(data, output_dir, fmts, name="attribution_cosine"):
    """2x2 histograms: rows = profile/count head, columns = shuffled/frequency reference.

    Inter-seed (fold fixed, seed pairs) and inter-fold (seed/reference fixed, fold
    pairs) cosine similarities are overlaid; the frequency reference is
    deterministic, so it has inter-fold pairs only. Y is the fraction of pairs in
    each comparison so differing pair counts stay comparable.
    """
    need = ("cosine_inter_seed_profile", "cosine_inter_fold_profile",
            "cosine_inter_fold_frequency_profile")
    if not all(k in data for k in need):
        print("No inter-fold attribution data found, skipping attribution_cosine plot")
        return

    raw = {}
    for head, _ in HEADS:
        raw[head, "shuffled"] = {
            "inter_seed": data[f"cosine_inter_seed_{head}"].ravel(),
            "inter_fold": data[f"cosine_inter_fold_{head}"].ravel(),
        }
        raw[head, "frequency"] = {
            "inter_fold": data[f"cosine_inter_fold_frequency_{head}"].ravel(),
        }
    allv = np.concatenate([v for c in raw.values() for v in c.values()])
    allv = allv[np.isfinite(allv)]
    lo = np.floor(min(np.percentile(allv, 0.1), 0) * 20) / 20
    edges = np.arange(lo, 1.0 + 1e-9, 0.025)
    cells = {key: {k: (edges, np.histogram(v[np.isfinite(v)], bins=edges)[0])
                   for k, v in c.items()} for key, c in raw.items()}
    draw_attribution_cosine(cells, output_dir, fmts, name)


def draw_attribution_cosine(cells, output_dir, fmts, name="attribution_cosine",
                            xlim=None):
    """Draw pre-binned histograms: cells[(head, ref)][comparison] = (edges, counts)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    seed_color, fold_color = fs.COLORS["cat_a"], fs.COLORS["cat_b"]
    with plt.rc_context(fs.RC):
        fig, axes = plt.subplots(2, 2, figsize=fs.size(183, 80), sharex=True)
        for r, (head, head_label) in enumerate(HEADS):
            for c, ref in enumerate(REFS):
                ax = axes[r, c]
                cell = cells[head, ref]
                # Inter-fold filled underneath, inter-seed outline on top.
                for kind in ("inter_fold", "inter_seed"):
                    if kind not in cell:
                        continue
                    edges, counts = cell[kind]
                    frac = np.asarray(counts, float) / max(np.sum(counts), 1)
                    if kind == "inter_fold":
                        ax.stairs(frac, edges, fill=True, color=fold_color, lw=0)
                    else:
                        ax.stairs(frac, edges, color=seed_color, lw=fs.LINE_PT)
                ax.set_xlim(*(xlim or (edges[0], 1.0)))
                ax.set_ylim(bottom=0)
                ax.locator_params(axis="y", nbins=4)
                if r == 0:
                    # 8.7 pt printed, as in the preprint's Notes Fig 5, at the
                    # 183 mm page's 6.5 in placement.
                    ax.set_title(("Dinucleotide-shuffled references", "Frequency reference")[c],
                                 pad=4, fontsize=8.7 * fs.WIDTH_2COL_MM / 25.4 / 6.5)
                if r == 1:
                    ax.set_xlabel("Pairwise attribution cosine similarity")
                if c == 0:
                    ax.set_ylabel("Fraction of pairs")
                    ax.annotate(head_label, xy=(0, 0.5), xycoords="axes fraction",
                                xytext=(-34, 0), textcoords="offset points",
                                ha="right", va="center", rotation=90,
                                fontsize=fs.TEXT_PT)
        handles = [Line2D([], [], color=seed_color, lw=fs.LINE_PT),
                   Patch(facecolor=fold_color, edgecolor="none")]
        fig.legend(handles, ["Inter-seed (fold fixed)", "Inter-fold (reference fixed)"],
                   loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0))
        fig.subplots_adjust(left=0.12, right=0.99, top=0.88, bottom=0.12,
                            wspace=0.18, hspace=0.2)
        _save(fig, output_dir, name, fmts)


def plot_published(published_dir, output_dir, fmts, half_width, prefix):
    """Redraw Notes Figs 3 and 5 from the values recovered from the v1 PDF."""
    import pandas as pd

    heights = pd.read_csv(published_dir / "fig3_argmax_pwm_heights.tsv", sep="\t",
                          index_col="position")[list("ACGT")]
    draw_argmax_logo(heights, PUBLISHED_N_PWM, output_dir, fmts, half_width,
                     f"{prefix}fig3_argmax_pwm")

    hist = pd.read_csv(published_dir / "fig5_cosine_hist.tsv", sep="\t")
    cells = {}
    for (head, ref, kind), g in hist.groupby(["head", "reference", "comparison"]):
        g = g.sort_values("bin_lo")
        edges = np.append(g["bin_lo"].to_numpy(), g["bin_hi"].iloc[-1])
        cells.setdefault((head, ref), {})[kind] = (edges, g["count"].to_numpy())
    draw_attribution_cosine(cells, output_dir, fmts, f"{prefix}fig5_attribution_cosine",
                            xlim=(-1.0, 1.0))


# n printed in the v1 Fig 3 title.
PUBLISHED_N_PWM = 1_860_140


def plot_peakiness_instability(data, output_dir, fmt):
    """Scatter: peak strength variation across seeds vs inter-seed attribution cosine."""
    if "cosine_inter_seed_profile" not in data:
        print("No attribution data found, skipping peakiness-instability plot")
        return

    cosine_p = data["cosine_inter_seed_profile"]
    cosine_c = data["cosine_inter_seed_count"]
    sub_mp = data["subset_max_prob_per_seed"]
    sub_ms = data["subset_max_signal_per_seed"]

    mean_cosine_p = cosine_p.mean(axis=(1, 2))
    mean_cosine_c = cosine_c.mean(axis=(1, 2))

    mp_sd = sub_mp.mean(axis=2).std(axis=1)
    ms_sd = sub_ms.mean(axis=2).std(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

    for ax, x_vals, y_vals, xlabel, ylabel, head_label in [
        (
            axes[0], mp_sd, mean_cosine_p,
            "SD of max probability across seeds",
            "Mean inter-seed profile cosine",
            "Profile head",
        ),
        (
            axes[1], ms_sd, mean_cosine_c,
            "SD of max count-scaled signal across seeds",
            "Mean inter-seed count cosine",
            "Count head",
        ),
    ]:
        valid = np.isfinite(x_vals) & np.isfinite(y_vals)
        xv, yv = x_vals[valid], y_vals[valid]
        rho, pval = stats.spearmanr(xv, yv)

        ax.scatter(
            xv, yv, s=4, alpha=0.3, color=SHUFFLED_COLOR,
            edgecolors="none", rasterized=True,
        )
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(head_label, fontsize=9)
        ax.tick_params(labelsize=7)

        pval_str = f"p < 10⁻{int(-np.log10(pval))}" if pval < 1e-4 else f"p = {pval:.2g}"
        ax.text(
            0.97, 0.05, f"ρ = {rho:.3f}\n{pval_str}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

    fig.tight_layout()
    path = output_dir / f"peakiness_instability.{fmt}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?",
                        help="path to .npz from reference_stability.py")
    parser.add_argument(
        "--published", type=Path, nargs="?", const=Path("configs/supp_notes_published"),
        default=None,
        help="redraw Notes Figs 3 and 5 from the values extract_published_notes_figs.py "
             "recovered from the v1 PDF (default dir: configs/supp_notes_published)",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="output directory (default: figures/reference_stability/)",
    )
    parser.add_argument("--format", choices=("pdf", "png", "svg"), nargs="+",
                        default=["pdf"])
    parser.add_argument("--pwm-half-width", type=int, default=None,
                        help="crop the argmax PWM to +/- this many bp (default: full)")
    parser.add_argument(
        "--only", nargs="+", default=None,
        choices=("peak_strength_distributions", "argmax_pwm", "peakiness_instability",
                 "attribution_cosine"),
        help="draw only these panels (default: all)",
    )
    parser.add_argument("--prefix", default="", help="prefix for output file names")
    args = parser.parse_args()

    if args.published is not None:
        output_dir = args.output_dir or Path("figures") / "preprint_v2" / "supp_notes"
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_published(args.published, output_dir, args.format, args.pwm_half_width,
                       args.prefix)
        return
    if args.input is None:
        parser.error("input npz is required unless --published is given")
    if not args.input.exists():
        raise FileNotFoundError(args.input)

    output_dir = args.output_dir or Path("figures") / "reference_stability"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_results(args.input)
    experiment = data.get("experiment", args.input.stem)
    print(f"Plotting results for {experiment}")

    want = set(args.only or ("peak_strength_distributions", "argmax_pwm",
                             "peakiness_instability", "attribution_cosine"))
    for fmt in args.format:
        if "peak_strength_distributions" in want:
            plot_peak_strength_distributions(data, output_dir, fmt)
        if "peakiness_instability" in want:
            plot_peakiness_instability(data, output_dir, fmt)
    if "argmax_pwm" in want:
        plot_argmax_pwm(data, output_dir, args.format, args.pwm_half_width,
                        name=f"{args.prefix}argmax_pwm")
    if "attribution_cosine" in want:
        plot_attribution_cosine(data, output_dir, args.format,
                                name=f"{args.prefix}attribution_cosine")

    print("Done")


if __name__ == "__main__":
    main()
