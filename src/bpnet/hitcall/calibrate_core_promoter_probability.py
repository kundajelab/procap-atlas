#!/usr/bin/env python3
"""Does the core-promoter tier model's probability transfer across experiments?

Leave-one-experiment-out: for each element (TATA, TA-Inr, CA-Inr) and each
experiment, the logistic model (features and penalty as in
diagnose_core_promoter_precision.py) is fitted on the other experiments and
applied to the held-out one. Its output is P(positioned), so if it transfers,
the held-out positioned rate in a bin of predicted probability matches the
bin's mean prediction, and a fixed probability cutoff gives similar precision
in every experiment. A within-motif rank cutoff is compared against that.

Outputs (figures/bpnet/hitcall_diagnostics/core_promoter_probability/):
  calibration.tsv   per element, held-out experiment, probability bin:
                    hits, mean predicted, observed positioned rate
  cutoffs.tsv       per element, held-out experiment, cutoff (probability or
                    rank): hits kept, share kept, precision, real hits kept
  spread.tsv        per element and cutoff: precision across experiments
                    (min, median, max) and share of hits kept (min, max)
  calibration.png   predicted vs observed, one line per held-out experiment

Usage:
    python src/bpnet/hitcall/calibrate_core_promoter_probability.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from diagnose_core_promoter_precision import FEATURES, OUT_DIR as PRECISION_DIR, fit_logistic

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "core_promoter_probability"
TIERED = ["ProCap_TBP_0", "ProCap_PRDM14_0", "ProCap_NACC2_0", "ProCap_SRY_0"]
BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
PROB_CUTOFFS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
RANK_CUTOFFS = [0.02, 0.05, 0.1, 0.2, 0.3]
INK, INK_2, GRID, LINE = "#0b0b0b", "#52514e", "#e6e5e1", "#2370cd"


def precision(pos, chance):
    return float(((pos - chance) / (1 - chance)).mean()) if len(pos) else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hits", type=Path, default=PRECISION_DIR / "core_promoter_hits.parquet")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t = pl.read_parquet(args.hits).filter(pl.col("cluster").is_in(TIERED))

    cal, cut = [], []
    for el in ("TATA", "TA-Inr", "CA-Inr"):
        g = t.filter(pl.col("element") == el)
        for e in sorted(g["experiment"].unique().to_list()):
            fit, test = g.filter(pl.col("experiment") != e), g.filter(pl.col("experiment") == e)
            X = fit.select(FEATURES).to_numpy()
            mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
            w = fit_logistic((X - mu) / sd, fit["positioned"].to_numpy().astype(float))
            Z = (test.select(FEATURES).to_numpy() - mu) / sd
            p = 1 / (1 + np.exp(-(w[0] + Z @ w[1:])))
            pos = test["positioned"].to_numpy().astype(float)
            chance = test["chance"].to_numpy()
            test = test.with_columns(p=pl.Series(p))
            rank = test.with_columns(r=pl.col("p").rank("ordinal", descending=True).over("motif")
                                     / pl.len().over("motif"))["r"].to_numpy()
            total_real = precision(pos, chance) * len(pos)
            b = np.clip(np.searchsorted(BINS, p, side="right") - 1, 0, len(BINS) - 2)
            for k in range(len(BINS) - 1):
                sel = b == k
                if sel.sum():
                    cal.append(dict(element=el, experiment=e, bin_lo=BINS[k], bin_hi=BINS[k + 1], hits=int(sel.sum()),
                                    mean_predicted=round(float(p[sel].mean()), 4),
                                    observed=round(float(pos[sel].mean()), 4)))
            for kind, cutoffs, sel_of in (("probability >=", PROB_CUTOFFS, lambda c: p >= c),
                                          ("rank <=", RANK_CUTOFFS, lambda c: rank <= c)):
                for c in cutoffs:
                    sel = sel_of(c)
                    pr = precision(pos[sel], chance[sel])
                    cut.append(dict(element=el, experiment=e, motif_hits=len(p), cutoff=f"{kind} {c}",
                                    hits_kept=int(sel.sum()), pct_kept=round(100 * sel.mean(), 2),
                                    precision_pct=round(100 * pr, 1) if sel.sum() else None,
                                    real_kept=round(pr * sel.sum(), 1) if sel.sum() else 0.0,
                                    all_hits_precision_pct=round(100 * total_real / len(p), 1)))
            print(f"{el} held out {e}: {len(p):,} hits, mean predicted {p.mean():.3f}, observed {pos.mean():.3f}",
                  flush=True)

    cal, cut = pl.DataFrame(cal), pl.DataFrame(cut)
    cal.write_csv(args.out_dir / "calibration.tsv", separator="\t")
    cut.write_csv(args.out_dir / "cutoffs.tsv", separator="\t")
    spread = (cut.filter(pl.col("hits_kept") >= 50)
                 .group_by("element", "cutoff", maintain_order=True)
                 .agg(n_experiments=pl.len(),
                      precision_min=pl.col("precision_pct").min(), precision_median=pl.col("precision_pct").median(),
                      precision_max=pl.col("precision_pct").max(),
                      pct_kept_min=pl.col("pct_kept").min(), pct_kept_max=pl.col("pct_kept").max()))
    spread.write_csv(args.out_dir / "spread.tsv", separator="\t")
    with pl.Config(tbl_rows=60, tbl_width_chars=200):
        print(spread)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, el in zip(axes, ("TATA", "TA-Inr", "CA-Inr")):
        ax.plot([0, 1], [0, 1], color=INK_2, linewidth=0.8, linestyle="--")
        sub = cal.filter((pl.col("element") == el) & (pl.col("hits") >= 50))
        for (e,), s in sub.group_by(["experiment"], maintain_order=True):
            ax.plot(s["mean_predicted"], s["observed"], color=LINE, alpha=0.55, linewidth=1.2, marker="o", markersize=3)
        ax.set_title(f"{el}: one line per held-out experiment", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("predicted P(positioned)", fontsize=8, color=INK_2)
        ax.grid(color=GRID, linewidth=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=7)
    axes[0].set_ylabel("observed positioned rate", fontsize=8, color=INK_2)
    fig.suptitle("Leave-one-experiment-out calibration (bins with >= 50 hits; dashed = perfect)", fontsize=9.5,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out_dir / "calibration.png", dpi=180)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
