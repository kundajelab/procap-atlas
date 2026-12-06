#!/usr/bin/env python3
"""Choose per-cluster hit-score cutoffs for core-promoter motifs and test them held-out.

Reads diagnose_hit_score_strata.py's table (one row per experiment x local
motif x stage x score x fold half x decile, with hits and chance-corrected
real hits), labelled by ENCODE MotifCompendium v30 cluster, and pools it per
cluster: deciles are within-motif quantiles, so a cutoff is "keep hits at or
above decile k of their own motif". For each cluster, stage and score:

  pooled     precision and share of real hits kept at each k, all experiments
  by experiment   k chosen on half the experiments (alternating, sorted by
                  accession) as the strictest k that keeps >= TARGET of their
                  real hits; then the other half's kept share and precision at
                  that k, and the same with the halves swapped
  by chromosome   the same, choosing on even-fold and testing on odd-fold
                  chromosomes and the reverse

TARGET is 0.90 and 0.75. A cluster resting on one or two motifs is flagged:
its held-out numbers are not a test.

Outputs (figures/bpnet/hitcall_diagnostics/core_promoter_cutoff/):
  cutoff_pooled.tsv       per cluster, stage, score, k
  cutoff_heldout.tsv      per cluster, stage, score, target, split, direction

Usage:
    python src/bpnet/hitcall/calibrate_core_promoter_cutoff.py \\
        --strata figures/bpnet/hitcall_diagnostics/core_promoter_cutoff/hit_score_strata.tsv
"""

import argparse
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "core_promoter_cutoff"
TARGETS = (0.90, 0.75)


def curve(t):
    """k -> (hits kept, real kept) from decile rows, keeping deciles >= k."""
    by_k = t.group_by("decile").agg(pl.col("hits").sum(), pl.col("real_hits").sum()).sort("decile")
    hits, real = by_k["hits"].to_list(), by_k["real_hits"].to_list()
    out = {}
    for i, k in enumerate(by_k["decile"].to_list()):
        out[k] = (sum(hits[i:]), sum(real[i:]))
    return out


def choose(c, target):
    total = c[1][1]
    ok = [k for k, (_, r) in c.items() if total > 0 and r >= target * total]
    return max(ok) if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strata", type=Path, default=OUT_DIR / "hit_score_strata.tsv")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s = pl.read_csv(args.strata, separator="\t").filter(pl.col("mode") == "decile").rename({"label": "cluster"})
    s = s.with_columns(pl.col("real_hits").fill_null(0.0), pl.col("hits").fill_null(0))

    pooled, held = [], []
    for (cl, st, sc), g in s.group_by(["cluster", "stage", "score"], maintain_order=True):
        n_motifs = g.select("experiment", "motif").n_unique()
        allc = curve(g.filter(pl.col("fold_half") == "all"))
        tot_h, tot_r = allc[1]
        for k, (h, r) in allc.items():
            pooled.append(dict(cluster=cl, stage=st, score=sc, n_motifs=n_motifs, k=k,
                               hits_kept=h, pct_hits_kept=round(100 * h / tot_h, 1) if tot_h else None,
                               real_kept=round(r), pct_real_kept=round(100 * r / tot_r, 1) if tot_r > 0 else None,
                               precision_pct=round(100 * r / h, 2) if h else None))
        exps = sorted(g["experiment"].unique().to_list())
        splits = {
            "by experiment": (
                g.filter((pl.col("fold_half") == "all") & pl.col("experiment").is_in(exps[0::2])),
                g.filter((pl.col("fold_half") == "all") & pl.col("experiment").is_in(exps[1::2]))),
            "by chromosome": (g.filter(pl.col("fold_half") == "even folds"),
                              g.filter(pl.col("fold_half") == "odd folds")),
        }
        for split, (a, b) in splits.items():
            for direction, (fit, test) in (("A->B", (a, b)), ("B->A", (b, a))):
                if fit.height == 0 or test.height == 0:
                    continue
                cf, ct = curve(fit), curve(test)
                for target in TARGETS:
                    k = choose(cf, target)
                    h, r = ct[k]
                    th, tr = ct[1]
                    held.append(dict(cluster=cl, stage=st, score=sc, n_motifs=n_motifs, target=target, split=split,
                                     direction=direction, k=k,
                                     fit_pct_real_kept=round(100 * cf[k][1] / cf[1][1], 1) if cf[1][1] > 0 else None,
                                     test_pct_hits_kept=round(100 * h / th, 1) if th else None,
                                     test_pct_real_kept=round(100 * r / tr, 1) if tr > 0 else None,
                                     test_precision_pct=round(100 * r / h, 2) if h else None,
                                     test_precision_all_pct=round(100 * tr / th, 2) if th else None,
                                     flag="few motifs" if n_motifs < 3 else ""))
    pl.DataFrame(pooled).write_csv(args.out_dir / "cutoff_pooled.tsv", separator="\t")
    pl.DataFrame(held).write_csv(args.out_dir / "cutoff_heldout.tsv", separator="\t")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
