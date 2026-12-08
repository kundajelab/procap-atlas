#!/usr/bin/env python3
"""Fit the fixed per-element logistic models tier_core_promoter_hits.py applies.

Input is diagnose_core_promoter_precision.py's per-hit table
(core_promoter_hits.parquet: profile-head hits_dedensified.tsv hits of the v30
core-promoter clusters, each marked "positioned" or not against PRO-cap). One
model per element (TATA, TA-Inr, CA-Inr) is fitted on all experiments, with
the same features, standardisation and L2 penalty that were tested held-out
(by experiment and by chromosome fold half) in that script's
combined_model.tsv. ProCap_NACC2_2 is left out: all of its local motifs are
negative-attribution patterns, and its hits are not positioned above chance.

Writes configs/core_promoter_tiers.json: cluster -> element, and per element
the features, their mean and sd, the weights (intercept first), and the
tier kind and thresholds.

Usage:
    python src/bpnet/hitcall/fit_core_promoter_tiers.py
"""

import argparse
import json
from pathlib import Path

import polars as pl

from diagnose_core_promoter_precision import FEATURES, OUT_DIR, fit_logistic
from tier_core_promoter_hits import CONFIG

CLUSTERS = {"ProCap_TBP_0": "TATA", "ProCap_PRDM14_0": "TA-Inr",
            "ProCap_NACC2_0": "CA-Inr", "ProCap_SRY_0": "CA-Inr"}
# TATA tiers are model-probability floors: the probability transfers across
# experiments (calibrate_core_promoter_probability.py), while TATA hit counts
# per motif vary ~200-fold, so a rank fraction does not. TA-Inr and CA-Inr
# tiers are within-motif rank fractions: TA-Inr's probability is
# overconfident in some held-out experiments, and rank cutoffs vary less
# across experiments for both. TA-Inr broad is the top 5%, not 20%: across
# the atlas (dump_core_promoter_qc.py, 208 held-out experiments) the top 20%
# had ~9% median precision, the top 5% ~25% while keeping ~70% of real sites.
TIERS = {"TATA": ("probability", {"high": 0.5, "broad": 0.3}),
         "TA-Inr": ("rank", {"high": 0.02, "broad": 0.05}),
         "CA-Inr": ("rank", {"high": 0.02, "mid": 0.05, "broad": 0.30})}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hits", type=Path, default=OUT_DIR / "core_promoter_hits.parquet")
    parser.add_argument("--out", type=Path, default=CONFIG)
    parser.add_argument("--l2", type=float, default=1.0)
    args = parser.parse_args()

    t = pl.read_parquet(args.hits).filter(pl.col("cluster").is_in(list(CLUSTERS)))
    elements = {}
    for el in TIERS:
        g = t.filter(pl.col("element") == el)
        X = g.select(FEATURES).to_numpy()
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
        w = fit_logistic((X - mu) / sd, g["positioned"].to_numpy().astype(float), l2=args.l2)
        elements[el] = dict(features=FEATURES, mean=mu.tolist(), sd=sd.tolist(), weights=w.tolist(),
                            tier_kind=TIERS[el][0], tiers=TIERS[el][1], n_hits=g.height,
                            n_motifs=g.select("experiment", "motif").n_unique(),
                            experiments=sorted(g["experiment"].unique().to_list()))
        print(f"{el}: {g.height:,} hits, {elements[el]['n_motifs']} motifs; standardised weights "
              + ", ".join(f"{f}={v:+.2f}" for f, v in zip(["intercept", *FEATURES], w)))
    config = dict(description="Per-element logistic models of PRO-cap positioning for core-promoter motif hits "
                              "(src/bpnet/hitcall/fit_core_promoter_tiers.py); weights apply to standardised features, "
                              "intercept first. "
                              "Tiers: tier_kind 'probability' = minimum model probability (TATA; transfers across "
                              "experiments in leave-one-experiment-out calibration), 'rank' = maximum within-motif "
                              "rank fraction (TA-Inr, CA-Inr).",
                  source=str(args.hits), l2=args.l2, clusters=CLUSTERS, elements=elements)
    args.out.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
