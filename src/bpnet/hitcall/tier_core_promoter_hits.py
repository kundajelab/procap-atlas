#!/usr/bin/env python3
"""Rank core-promoter motif hits with a fixed logistic model and label tiers.

Core-promoter motifs (TATA, TA-Inr, CA-Inr, identified by ENCODE
MotifCompendium v30 cluster) are heavily overcalled by Fi-NeMo: judged against
PRO-cap (diagnose_core_promoter_precision.py), only the top few percent of a
motif's hits come near its seqlets' precision. Neither the cwm_similarity
cutoff nor the recursive-seqlets corroboration filter helps on top of a score
ranking, so these motifs skip both (report_bpnet.py exemption,
filter_low_confidence_hits.py --exclude-compendium-clusters) and are ranked
here instead. Nothing is dropped.

The model (configs/core_promoter_tiers.json, fitted by
fit_core_promoter_tiers.py on 11 experiments' profile-head hits) is one
logistic regression per element of "positioned" (initiation at the
seqlet-defined position) on log hit_coefficient_global, log hit_coefficient,
hit_similarity, log hit_importance and distance from the region centre. Each
hit gets the model's probability and its rank within its own local motif
(fraction of the motif's hits scoring at or above it, 0-1]. Tiers:

  TATA     by probability: high >= 0.5, broad >= 0.3. TATA hit counts per
           motif vary ~200-fold between experiments, so a rank fraction
           keeps mostly noise in some and drops most real sites in others;
           the probability transfers (leave-one-experiment-out,
           calibrate_core_promoter_probability.py): held out, >= 0.3 gives
           44-65% precision in every experiment.
  TA-Inr   by rank: high <= 2%, broad <= 5% (its probability is
           overconfident in some held-out experiments, and probability
           floors only trade precision for real sites along the same curve
           atlas-wide; top 20% was ~9% precision held out)
  CA-Inr   by rank: high <= 2%, mid <= 5%, broad <= 30%

Anything else is "none".

Added columns (null/empty for other motifs; existing ones are replaced, so
reruns are idempotent):
  core_element   TATA, TA-Inr or CA-Inr
  core_score     model log-odds
  core_prob      model probability of initiation at the seqlet-defined position
  core_rank      within-motif rank fraction (smaller = better)
  core_tier      high, mid, broad or none

Rewrites hits_filtered.tsv in place (profile head; the final report_bpnet.py
pass's output).

Usage:
    python src/bpnet/hitcall/tier_core_promoter_hits.py -e ENCSR074XOP --min-trim-len 6
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

import compressed_io
from call_hits_bpnet import resolve_experiment_paths

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CONFIG = REPO_ROOT / "configs" / "core_promoter_tiers.json"
MAPPING = REPO_ROOT / "motifcompendium" / "encode_v30_procap" / "motifcompendium_profile_pattern_to_cluster.tsv"
REGION_WIDTH = 2114
EPS = 1e-12
TIER_COLUMNS = ["core_element", "core_score", "core_prob", "core_rank", "core_tier"]


def feature_exprs():
    """Model features from a hits table that has an `offset` column (motif centre - region start)."""
    return dict(
        log_coef_global=(pl.col("hit_coefficient_global") + EPS).log(),
        log_coef=(pl.col("hit_coefficient") + EPS).log(),
        hit_similarity=pl.col("hit_similarity").cast(pl.Float64),
        log_importance=(pl.col("hit_importance") + EPS).log(),
        dist_centre=(pl.col("offset") - REGION_WIDTH // 2).abs().cast(pl.Float64),
    )


def load_config(path=CONFIG):
    with open(path) as f:
        return json.load(f)


def score(df, model):
    """Model log-odds for rows of one element; df has the feature columns."""
    X = df.select(model["features"]).to_numpy()
    Z = (X - np.array(model["mean"])) / np.array(model["sd"])
    w = np.array(model["weights"])
    return w[0] + Z @ w[1:]


def tier_of(rank, tiers):
    """tiers: {name: max rank fraction}; the tightest one rank falls under, else 'none'."""
    out = np.full(len(rank), "none", dtype=object)
    for name, frac in sorted(tiers.items(), key=lambda kv: -kv[1]):
        out[rank <= frac] = name
    return out


def tier_of_probability(prob, tiers):
    """tiers: {name: min probability}; the tightest one prob reaches, else 'none'."""
    out = np.full(len(prob), "none", dtype=object)
    for name, floor in sorted(tiers.items(), key=lambda kv: kv[1]):
        out[prob >= floor] = name
    return out


def assign_tiers(df, model):
    """Tier labels for one element's rows (core_prob and core_rank present)."""
    if model.get("tier_kind", "rank") == "probability":
        return tier_of_probability(df["core_prob"].to_numpy(), model["tiers"])
    return tier_of(df["core_rank"].to_numpy(), model["tiers"])


def within_motif_rank(score_col, by):
    return pl.col(score_col).rank("ordinal", descending=True).over(by) / pl.len().over(by)


def tier_hits(hits, peak_region_start, motif_element, config):
    """hits: a hits table; peak_region_start: peak_id -> region start;
    motif_element: local motif name -> element. Returns hits with TIER_COLUMNS."""
    hits = hits.drop([c for c in TIER_COLUMNS if c in hits.columns]).with_row_index("_row")
    core = hits.filter(pl.col("motif_name").is_in(list(motif_element)))
    parts = []
    if core.height:
        core = (core.join(peak_region_start, on="peak_id", how="left")
                    .with_columns(offset=(pl.col("start") + pl.col("end")) // 2 - pl.col("peak_region_start"))
                    .with_columns(**feature_exprs(),
                                  core_element=pl.col("motif_name").replace_strict(motif_element)))
        for (el,), g in core.group_by(["core_element"], maintain_order=True):
            model = config["elements"][el]
            s = score(g, model)
            g = g.with_columns(core_score=pl.Series(s), core_prob=pl.Series(1 / (1 + np.exp(-s))))
            g = g.with_columns(core_rank=within_motif_rank("core_score", "motif_name"))
            g = g.with_columns(core_tier=pl.Series(assign_tiers(g, model), dtype=pl.Utf8))
            parts.append(g.select("_row", *TIER_COLUMNS))
    if parts:
        tiers = pl.concat(parts)
    else:
        tiers = pl.DataFrame(schema={"_row": pl.UInt32, "core_element": pl.Utf8, "core_score": pl.Float64,
                                     "core_prob": pl.Float64, "core_rank": pl.Float64, "core_tier": pl.Utf8})
    return hits.join(tiers, on="_row", how="left").sort("_row").drop("_row")


def motif_elements(mapping_path, experiment, config):
    m = pl.read_csv(mapping_path, separator="\t").filter(
        (pl.col("experiment") == experiment) & pl.col("compendium_motif_name").is_in(list(config["clusters"])))
    return {r["local_motif_name"]: config["clusters"][r["compendium_motif_name"]] for r in m.iter_rows(named=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-e", "--experiment", required=True)
    parser.add_argument("--head", default="profile", choices=["profile"],
                        help="only the profile head was calibrated")
    parser.add_argument("--min-trim-len", type=int, default=None)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--mapping-tsv", type=Path, default=MAPPING)
    parser.add_argument("--hits-name", default="hits_filtered.tsv")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    _, d, _, _ = resolve_experiment_paths(args.experiment, args.head, args.min_trim_len, output_tag=args.output_tag)
    hits_path = d / args.hits_name
    if not compressed_io.exists(hits_path):
        sys.exit(f"Error: {hits_path} not found")
    src = compressed_io.resolve(hits_path)
    hits = pl.read_csv(src, separator="\t", infer_schema_length=10000)
    qc = pl.read_csv(compressed_io.resolve(d / "peaks_qc.tsv"), separator="\t", infer_schema_length=10000)
    motif_element = motif_elements(args.mapping_tsv, args.experiment, config)
    out = tier_hits(hits, qc.select("peak_id", "peak_region_start"), motif_element, config)
    written = compressed_io.write_tsv(out, hits_path)
    if src != written:  # was plain: drop it so the two forms can't disagree
        src.unlink()
    if args.verbose:
        summ = (out.filter(pl.col("core_element").is_not_null())
                   .group_by("motif_name", "core_element", "core_tier").len().sort("motif_name", "core_tier"))
        print(f"{args.experiment}: core-promoter motifs {motif_element}")
        with pl.Config(tbl_rows=50):
            print(summ)
    print(f"Wrote tiers to {written}")


if __name__ == "__main__":
    main()
