#!/usr/bin/env python3
"""Ways to raise the precision of core-promoter motif hits, judged against PRO-cap.

For each experiment's profile-head hits of the ENCODE MotifCompendium v30
core-promoter clusters (TATA ProCap_TBP_0, TA-Inr ProCap_PRDM14_0, CA-Inr
ProCap_NACC2_0 / ProCap_SRY_0 / ProCap_NACC2_2), at the stage before the
recursive-seqlets corroboration filter (hits_dedensified.tsv), this collects
one row per hit: its scores, its distance from the region centre, whether it is
"positioned" (diagnose_hit_score_strata.py's test: the seqlet-defined
initiation window holds more of its local reads than any control window), its
fold half, and the TSS it implies (motif centre plus the seqlet-defined
initiation offset, in the motif's orientation, with the transcription strand
from the seqlet peak's strand). Then:

  fine         precision and real hits kept in 1% steps of within-motif
               hit_coefficient_global rank (chance-corrected, as in
               diagnose_hit_score_strata.py)
  combined     a logistic model of "positioned" on all features, fitted on one
               half and ranked within motif on the other (by experiment, and by
               chromosome fold half, both directions), against
               hit_coefficient_global alone at the same fractions kept
  pairing      a TATA hit is paired if an Inr hit (CA-Inr or TA-Inr) in the same
               peak implies the same TSS within +/-5 bp on the same transcription
               strand; and the same from the Inr side. Uses hit calls only.

Reads only calibrate and evaluate; no hit is kept or dropped by its own reads.

Outputs (figures/bpnet/hitcall_diagnostics/core_promoter_precision/):
  core_promoter_hits.parquet   the per-hit table
  fine_cutoffs.tsv, combined_model.tsv, pairing.tsv

Usage:
    python src/bpnet/hitcall/diagnose_core_promoter_precision.py -e ENCSR074XOP -e ENCSR008TSD
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from call_hits_bpnet import resolve_experiment_paths
from diagnose_hit_score_strata import fold_half, instances, positioned_calls, seqlet_window
from diagnose_motif_initiation import REGION_WIDTH, load_region_signal, modisco_seqlets, read_tsv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "core_promoter_precision"
MAPPING = REPO_ROOT / "motifcompendium" / "encode_v30_procap" / "motifcompendium_profile_pattern_to_cluster.tsv"
CLUSTERS = {"ProCap_TBP_0": "TATA", "ProCap_PRDM14_0": "TA-Inr", "ProCap_NACC2_0": "CA-Inr",
            "ProCap_SRY_0": "CA-Inr", "ProCap_NACC2_2": "CA-Inr"}
FEATURES = ["log_coef_global", "log_coef", "hit_similarity", "log_importance", "dist_centre"]
PAIR_TOL = 5


def collect(experiments, min_trim_len):
    mapping = pl.read_csv(MAPPING, separator="\t").filter(pl.col("compendium_motif_name").is_in(list(CLUSTERS)))
    half_of = fold_half(REPO_ROOT / "configs" / "chrom_splits.yaml")
    tabs = []
    for e in experiments:
        motifs = mapping.filter(pl.col("experiment") == e)
        if motifs.height == 0:
            continue
        _, d, _, _ = resolve_experiment_paths(e, "profile", min_trim_len)
        qc = read_tsv(d / "peaks_qc.tsv").select("peak_id", "chr", "peak_region_start").with_row_index("row")
        print(f"{e}: loading PRO-cap signal for {qc.height:,} regions", flush=True)
        signal = load_region_signal(e, qc["peak_region_start"].to_list(), qc["chr"].to_list())
        hits = read_tsv(d / "hits_dedensified.tsv")
        for r in motifs.iter_rows(named=True):
            m, cl = r["local_motif_name"], r["compendium_motif_name"]
            ch, centre = seqlet_window(signal, instances(modisco_seqlets(e, "profile", m, qc), m, qc))
            inst = instances(hits, m, qc)
            if inst.height == 0:
                continue
            has, pos, chance = positioned_calls(signal, inst, ch, centre)
            sgn = np.where(inst["strand"].to_numpy() == "+", 1, -1)
            c_genome = (inst["start"].to_numpy() + inst["end"].to_numpy()) // 2
            tabs.append(inst.select("peak_id", "chr", "hit_coefficient", "hit_coefficient_global",
                                    "hit_similarity", "hit_importance", "offset").with_columns(
                experiment=pl.lit(e), motif=pl.lit(m), cluster=pl.lit(cl), element=pl.lit(CLUSTERS[cl]),
                has_reads=pl.Series(has), positioned=pl.Series(pos), chance=pl.lit(chance),
                fold_half=pl.Series([half_of.get(c, "other") for c in inst["chr"].to_list()]),
                tss=pl.Series(c_genome + sgn * centre),
                tx_strand=pl.Series(sgn * (1 if ch == 0 else -1)),
            ))
            print(f"  {m} ({cl}): {inst.height:,} hits, window {'same' if ch == 0 else 'opposite'} {centre:+d}", flush=True)
    t = pl.concat(tabs)
    eps = 1e-12
    return t.with_columns(
        log_coef_global=(pl.col("hit_coefficient_global") + eps).log(),
        log_coef=(pl.col("hit_coefficient") + eps).log(),
        log_importance=(pl.col("hit_importance") + eps).log(),
        dist_centre=(pl.col("offset") - REGION_WIDTH // 2).abs().cast(pl.Float64),
        rank_global=pl.col("hit_coefficient_global").rank("ordinal", descending=True).over("experiment", "motif")
                    / pl.len().over("experiment", "motif"),
    )


def real(pos, chance):
    """Chance-corrected positioned count."""
    return float(((pos.astype(float) - chance) / (1 - chance)).sum())


def keep_curve(df, rank_col, fractions):
    """For each fraction f: hits with within-motif rank <= f; precision and real kept."""
    pos, ch = df["positioned"].to_numpy(), df["chance"].to_numpy()
    rk = df[rank_col].to_numpy()
    total = real(pos, ch)
    out = []
    for f in fractions:
        sel = rk <= f
        r = real(pos[sel], ch[sel])
        out.append(dict(fraction_kept=f, hits=int(sel.sum()), real=round(r), pct_real_kept=round(100 * r / total, 1) if total > 0 else None,
                        precision_pct=round(100 * r / sel.sum(), 2) if sel.sum() else None))
    return out


def fit_logistic(X, y, l2=1.0, iters=25):
    """L2-regularised logistic regression by Newton's method (standardised X)."""
    Xb = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xb.shape[1])
    reg = np.eye(Xb.shape[1]) * l2
    reg[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) + reg @ w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + reg
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-e", "--experiment", action="append", required=True)
    parser.add_argument("--min-trim-len", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t = collect(args.experiment, args.min_trim_len)
    t.write_parquet(args.out_dir / "core_promoter_hits.parquet")
    print(f"{t.height:,} hits collected", flush=True)

    fine = [x / 100 for x in range(1, 101)]
    # 1. fine cutoffs
    rows = []
    for (cl,), g in t.group_by(["cluster"], maintain_order=True):
        for r in keep_curve(g, "rank_global", fine):
            rows.append(dict(cluster=cl, n_motifs=g.select("experiment", "motif").n_unique(), **r))
    pl.DataFrame(rows).write_csv(args.out_dir / "fine_cutoffs.tsv", separator="\t")

    # 2. combined model, fitted per element on one half, evaluated on the other
    rows = []
    checkpoints = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
    for (el,), g in t.group_by(["element"], maintain_order=True):
        exps = sorted(g["experiment"].unique().to_list())
        splits = {"by experiment": (pl.col("experiment").is_in(exps[0::2]), pl.col("experiment").is_in(exps[1::2])),
                  "by chromosome": (pl.col("fold_half") == "even folds", pl.col("fold_half") == "odd folds")}
        for split, (ea, eb) in splits.items():
            for direction, (fit_e, test_e) in (("A->B", (ea, eb)), ("B->A", (eb, ea))):
                fit, test = g.filter(fit_e), g.filter(test_e)
                if fit.height == 0 or test.height == 0:
                    continue
                X = fit.select(FEATURES).to_numpy()
                mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
                w = fit_logistic((X - mu) / sd, fit["positioned"].to_numpy().astype(float))
                Xt = (test.select(FEATURES).to_numpy() - mu) / sd
                test = test.with_columns(score_model=pl.Series(np.hstack([np.ones((len(Xt), 1)), Xt]) @ w))
                test = test.with_columns(rank_model=pl.col("score_model").rank("ordinal", descending=True).over("experiment", "motif")
                                         / pl.len().over("experiment", "motif"))
                for name, col in (("hit_coefficient_global", "rank_global"), ("logistic model", "rank_model")):
                    for r in keep_curve(test, col, checkpoints):
                        rows.append(dict(element=el, split=split, direction=direction, ranking=name, **r,
                                         weights=",".join(f"{f}={v:+.2f}" for f, v in zip(["intercept", *FEATURES], w))
                                         if name == "logistic model" else ""))
    pl.DataFrame(rows).write_csv(args.out_dir / "combined_model.tsv", separator="\t")

    # 3. TATA-Inr pairing, from hit calls only
    rows = []
    keyed = t.select("experiment", "peak_id", "element", "tss", "tx_strand")
    for el_a, el_b in (("TATA", ("CA-Inr", "TA-Inr")), ("CA-Inr", ("TATA",)), ("TA-Inr", ("TATA",))):
        a = t.filter(pl.col("element") == el_a).with_row_index("hid")
        b = keyed.filter(pl.col("element").is_in(el_b)).select("experiment", "peak_id", pl.col("tss").alias("tss_b"),
                                                                   pl.col("tx_strand").alias("tx_b"))
        j = (a.select("hid", "experiment", "peak_id", "tss", "tx_strand").join(b, on=["experiment", "peak_id"])
              .filter(((pl.col("tss") - pl.col("tss_b")).abs() <= PAIR_TOL) & (pl.col("tx_strand") == pl.col("tx_b"))))
        a = a.with_columns(paired=pl.col("hid").is_in(j["hid"].unique()))
        total = real(a["positioned"].to_numpy(), a["chance"].to_numpy())
        for label, sel in (("all", pl.lit(True)), ("paired", pl.col("paired")), ("unpaired", ~pl.col("paired")),
                           ("top 20% score", pl.col("rank_global") <= 0.2),
                           ("paired and top 20% score", pl.col("paired") & (pl.col("rank_global") <= 0.2))):
            s = a.filter(sel)
            r = real(s["positioned"].to_numpy(), s["chance"].to_numpy())
            rows.append(dict(element=el_a, partner=" or ".join(el_b), subset=label, hits=s.height,
                             pct_hits=round(100 * s.height / a.height, 1), real=round(r),
                             pct_real_kept=round(100 * r / total, 1) if total > 0 else None,
                             precision_pct=round(100 * r / s.height, 2) if s.height else None))
    pl.DataFrame(rows).write_csv(args.out_dir / "pairing.tsv", separator="\t")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
