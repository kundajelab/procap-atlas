#!/usr/bin/env python3
"""Atlas-wide table of how strong TATA motifs fare in hit-calling QC.

A local profile-head motif counts as strong TATA if this repo's unmerged
profile compendium (motifcompendium/bpnet/) assigns it to one of the
TBP-matched clusters with JASPAR score >= 0.93 that are not hand-labelled
CA-Inr: pos_patterns.21, 48, 63, 141 and 183. For each such motif it records
the ENCODE MotifCompendium v30 cluster it maps to, its trimmed width, its hit
count at each pipeline stage (hits_unique, hits_dedensified,
hits_confidence_filtered, hits_filtered), its final-report cwm_similarity,
and its QC outcome:

  pass       cwm_similarity > 0.8 (or exempt, see below), hits kept
  fail       cwm_similarity <= 0.8, all hits dropped
  zero hits  Fi-NeMo never called the motif (cwm_similarity NaN)

With --hits-root hitcalls/bpnet_finemo0.41 (the default) this describes the
Fi-NeMo 0.41 run, before the TATA exemption; on hitcalls/bpnet it describes
the current run, where ProCap_TBP_0 motifs are exempt from the cutoff.
The 0.41 tree is archived as one {exp}_{head}.tar.gz per experiment/head
(2026-12-14); extract them in place before using the default root.

Outputs (figures/bpnet/hitcall_diagnostics/tata_qc/):
  tata_qc_{root}_motifs.tsv       one row per TATA motif
  tata_qc_{root}_experiments.tsv  per experiment: TATA motifs, passing, zero-hit
  tata_qc_{root}_summary.tsv      outcome counts and trimmed-width quantiles

Usage:
    python src/bpnet/hitcall/tata_qc_atlas.py
    python src/bpnet/hitcall/tata_qc_atlas.py --hits-root hitcalls/bpnet --no-stage-counts
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

import compressed_io

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TATA_CLUSTERS = ["pos_patterns.21", "pos_patterns.48", "pos_patterns.63", "pos_patterns.141", "pos_patterns.183"]
OLD_MAPPING = REPO_ROOT / "motifcompendium" / "bpnet" / "motifcompendium_profile_pattern_to_cluster.tsv"
V30_MAPPING = REPO_ROOT / "motifcompendium" / "encode_v30_procap" / "motifcompendium_profile_pattern_to_cluster.tsv"
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "tata_qc"
STAGES = ["hits_unique", "hits_dedensified", "hits_confidence_filtered", "hits_filtered"]
CUTOFF = 0.8


def read_tsv(path, **kw):
    p = compressed_io.resolve(path, missing_ok=True)
    return None if p is None else pl.read_csv(p, separator="\t", infer_schema_length=10000, **kw)


def stage_count(path, motif):
    p = compressed_io.resolve(path, missing_ok=True)
    if p is None:
        return None
    return (pl.scan_csv(p, separator="\t", infer_schema_length=10000)
              .filter(pl.col("motif_name") == motif).select(pl.len()).collect().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hits-root", default="hitcalls/bpnet_finemo0.41")
    parser.add_argument("--no-stage-counts", action="store_true", help="skip reading the large per-stage hit files")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    root = REPO_ROOT / args.hits_root
    tag = Path(args.hits_root).name

    old = pl.read_csv(OLD_MAPPING, separator="\t").filter(pl.col("compendium_motif_name").is_in(TATA_CLUSTERS))
    v30 = pl.read_csv(V30_MAPPING, separator="\t").select("experiment", "local_motif_name",
                                                          pl.col("compendium_motif_name").alias("v30_cluster"))
    motifs = old.join(v30, on=["experiment", "local_motif_name"], how="left")
    rows = []
    for r in motifs.sort("experiment", "local_motif_name").iter_rows(named=True):
        e, m = r["experiment"], r["local_motif_name"]
        d = root / f"{e}_profile" / f"trimcoords-{e}_profile_trim_coords_min6bp"
        row = dict(experiment=e, motif=m, old_cluster=r["compendium_motif_name"], v30_cluster=r["v30_cluster"])
        md = read_tsv(d / "motif_data.tsv")
        if md is not None:
            x = md.filter((pl.col("motif_name") == m) & (pl.col("strand") == "+"))
            row["trimmed_width"] = int(x["motif_end"][0] - x["motif_start"][0]) if x.height else None
        rep = read_tsv(d / "report" / "motif_report.tsv")
        cs = rep.filter(pl.col("motif_name") == m) if rep is not None else None
        if cs is not None and cs.height:
            row["cwm_similarity"] = cs["cwm_similarity"][0]
            row["report_hits"] = cs["num_hits_total"][0]
        if not args.no_stage_counts:
            for st in STAGES:
                row[st] = stage_count(d / f"{st}.tsv", m)
        sim = row.get("cwm_similarity")
        if sim is None:
            row["qc"] = "no report"
        elif np.isnan(sim):
            row["qc"] = "zero hits"
        else:
            row["qc"] = "pass" if sim > CUTOFF else "fail"
        if row["qc"] == "fail" and row.get("hits_filtered"):
            row["qc"] = "fail (exempt, kept)"
        rows.append(row)
        print(f"{e} {m}: {row['qc']}", flush=True)
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT_DIR / f"tata_qc_{tag}_motifs.tsv", separator="\t")

    per = (t.group_by("experiment").agg(
                n_tata=pl.len(),
                n_pass=pl.col("qc").is_in(["pass", "fail (exempt, kept)"]).sum(),
                n_fail=(pl.col("qc") == "fail").sum(),
                n_zero=(pl.col("qc") == "zero hits").sum())
             .with_columns(outcome=pl.when(pl.col("n_pass") > 0).then(pl.lit("TATA kept"))
                                   .when(pl.col("n_fail") > 0).then(pl.lit("TATA lost at QC cutoff"))
                                   .otherwise(pl.lit("TATA never called")))
             .sort("experiment"))
    per.write_csv(OUT_DIR / f"tata_qc_{tag}_experiments.tsv", separator="\t")
    summ = []
    for q, g in t.group_by("qc"):
        w = g["trimmed_width"].drop_nulls() if "trimmed_width" in g.columns else pl.Series([])
        summ.append(dict(group="motifs", qc=q[0], n=g.height,
                         width_p10=w.quantile(0.1) if len(w) else None, width_median=w.median() if len(w) else None,
                         width_p90=w.quantile(0.9) if len(w) else None))
    for o, g in per.group_by("outcome"):
        summ.append(dict(group="experiments", qc=o[0], n=g.height))
    pl.DataFrame(summ).sort("group", "n", descending=[False, True]).write_csv(
        OUT_DIR / f"tata_qc_{tag}_summary.tsv", separator="\t")
    print(pl.read_csv(OUT_DIR / f"tata_qc_{tag}_summary.tsv", separator="\t"))


if __name__ == "__main__":
    main()
