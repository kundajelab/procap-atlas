#!/usr/bin/env python3
"""Motif-hit positioning relative to PINTS peak summits, against a shuffled null.

For each spec (an experiment's hits directory and a local motif), reads the
hits at each pipeline stage present (raw hits_unique.tsv, confidence-filtered
hits_confidence_filtered.tsv, final hits_filtered.tsv) and the experiment's
PINTS summits from its filtered peaks file (column 7 = plus-strand summit(s),
column 8 = minus-strand summit(s), comma-separated when several). For each
hit centre it reports:

  near_100bp      hits within +/-100 bp of the nearest summit in their peak
  in_window       hits whose centre falls in the expected window relative to
                  some summit on that summit's strand: TATA 15-40 bp upstream
                  ("tata"), an Initiator within +/-3 bp ("inr")
  null_in_window  the same count after moving each near hit to a uniform
                  position within +/-100 bp of its nearest summit (mean of 5)
  real_sites      in_window - null_in_window, also as % of peaks and of hits

Summits move between peak calls and a CRE can initiate at several positions
on one strand, so these counts undercount real sites and are best used to
compare sets (stages, lambdas, Fi-NeMo versions) scored against the same
summits. diagnose_motif_initiation.py is the summit-free check against the
PRO-cap signal itself.

Specs come from a TSV (default configs/summit_positioning_specs.tsv) with
columns analysis, label, experiment, hits_dir, motif, window; one output TSV
per analysis goes to figures/bpnet/hitcall_diagnostics/summit_positioning/.

Usage:
    python src/bpnet/hitcall/diagnose_summit_positioning.py
    python src/bpnet/hitcall/diagnose_summit_positioning.py --analysis tata_lambda
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import yaml

import compressed_io

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "experiment_config.yaml"
DEFAULT_SPECS = REPO_ROOT / "configs" / "summit_positioning_specs.tsv"
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "summit_positioning"
WINDOWS = {"tata": (-40, -15), "inr": (-3, 3)}
STAGES = [("raw", "hits_unique.tsv"), ("confidence-filtered", "hits_confidence_filtered.tsv"),
          ("final", "hits_filtered.tsv")]
NEAR = 100
N_SHUFFLES = 5


def read_tsv(path):
    p = compressed_io.resolve(path, missing_ok=True)
    return None if p is None else pl.read_csv(p, separator="\t", infer_schema_length=10000)


def summits(experiment, cfg):
    """(peak_name, pos, sgn) for every PINTS summit; sgn +1 plus strand, -1 minus."""
    pk = pl.read_csv(REPO_ROOT / cfg[experiment]["processed"]["filtered_peaks"], separator="\t", has_header=False,
                     new_columns=["chr", "s", "e", "strand", "q", "type", "sp", "sm"],
                     schema_overrides={"sp": pl.Utf8, "sm": pl.Utf8})
    pk = pk.with_columns(peak_name=pl.col("chr") + ":" + pl.col("s").cast(pl.Utf8) + "-" + pl.col("e").cast(pl.Utf8))
    parts = [pk.select("peak_name", pl.col(col).str.split(",").alias("x")).explode("x")
               .filter(pl.col("x") != ".")
               .select("peak_name", pl.col("x").cast(pl.Int64).alias("pos"), pl.lit(sgn).alias("sgn"))
             for col, sgn in (("sp", 1), ("sm", -1))]
    return pl.concat(parts)


def measure(hits, S, lo, hi, rng):
    h = hits.with_row_index("hid").with_columns(c=(pl.col("start") + pl.col("end")) // 2).select("hid", "peak_name", "c")
    j = h.join(S, on="peak_name").with_columns(d=pl.col("c") - pl.col("pos"))
    near = (j.with_columns(ad=pl.col("d").abs()).sort("ad").group_by("hid", maintain_order=True).first()
              .filter(pl.col("ad") <= NEAR))

    def count(centres):
        t = (near.select("hid", "peak_name").with_columns(c=pl.Series(centres, dtype=pl.Int64))
                 .join(S, on="peak_name").with_columns(up=(pl.col("c") - pl.col("pos")) * pl.col("sgn")))
        return t.filter(pl.col("up").is_between(lo, hi))["hid"].n_unique()

    obs = count(near["c"].to_numpy())
    null = float(np.mean([count(near["pos"].to_numpy() + rng.integers(-NEAR, NEAR + 1, near.height))
                          for _ in range(N_SHUFFLES)])) if near.height else 0.0
    return near.height, obs, null


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specs", type=Path, default=DEFAULT_SPECS)
    parser.add_argument("--analysis", action="append", default=None, help="only these analyses; repeatable")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(CONFIG_PATH))["experiments"]
    specs = pl.read_csv(args.specs, separator="\t", comment_prefix="#")
    if args.analysis:
        specs = specs.filter(pl.col("analysis").is_in(args.analysis))
    cache = {}
    for (analysis,), grp in specs.group_by(["analysis"], maintain_order=True):
        rows = []
        for s in grp.iter_rows(named=True):
            e = s["experiment"]
            if e not in cache:
                cache[e] = summits(e, cfg)
            S = cache[e]
            d = REPO_ROOT / s["hits_dir"]
            P = read_tsv(d / "peaks_qc.tsv").height
            lo, hi = WINDOWS[s["window"]]
            for stage, fname in STAGES:
                tab = read_tsv(d / fname)
                if tab is None:
                    continue
                h = tab.filter(pl.col("motif_name") == s["motif"]).select("peak_name", "start", "end")
                row = dict(analysis=analysis, label=s["label"], experiment=e, motif=s["motif"], window=s["window"],
                           stage=stage, peaks=P, hits=h.height, hits_dir=s["hits_dir"])
                if h.height:
                    n_near, obs, null = measure(h, S, lo, hi, np.random.default_rng(0))
                    row.update(near_100bp=n_near, pct_near=round(100 * n_near / h.height, 1), in_window=obs,
                               null_in_window=round(null, 1), enrichment=round(obs / null, 2) if null else None,
                               real_sites=round(obs - null), pct_peaks_real=round(100 * (obs - null) / P, 2),
                               pct_hits_real=round(100 * (obs - null) / h.height, 2))
                rows.append(row)
                print(f"{analysis} {s['label']} {stage}: {row.get('hits')} hits, real ~{row.get('real_sites')}", flush=True)
        out = OUT_DIR / f"{analysis}.tsv"
        pl.DataFrame(rows).write_csv(out, separator="\t")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
