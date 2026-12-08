#!/usr/bin/env python3
"""Build pattern-to-cluster mapping TSVs from cmyun's ENCODE MotifCompendium.

The ENCODE MotifCompendium (v30, PRO-cap) was built from this repo's own
modisco/bpnet/{experiment}_{head}.modisco.h5 files, so each of its
constituents is one of our per-experiment MoDISco patterns. Its motif index
(combined/metadata/motifcompendium_modelcluster_motif_index.tsv) names each
constituent `{pos|neg}_patterns.{experiment}_PROCAP_{biosample}_{counts|profile}_pattern_{N}`
and gives the model cluster it was assigned to.

This writes, per head, the same `experiment` / `local_motif_name` /
`compendium_motif_name` TSV that link_hits_to_compendium.py reads, plus
`compendium_MCID` and the cluster's label columns (`compendium_label`,
`compendium_label_confidence`, `compendium_label_core`,
`compendium_label_flank`), which link_hits_to_compendium.py carries into the
linked hits. Only constituents of clusters kept in the filtered compendium are
written, so hits from patterns its cleaning removed stay unmapped. Every
experiment x head's pattern set is checked against our MoDISco h5 before
writing.

Usage:
    python src/bpnet/motifcompendium/build_encode_mapping.py
    python src/bpnet/motifcompendium/build_encode_mapping.py --compendium-dir /path/to/procapnet/combined
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

import h5py
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_COMPENDIUM_DIR = Path(
    "/oak/stanford/groups/akundaje/cmyun/motifcompendium/encode/pipeline/"
    "pipeline_cpm0.88_rec_clean0.1_force0.92_v30/procapnet/combined"
)
DEFAULT_OUT_DIR = REPO_ROOT / "motifcompendium" / "encode_v30_procap"
MODISCO_DIR = REPO_ROOT / "modisco" / "bpnet"
NAME_RE = re.compile(r"^(pos|neg)_patterns\.(ENCSR\w+?)_PROCAP_.*_(counts|profile)_pattern_(\d+)$")
# compendium head name -> this repo's head name (mapping filenames, modisco h5s)
HEADS = {"profile": "profile", "counts": "count"}
LABEL_COLS = {
    "MCID": "compendium_MCID",
    "label": "compendium_label",
    "label_confidence": "compendium_label_confidence",
    "label_core": "compendium_label_core",
    "label_flank": "compendium_label_flank",
}


def modisco_patterns(experiment, head):
    path = MODISCO_DIR / f"{experiment}_{head}.modisco.h5"
    with h5py.File(path, "r") as f:
        return {
            f"{group}.{name}"
            for group in ("pos_patterns", "neg_patterns")
            if group in f
            for name in f[group].keys()
        }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--compendium-dir", type=Path, default=DEFAULT_COMPENDIUM_DIR,
                        help=f"the compendium's combined/ directory (default: {DEFAULT_COMPENDIUM_DIR})")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help=f"output directory (default: {DEFAULT_OUT_DIR})")
    args = parser.parse_args()

    index_path = args.compendium_dir / "metadata" / "motifcompendium_modelcluster_motif_index.tsv"
    meta_path = args.compendium_dir / "metadata" / "motifcompendium_modelcluster_filtered_metadata.tsv"
    index = pl.read_csv(index_path, separator="\t", infer_schema_length=0)
    meta = pl.read_csv(meta_path, separator="\t", infer_schema_length=0)

    parsed = [NAME_RE.match(n) for n in index["name"]]
    if any(m is None for m in parsed):
        bad = [n for n, m in zip(index["name"], parsed) if m is None][:5]
        sys.exit(f"Error: unparseable constituent names in {index_path}, e.g. {bad}")
    index = index.with_columns(
        local_motif_name=pl.Series([f"{m.group(1)}_patterns.pattern_{m.group(4)}" for m in parsed]),
        name_experiment=pl.Series([m.group(2) for m in parsed]),
        name_head=pl.Series([m.group(3) for m in parsed]),
    )
    if not ((index["ID"] == index["name_experiment"]).all() and (index["head"] == index["name_head"]).all()):
        sys.exit("Error: ID/head columns disagree with the constituent names")

    # The index must describe exactly our MoDISco patterns, or its pattern_N
    # numbering can't be trusted to mean our pattern_N
    mismatched = []
    for (experiment, head), group in index.group_by(["ID", "head"]):
        if set(group["local_motif_name"]) != modisco_patterns(experiment, HEADS[head]):
            mismatched.append(f"{experiment}_{HEADS[head]}")
    if mismatched:
        sys.exit(f"Error: pattern sets differ from modisco/bpnet for {len(mismatched)} "
                 f"experiment x head pairs, e.g. {sorted(mismatched)[:5]}")

    labels = meta.select(["name", *LABEL_COLS]).rename(LABEL_COLS)
    mapping = (
        index.join(labels, left_on="modelcluster_name", right_on="name", how="inner")
        .rename({"ID": "experiment", "modelcluster_name": "compendium_motif_name"})
        .select("head", "experiment", "local_motif_name", "compendium_motif_name", *LABEL_COLS.values())
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for compendium_head, head in HEADS.items():
        table = mapping.filter(pl.col("head") == compendium_head).drop("head").sort("experiment", "local_motif_name")
        out = args.out_dir / f"motifcompendium_{head}_pattern_to_cluster.tsv"
        table.write_csv(out, separator="\t")
        print(f"Wrote {out}: {table.height:,} patterns, {table['experiment'].n_unique()} experiments, "
              f"{table['compendium_motif_name'].n_unique()} clusters")
    (args.out_dir / "SOURCE.txt").write_text(
        f"Built {date.today()} by src/bpnet/motifcompendium/build_encode_mapping.py from\n"
        f"{index_path}\n{meta_path}\n"
        f"Pattern sets checked against modisco/bpnet for all {index.select('ID', 'head').n_unique()} "
        "experiment x head pairs.\n"
    )


if __name__ == "__main__":
    main()
