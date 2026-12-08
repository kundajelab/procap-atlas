#!/usr/bin/env python3
"""Merge v30 clusters that are one motif split by orientation, in the exported
figure-format compendium (export_encode_figure_format.py's output).

v30 split the ETS-CRE composite (CCGGAAGTGACGT) into ProCap_SPI_0 and its
reverse complement ProCap_SPI::ATF-CREB_0. Their CWMs agree at cosine 0.99
after reverse-complementing. In the count head they share no experiments, and
together they cover the 132 experiments of the single preprint v1 cluster. Only
pairs listed in MERGES are merged; similar but distinct motifs are left apart.

The absorbed cluster's constituents are reassigned to the kept cluster, which
keeps its id, name, label and v30 (mixed) CWM. Per head this rewrites:
  - pattern_to_cluster.tsv: absorbed patterns now map to the kept cluster;
  - cluster_metadata.tsv: the kept row's n_motifs, total_seqlets,
    n_experiments and experiments are recomputed; the absorbed row is dropped;
  - motif_class.tsv and the mixed-CWM h5: the absorbed cluster is dropped;
  - cluster_averages.h5 (head-specific CWM): the kept cluster's average is
    rebuilt over all its constituents. Each constituent is aligned (shift and
    strand) to the v30 CWM as in the export, so the reverse-complement
    constituents are flipped before averaging;
  - alignment_qc.tsv: the absorbed cluster's rows are dropped.
Clusters in RELABEL also get a corrected jaspar_name (family label).

The first run copies the untouched export to <dir>_unmerged/. Later runs start
from that copy, so the script can be rerun safely.

Usage:
    python src/bpnet/motifcompendium/merge_figure_format_clusters.py
"""

import argparse
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_encode_figure_format import (  # noqa: E402
    DEFAULT_OUT_DIR, HEADS, MODISCO_DIR, best_alignment, weighted_mean,
)

MERGES = {"ProCap_SPI::ATF-CREB_0": "ProCap_SPI_0"}  # absorbed -> kept
# Corrected family labels (jaspar_name column): v30 calls the ETS-CRE composite
# "SPI", but it lacks SPI1/PU.1's A-rich 5' flank and is a class I ETS site
# followed by a CRE half-site.
RELABEL = {"ProCap_SPI_0": "ETS:CRE"}


def merge_head(src: Path, dst: Path, head: str) -> None:
    meta = pd.read_csv(src / f"motifcompendium_{head}_cluster_metadata.tsv", sep="\t")
    p2c = pd.read_csv(src / f"motifcompendium_{head}_pattern_to_cluster.tsv", sep="\t")
    cls = pd.read_csv(src / f"motifcompendium_{head}_motif_class.tsv", sep="\t")
    by_name = meta.set_index("v30_name")

    with h5py.File(src / f"motifcompendium_{head}_cluster_averages_mixed.h5", "r") as f:
        mixed = {(g, k): f[g][k]["contrib_scores"][:] for g in f for k in f[g]}
    with h5py.File(src / f"motifcompendium_{head}_cluster_averages.h5", "r") as f:
        heads_avg = {(g, k): f[g][k]["contrib_scores"][:] for g in f for k in f[g]}

    for absorbed, kept in MERGES.items():
        if absorbed not in by_name.index or kept not in by_name.index:
            print(f"{head}: {absorbed} or {kept} absent, skipped")
            continue
        a, k = by_name.loc[absorbed], by_name.loc[kept]
        assert a.posneg == k.posneg, "merging pos with neg patterns"
        k_key = (f"{k.posneg}_patterns", str(int(k.cluster_final)))
        a_key = (f"{a.posneg}_patterns", str(int(a.cluster_final)))
        k_name = f"{k.posneg}_patterns.{int(k.cluster_final)}"

        moved = p2c["v30_name"] == absorbed
        p2c.loc[moved, ["compendium_motif_name", "v30_name"]] = [k_name, kept]
        members = p2c[p2c["v30_name"] == kept]

        # Head-specific CWM: seqlet-weighted mean of every constituent, aligned to v30's CWM.
        ref = mixed[k_key].astype(np.float64)
        placed, weights = [], []
        for exp, g in members.groupby("experiment"):
            with h5py.File(MODISCO_DIR / f"{exp}_{head}.modisco.h5", "r") as f:
                for name in g["local_motif_name"]:
                    grp, pat = name.split(".")
                    p = f[grp][pat]
                    x, _ = best_alignment(ref, p["contrib_scores"][:].astype(np.float64))
                    placed.append(x)
                    weights.append(int(p["seqlets"]["n_seqlets"][()][0]))
        heads_avg[k_key] = weighted_mean(placed, weights).astype(np.float32)
        corr = np.corrcoef(heads_avg[k_key].ravel(), ref.ravel())[0, 1]
        heads_avg.pop(a_key, None)
        mixed.pop(a_key, None)

        exps = sorted(set(members["experiment"]))
        i = meta.index[meta["v30_name"] == kept][0]
        meta.loc[i, ["n_motifs", "total_seqlets", "n_experiments", "experiments"]] = [
            len(members), int(np.sum(weights)), len(exps), ",".join(exps)]
        meta = meta[meta["v30_name"] != absorbed]
        cls = cls[cls["cluster_final"] != int(a.cluster_final)]
        print(f"{head}: {absorbed} ({int(moved.sum())} patterns) -> {kept}: "
              f"{len(members)} patterns, {len(exps)} experiments "
              f"(was {int(k.n_experiments)} + {int(a.n_experiments)}); "
              f"rebuilt CWM vs v30 r = {corr:.3f}")

    for name, label in RELABEL.items():
        meta.loc[meta["v30_name"] == name, "jaspar_name"] = label
    meta.to_csv(dst / f"motifcompendium_{head}_cluster_metadata.tsv", sep="\t", index=False)
    p2c.to_csv(dst / f"motifcompendium_{head}_pattern_to_cluster.tsv", sep="\t", index=False)
    cls.to_csv(dst / f"motifcompendium_{head}_motif_class.tsv", sep="\t", index=False)
    for suffix, cwms in (("", heads_avg), ("_mixed", mixed)):
        with h5py.File(dst / f"motifcompendium_{head}_cluster_averages{suffix}.h5", "w") as f:
            for (g, k), v in sorted(cwms.items(), key=lambda kv: (kv[0][0], int(kv[0][1]))):
                d = f.require_group(g).create_group(k)
                d.create_dataset("contrib_scores", data=v.astype(np.float32))
                name = meta.loc[meta["cluster_final"] == int(k), "v30_name"]
                if len(name):
                    d.attrs["v30_name"] = name.iloc[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="figure-format compendium to merge in place")
    args = parser.parse_args()
    backup = args.dir.with_name(args.dir.name + "_unmerged")
    if not backup.exists():
        shutil.copytree(args.dir, backup)
        print(f"Backed up the unmerged export to {backup}")
    for head in HEADS:
        merge_head(backup, args.dir, head)
    qc = pd.read_csv(backup / "alignment_qc.tsv", sep="\t")
    qc[~qc["v30_name"].isin(MERGES)].to_csv(args.dir / "alignment_qc.tsv", sep="\t", index=False)
    with open(args.dir / "SOURCE.txt", "w") as f:
        f.write((backup / "SOURCE.txt").read_text() + "Then merged by src/bpnet/motifcompendium/merge_figure_format_clusters.py: "
                + ", ".join(f"{a} -> {k}" for a, k in MERGES.items())
                + f" (unmerged copy: {backup.name}/).\n")


if __name__ == "__main__":
    main()
