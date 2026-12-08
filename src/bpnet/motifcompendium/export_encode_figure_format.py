#!/usr/bin/env python3
"""Export the ENCODE MotifCompendium v30 in the layout the figure scripts read.

The Figure 2 / Supp Fig S3 scripts (src/analysis/plot_motif_rarefaction.py,
motif_group_concentration.py, select_motif_exemplars.py, plot_figure2.py and
src/bpnet/hitcall/metaplot_motif.py) read a compendium directory written by
cluster_motifs.py: integer `cluster_final` ids, `{posneg}_patterns.{id}`
names, per-head cluster metadata and per-head cluster-average CWMs. v30 uses
string cluster names and merges the counts and profile heads, so this writes
an equivalent directory per head instead of changing every script:

  motifcompendium_{head}_cluster_metadata.tsv
      cluster_final (integer, from the v30 MCID; the same id in both heads),
      v30_name, MCID, n_motifs / total_seqlets / n_experiments / experiments
      over this head's constituents only, posneg, jaspar_name (v30 `label`,
      an automatic family label from HOCOMOCO/JASPAR/CDBK matches),
      jaspar_score (its best-label reference score), label_confidence, v30_heads
  motifcompendium_{head}_pattern_to_cluster.tsv
      experiment, local_motif_name, compendium_motif_name ({posneg}_patterns.{id}),
      v30_name
  motifcompendium_{head}_cluster_averages.h5
      head-specific CWMs: seqlet-weighted mean of this head's constituent
      TF-MoDISco CWMs, each aligned (shift and strand) to the v30 CWM
  motifcompendium_{head}_cluster_averages_mixed.h5
      v30's own CWM from its MEME export (both heads), identical for both heads
  motifcompendium_{head}_motif_class.tsv
      cluster_final, class: "unmatched (core promoter / repeat)" for v30
      `unvalidated` clusters and the core-promoter clusters below, else "TF-matched"
  alignment_qc.tsv
      per cluster and head: constituents, median alignment correlation, and the
      correlation of a both-heads average built the same way with v30's CWM
      (a check that the averaging reproduces v30's)

Only clusters in v30's filtered compendium are exported; constituents its
cleaning removed are left out. Constituents come from
motifcompendium/encode_v30_procap/motifcompendium_{head}_pattern_to_cluster.tsv
(build_encode_mapping.py).

Usage:
    python src/bpnet/motifcompendium/export_encode_figure_format.py
"""

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_COMPENDIUM_DIR = Path(
    "/oak/stanford/groups/akundaje/cmyun/motifcompendium/encode/pipeline/"
    "pipeline_cpm0.88_rec_clean0.1_force0.92_v30/procapnet/combined"
)
MAPPING_DIR = REPO_ROOT / "motifcompendium" / "encode_v30_procap"
DEFAULT_OUT_DIR = MAPPING_DIR / "figure_format"
MODISCO_DIR = REPO_ROOT / "modisco" / "bpnet"
HEADS = ["count", "profile"]
V30_HEAD = {"count": "counts", "profile": "profile"}
# Core-promoter elements that v30 labels after the nearest TF match
CORE_PROMOTER = {
    "ProCap_NACC2_0", "ProCap_NACC2_2",            # CA-Inr (v30 index 4; NACC2_2 is TG/CA, index 210)
    "ProCap_SRY_0",                                # CA-Inr, TCAGT form (v30 index 18)
    "ProCap_PRDM14_0",                             # TA-Inr (v30 index 20)
    "ProCap_TBP_0",                                # TATA
    "ProCap_CPEB1_0", "ProCap_CPEB1-TBP_0",        # TATA (reverse strand) and composites
    "ProCap_CPEB1::KLF-SP_0",
}
UNMATCHED = "unmatched (core promoter / repeat)"
MIN_OVERLAP = 0.6  # aligned constituent must cover >= this fraction of the shorter CWM


def read_meme(path):
    """{name: (w, 4) array} from a MEME file whose matrices hold signed CWMs."""
    motifs, name, rows = {}, None, []
    for line in open(path):
        if line.startswith("MOTIF"):
            if name:
                motifs[name] = np.array(rows, dtype=np.float64)
            name, rows = line.split()[1], []
        elif name and re.match(r"^\s*-?\d", line):
            rows.append([float(x) for x in line.split()])
    if name:
        motifs[name] = np.array(rows, dtype=np.float64)
    return motifs


def best_alignment(ref, x):
    """Place x (L, 4) onto ref's frame (w, 4) at the shift/strand with the highest
    Pearson correlation over the overlap. Returns (placed (w,4), corr)."""
    w, L = len(ref), len(x)
    best = (-np.inf, None)
    for strand, xs in (("+", x), ("-", x[::-1, ::-1])):
        for s in range(-(L - 1), w):  # x[i] sits at ref position i + s
            lo, hi = max(0, s), min(w, s + L)
            if hi - lo < MIN_OVERLAP * min(w, L):
                continue
            a, b = ref[lo:hi].ravel(), xs[lo - s : hi - s].ravel()
            if a.std() == 0 or b.std() == 0:
                continue
            c = np.corrcoef(a, b)[0, 1]
            if c > best[0]:
                placed = np.zeros_like(ref)
                placed[lo:hi] = xs[lo - s : hi - s]
                best = (c, placed)
    return best[1], best[0]


def weighted_mean(placed, weights):
    w = np.asarray(weights, dtype=np.float64)
    return (np.stack(placed) * w[:, None, None]).sum(axis=0) / w.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compendium-dir", type=Path, default=DEFAULT_COMPENDIUM_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = pl.read_csv(args.compendium_dir / "metadata" / "motifcompendium_modelcluster_filtered_metadata.tsv",
                       separator="\t", infer_schema_length=0)
    meta = meta.with_columns(cluster_final=pl.col("MCID").str.extract(r"\.(\d+)$").cast(pl.Int64))
    assert meta["cluster_final"].n_unique() == meta.height, "MCID-derived ids are not unique"
    ref_cwms = read_meme(args.compendium_dir / "export" / "motifcompendium_modelcluster_filtered.meme.txt")
    missing = set(meta["name"]) - set(ref_cwms)
    assert not missing, f"no MEME CWM for {sorted(missing)[:5]}"
    by_name = {r["name"]: r for r in meta.iter_rows(named=True)}

    # Constituents of both heads, with per-pattern CWMs and seqlet counts from our MoDISco h5s
    cons = {}
    for head in HEADS:
        m = pl.read_csv(MAPPING_DIR / f"motifcompendium_{head}_pattern_to_cluster.tsv", separator="\t")
        rows = []
        for e, g in m.group_by("experiment"):
            e = e[0] if isinstance(e, tuple) else e
            with h5py.File(MODISCO_DIR / f"{e}_{head}.modisco.h5", "r") as f:
                for r in g.iter_rows(named=True):
                    grp, pat = r["local_motif_name"].split(".")
                    p = f[grp][pat]
                    rows.append(dict(experiment=e, local_motif_name=r["local_motif_name"],
                                     v30_name=r["compendium_motif_name"], head=head,
                                     num_seqlets=int(p["seqlets"]["n_seqlets"][()][0]),
                                     cwm=p["contrib_scores"][:].astype(np.float64)))
        cons[head] = rows
        print(f"{head}: {len(rows):,} constituents read", flush=True)

    qc = []
    averages = {head: {} for head in HEADS}
    for name, ref in ref_cwms.items():
        aligned = {}
        for head in HEADS:
            aligned[head] = []
            for c in (r for r in cons[head] if r["v30_name"] == name):
                placed, corr = best_alignment(ref, c["cwm"])
                aligned[head].append((placed, corr, c["num_seqlets"]))
        both = aligned["count"] + aligned["profile"]
        mixed_check = np.corrcoef(weighted_mean([a[0] for a in both], [a[2] for a in both]).ravel(), ref.ravel())[0, 1]
        for head in HEADS:
            if not aligned[head]:
                continue
            averages[head][name] = weighted_mean([a[0] for a in aligned[head]], [a[2] for a in aligned[head]])
            qc.append(dict(v30_name=name, head=head, constituents=len(aligned[head]),
                           median_alignment_corr=round(float(np.median([a[1] for a in aligned[head]])), 3),
                           head_vs_v30_corr=round(float(np.corrcoef(averages[head][name].ravel(), ref.ravel())[0, 1]), 3),
                           both_heads_rebuilt_vs_v30_corr=round(float(mixed_check), 3)))
    pl.DataFrame(qc).write_csv(args.out_dir / "alignment_qc.tsv", separator="\t")

    for head in HEADS:
        c = pl.DataFrame([{k: v for k, v in r.items() if k != "cwm"} for r in cons[head]])
        agg = (c.group_by("v30_name").agg(
                    n_motifs=pl.len(), total_seqlets=pl.col("num_seqlets").sum(),
                    n_experiments=pl.col("experiment").n_unique(),
                    experiments=pl.col("experiment").unique().sort().str.join(",")))
        md = (agg.join(meta.select(pl.col("name").alias("v30_name"), "cluster_final", "MCID", "posneg",
                                   pl.col("label").alias("jaspar_name"),
                                   pl.col("best_label_reference_score0").cast(pl.Float64).alias("jaspar_score"),
                                   "label_confidence", pl.col("head").alias("v30_heads")), on="v30_name")
                 .with_columns(jaspar_name=pl.when(pl.col("jaspar_name") == "unvalidated").then(None).otherwise(pl.col("jaspar_name")))
                 .select("cluster_final", "v30_name", "MCID", "n_motifs", "total_seqlets", "n_experiments", "experiments",
                         "posneg", "jaspar_name", "jaspar_score", "label_confidence", "v30_heads")
                 .sort("cluster_final"))
        md.write_csv(args.out_dir / f"motifcompendium_{head}_cluster_metadata.tsv", separator="\t")
        ids = dict(zip(md["v30_name"], md["cluster_final"]))
        pn = dict(zip(md["v30_name"], md["posneg"]))
        c.select("experiment", "local_motif_name",
                 pl.col("v30_name").map_elements(lambda n: f"{pn[n]}_patterns.{ids[n]}", return_dtype=pl.Utf8).alias("compendium_motif_name"),
                 "v30_name").sort("experiment", "local_motif_name") \
         .write_csv(args.out_dir / f"motifcompendium_{head}_pattern_to_cluster.tsv", separator="\t")
        pl.DataFrame({"cluster_final": md["cluster_final"],
                      "class": [UNMATCHED if (n in CORE_PROMOTER or by_name[n]["label"] == "unvalidated") else "TF-matched"
                                for n in md["v30_name"]]}) \
          .write_csv(args.out_dir / f"motifcompendium_{head}_motif_class.tsv", separator="\t")
        for suffix, source in (("", averages[head]), ("_mixed", ref_cwms)):
            with h5py.File(args.out_dir / f"motifcompendium_{head}_cluster_averages{suffix}.h5", "w") as f:
                for n in md["v30_name"]:
                    g = f.require_group(f"{pn[n]}_patterns").create_group(str(ids[n]))
                    g.create_dataset("contrib_scores", data=source[n].astype(np.float32))
                    g.attrs["v30_name"] = n
        print(f"{head}: {md.height} clusters, {c.height:,} constituents -> {args.out_dir}")
    (args.out_dir / "SOURCE.txt").write_text(
        f"Built by src/bpnet/motifcompendium/export_encode_figure_format.py from {args.compendium_dir}\n"
        f"(filtered metadata, MEME export) and {MAPPING_DIR}/motifcompendium_{{head}}_pattern_to_cluster.tsv.\n")


if __name__ == "__main__":
    main()
