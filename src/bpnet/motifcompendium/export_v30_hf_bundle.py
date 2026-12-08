#!/usr/bin/env python3
"""Assemble the ENCODE MotifCompendium v30 in the HF procap-atlas-motifs layout.

Reads the figure-format export (export_encode_figure_format.py, then
merge_figure_format_clusters.py) and writes a staging directory whose
motifcompendium_{head}_* file names match what the dataset repo's
motifcompendium/ folder holds for the earlier in-house build. Nothing is
uploaded.

Per head:
  motifcompendium_{head}_cluster_averages.h5        head-specific CWMs (modisco-lite layout)
  motifcompendium_{head}_cluster_averages_mixed.h5  v30's CWMs, pooled over both heads
  motifcompendium_{head}_cluster_averages.meme      the head-specific CWMs in MEME
  motifcompendium_{head}_cluster_averages_mixed.meme
  motifcompendium_{head}_pattern_to_cluster.tsv     (experiment, local motif) -> cluster
  motifcompendium_{head}_cluster_metadata.tsv       per-cluster stats, v30 name/MCID/label, class, logo paths
  motifcompendium_{head}_motif_class.tsv            TF-matched vs unmatched (core promoter / repeat)
  motifcompendium_{head}_cluster_logo_paths.tsv
  motifcompendium_{head}_cluster_logos/{fwd,rev}/*.svg   logos of the mixed (v30) CWMs, trimmed
  motifcompendium_{head}_cluster_summary.html       all clusters with inline logos
plus SOURCE.txt.

As in the earlier build's MEME files, the MEME matrices hold signed CWM values,
not probabilities: the files are for loading CWMs, not for MEME Suite scanning.
Logos are trimmed with Fi-NeMo's rule (positions at >= 0.3 x the maximum
summed |contribution|, widened to >= 6 bp).

Usage (CPU; logos take a few minutes, so run it in Slurm):
    python src/bpnet/motifcompendium/export_v30_hf_bundle.py
"""

import argparse
import html
import shutil
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import logomaker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
V30_DIR = REPO_ROOT / "motifcompendium" / "encode_v30_procap"
HEADS = ("count", "profile")
TRIM_THRESHOLD, TRIM_MIN_LEN = 0.3, 6


def trim(cwm: np.ndarray) -> np.ndarray:
    mag = np.abs(cwm).sum(axis=1)
    if mag.max() <= 0:
        return cwm
    keep = np.flatnonzero(mag >= TRIM_THRESHOLD * mag.max())
    lo, hi = int(keep[0]), int(keep[-1]) + 1
    while hi - lo < TRIM_MIN_LEN and (lo > 0 or hi < len(cwm)):
        lo = lo - 1 if lo > 0 else lo
        hi = hi + 1 if hi - lo < TRIM_MIN_LEN and hi < len(cwm) else hi
    return cwm[lo:hi]


def read_h5(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        return {(g, int(k)): f[g][k]["contrib_scores"][:].astype(np.float64)
                for g in f for k in f[g]}


def write_meme(cwms: dict, meta: pd.DataFrame, path: Path) -> None:
    name = {(f"{r.posneg}_patterns", int(r.cluster_final)): r.v30_name for r in meta.itertuples()}
    with open(path, "w") as f:
        f.write("MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
                "Background letter frequencies:\nA 0.25 C 0.25 G 0.25 T 0.25\n\n")
        for key in sorted(cwms, key=lambda k: (k[1], k[0])):
            m = cwms[key]
            f.write(f"MOTIF cluster_final#{key[1]} {name.get(key, '')}\n")
            f.write(f"letter-probability matrix: alength= 4 w= {len(m)}\n")
            for row in m:
                f.write(" ".join(f"{v:.6f}" for v in row) + "\n")
            f.write("\n")


def draw_logo(cwm: np.ndarray, path: Path) -> None:
    df = pd.DataFrame(cwm, columns=list("ACGT"))
    fig, ax = plt.subplots(figsize=(max(1.5, 0.18 * len(df)), 1.0))
    logomaker.Logo(df, ax=ax, color_scheme="classic", baseline_width=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def summary_html(meta: pd.DataFrame, head: str) -> str:
    cols = ["cluster_final", "v30_name", "posneg", "class", "jaspar_name", "jaspar_score",
            "n_motifs", "total_seqlets", "n_experiments"]
    rows = []
    for r in meta.to_dict("records"):  # dicts: "class" is not a valid attribute name
        cells = "".join(
            f"<td>{html.escape('' if pd.isna(r[c]) else (f'{r[c]:.3f}' if c == 'jaspar_score' else str(r[c])))}</td>"
            for c in cols)
        logos = "".join(f'<td><img src="{html.escape(p)}" height="40"></td>'
                        for p in (r["logo_fwd_svg"], r["logo_rev_svg"]))
        rows.append(f"<tr>{cells}{logos}</tr>")
    header = "".join(f"<th>{c}</th>" for c in cols + ["logo (fwd)", "logo (rev)"])
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>ENCODE MotifCompendium v30 (PRO-cap, {head} head)</title></head><body>"
            f"<h1>ENCODE MotifCompendium v30: PRO-cap {head} head</h1>"
            f"<p>{len(meta)} clusters, sorted by number of experiments. Logos show the v30 CWM "
            f"(pooled over both heads), trimmed.</p>"
            f"<table border='1' cellspacing='0' cellpadding='3'><thead><tr>{header}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></body></html>")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=V30_DIR / "figure_format")
    p.add_argument("--out", type=Path, default=V30_DIR / "hf_bundle")
    args = p.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    for head in HEADS:
        pre = f"motifcompendium_{head}"
        meta = pd.read_csv(args.src / f"{pre}_cluster_metadata.tsv", sep="\t")
        cls = pd.read_csv(args.src / f"{pre}_motif_class.tsv", sep="\t")
        meta = meta.merge(cls, on="cluster_final", how="left")
        meta = meta.sort_values(["n_experiments", "total_seqlets"], ascending=False).reset_index(drop=True)

        for suffix in ("", "_mixed"):
            shutil.copy(args.src / f"{pre}_cluster_averages{suffix}.h5", args.out)
            write_meme(read_h5(args.src / f"{pre}_cluster_averages{suffix}.h5"), meta,
                       args.out / f"{pre}_cluster_averages{suffix}.meme")
        for name in ("pattern_to_cluster", "motif_class"):
            shutil.copy(args.src / f"{pre}_{name}.tsv", args.out)

        mixed = read_h5(args.src / f"{pre}_cluster_averages_mixed.h5")
        logo_dir = args.out / f"{pre}_cluster_logos"
        (logo_dir / "fwd").mkdir(parents=True)
        (logo_dir / "rev").mkdir(parents=True)
        fwd, rev = [], []
        for rank, r in enumerate(meta.itertuples(), start=1):
            cwm = trim(mixed[(f"{r.posneg}_patterns", int(r.cluster_final))])
            stem = f"rank_{rank:04d}_cluster_{int(r.cluster_final):04d}"
            for orient, m, lst in (("fwd", cwm, fwd), ("rev", cwm[::-1, ::-1], rev)):
                rel = f"{pre}_cluster_logos/{orient}/{stem}_{orient}.svg"
                draw_logo(m, args.out / rel)
                lst.append(rel)
        meta["logo_fwd_svg"], meta["logo_rev_svg"] = fwd, rev
        meta[["cluster_final", "logo_fwd_svg", "logo_rev_svg"]].to_csv(
            args.out / f"{pre}_cluster_logo_paths.tsv", sep="\t", index=False)
        meta.to_csv(args.out / f"{pre}_cluster_metadata.tsv", sep="\t", index=False)
        (args.out / f"{pre}_cluster_summary.html").write_text(summary_html(meta, head))
        print(f"{head}: {len(meta)} clusters -> {args.out}")

    (args.out / "SOURCE.txt").write_text(
        (args.src / "SOURCE.txt").read_text()
        + f"Assembled for HF by src/bpnet/motifcompendium/export_v30_hf_bundle.py from {args.src}.\n")


if __name__ == "__main__":
    main()
