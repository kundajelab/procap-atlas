#!/usr/bin/env python3
"""Assemble the ENCODE MotifCompendium v30 for the HF procap-atlas-motifs dataset.

Reads the figure-format export (export_encode_figure_format.py, then
merge_figure_format_clusters.py) and writes a staging directory, by default
hf_staging/procap-atlas-motifs/motifcompendium/encode_v30/. Nothing is uploaded.

Per head:
  motifcompendium_{head}_cluster_averages.h5        head-specific CWMs (modisco-lite layout)
  motifcompendium_{head}_cluster_averages_mixed.h5  v30's CWMs, pooled over both heads
  motifcompendium_{head}_cluster_averages.meme      the head-specific CWMs in MEME
  motifcompendium_{head}_cluster_averages_mixed.meme
  motifcompendium_{head}_pattern_to_cluster.tsv     (experiment, local motif) -> cluster
  motifcompendium_{head}_cluster_metadata.tsv       per-cluster stats, v30 name/MCID/label,
                                                    display_name, core_element, class, logo paths
  motifcompendium_{head}_motif_class.tsv            TF-matched vs unmatched (core promoter / repeat)
  motifcompendium_{head}_cluster_logo_paths.tsv     paths inside the logo archive
  motifcompendium_{head}_cluster_logos.tar.gz       {fwd,rev}/*.svg logos of the mixed (v30) CWMs, trimmed
  motifcompendium_{head}_cluster_summary.html       all clusters, logos inlined (self-contained)
plus PROVENANCE.md.

display_name is the manuscript's name for a cluster: the Figure 2 caption
(configs/figure2_v30_exemplars.tsv) where there is one, the core-promoter
element for the core-promoter clusters, otherwise v30's family label
(jaspar_name). v30's labels for the Initiators come from the closest JASPAR
motif (NACC2, PRDM14, SRY) and do not name what the motifs are.
core_element is set for the four core-promoter clusters whose hits are tiered
(configs/core_promoter_tiers.json).

As in the earlier build's MEME files, the MEME matrices hold signed CWM values,
not probabilities: the files are for loading CWMs, not for MEME Suite scanning.
Logos are trimmed with Fi-NeMo's rule (positions at >= 0.3 x the maximum
summed |contribution|, widened to >= 6 bp).

Usage (CPU; logos take a few minutes, so run it in Slurm):
    python src/bpnet/motifcompendium/export_v30_hf_bundle.py
"""

import argparse
import base64
import html
import json
import shutil
import subprocess
import tarfile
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
STAGING = REPO_ROOT / "hf_staging" / "procap-atlas-motifs" / "motifcompendium" / "encode_v30"
EXEMPLARS = REPO_ROOT / "configs" / "figure2_v30_exemplars.tsv"
TIERS = REPO_ROOT / "configs" / "core_promoter_tiers.json"
HEADS = ("count", "profile")
TRIM_THRESHOLD, TRIM_MIN_LEN = 0.3, 6
# Plain-text forms of the mathtext captions in the exemplar table.
MATHTEXT = {r"$\mathrm{\kappa}$": "κ", r"$\kappa$": "κ"}
# Untiered: all negative-contribution patterns with chance positioning (src/bpnet/README.md).
EXTRA_DISPLAY = {"ProCap_NACC2_2": "TG/CA (negative)"}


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
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, metadata={"Date": None})
    plt.close(fig)


def display_names() -> tuple[dict, dict]:
    ex = pd.read_csv(EXEMPLARS, sep="\t", comment="#")
    disp = {}
    for r in ex.itertuples():
        name = r.display_name if isinstance(r.display_name, str) and r.display_name else None
        if name:
            for k, v in MATHTEXT.items():
                name = name.replace(k, v)
            disp[r.v30_name] = name
    core = json.loads(TIERS.read_text())["clusters"]
    for v30, element in core.items():
        disp.setdefault(v30, element)
    disp.update({k: v for k, v in EXTRA_DISPLAY.items() if k not in disp})
    return disp, core


def summary_html(meta: pd.DataFrame, head: str, svgs: dict) -> str:
    cols = ["cluster_final", "display_name", "v30_name", "core_element", "posneg", "class",
            "jaspar_name", "jaspar_score", "n_motifs", "total_seqlets", "n_experiments"]

    def img(rel):
        b64 = base64.b64encode(svgs[rel]).decode()
        return f'<td><img src="data:image/svg+xml;base64,{b64}" height="40"></td>'

    rows = []
    for r in meta.to_dict("records"):  # dicts: "class" is not a valid attribute name
        cells = "".join(
            f"<td>{html.escape('' if pd.isna(r[c]) else (f'{r[c]:.3f}' if c == 'jaspar_score' else str(r[c])))}</td>"
            for c in cols)
        rows.append(f"<tr>{cells}{img(r['logo_fwd_svg'])}{img(r['logo_rev_svg'])}</tr>")
    header = "".join(f"<th>{c}</th>" for c in cols + ["logo (fwd)", "logo (rev)"])
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>ENCODE MotifCompendium v30 (PRO-cap, {head} head)</title></head><body>"
            f"<h1>ENCODE MotifCompendium v30: PRO-cap {head} head</h1>"
            f"<p>{len(meta)} clusters, sorted by number of experiments. Logos show the v30 CWM "
            f"(pooled over both heads), trimmed. display_name is the name used in the manuscript.</p>"
            f"<table border='1' cellspacing='0' cellpadding='3'><thead><tr>{header}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></body></html>")


def provenance(src: Path) -> str:
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    merges = "ProCap_SPI::ATF-CREB_0 -> ProCap_SPI_0"
    if "Then merged" in (src / "SOURCE.txt").read_text():
        merges = (src / "SOURCE.txt").read_text().split("Then merged by")[1].split(":", 1)[1].split("(")[0].strip()
    return f"""# Provenance: ENCODE MotifCompendium v30, PRO-cap subset

- **Compendium**: ENCODE MotifCompendium v30 (pipeline `cpm0.88_rec_clean0.1_force0.92`,
  MotifCompendium v1), built from this atlas's per-experiment TF-MoDISco results
  (`modisco/{{experiment}}_{{head}}.modisco.h5`) for 219 experiments (the 224 ENCODE
  PRO-cap experiments minus 4 uncapped libraries and ENCSR973QQI). v31 has
  identical CWMs for every cluster here.
- **Clustering**: Leiden clustering of TF-MoDISco motifs within each cell type at
  similarity 0.88, forced merging at 0.92, then both heads combined, so a
  cluster has one ID and one pooled CWM (`*_mixed`) across heads.
- **Quality control**: automatic sequence-quality filters (fewer than 100 seqlets
  or hits; truncated or negative-dominated; noisy or very broad; GC-biased, CpG,
  dinucleotide or tandem repeats; low complexity). A flagged motif or cluster is
  kept if its best single-motif match to the ENCODE 2026 HUMAN-QC reference
  database scores above 0.8. The score is the cosine similarity, at the best shift
  and strand, of information-content-scaled, unsigned, L2-normalised matrices.
- **Labels**: `jaspar_name`/`label_confidence` are v30's family labels (matches
  to the HUMAN-QC reference and a clustered in vitro reference). `display_name`
  is the manuscript's name; it differs from `jaspar_name` mainly for the core
  promoter elements (TATA, TA-Inr, CA-Inr).
- **Changes from v30**: one orientation-split pair is merged ({merges}): the
  ETS–CRE composite CCGGAAGTGACGT, CWM cosine 0.99 after reverse-complementing,
  labelled ETS:CRE (v30: SPI). Head-specific CWMs (`cluster_averages.h5`) are
  seqlet-weighted means of each cluster's constituent motifs in that head,
  aligned to the v30 CWM.
- **Build**: github.com/kundajelab/procap-atlas at {commit}:
  `src/bpnet/motifcompendium/build_encode_mapping.py`,
  `export_encode_figure_format.py`, `merge_figure_format_clusters.py`,
  `export_v30_hf_bundle.py`.
- **MEME files** hold signed CWM values, not probabilities. Use them to load
  CWMs, not for MEME Suite scanning.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=V30_DIR / "figure_format")
    p.add_argument("--out", type=Path, default=STAGING)
    args = p.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    disp, core = display_names()

    for head in HEADS:
        pre = f"motifcompendium_{head}"
        meta = pd.read_csv(args.src / f"{pre}_cluster_metadata.tsv", sep="\t")
        cls = pd.read_csv(args.src / f"{pre}_motif_class.tsv", sep="\t")
        meta = meta.merge(cls, on="cluster_final", how="left")
        meta = meta.sort_values(["n_experiments", "total_seqlets"], ascending=False).reset_index(drop=True)
        meta.insert(2, "display_name", [disp.get(v, j if isinstance(j, str) else v)
                                         for v, j in zip(meta.v30_name, meta.jaspar_name)])
        meta.insert(3, "core_element", meta.v30_name.map(core))

        for suffix in ("", "_mixed"):
            shutil.copy(args.src / f"{pre}_cluster_averages{suffix}.h5", args.out)
            write_meme(read_h5(args.src / f"{pre}_cluster_averages{suffix}.h5"), meta,
                       args.out / f"{pre}_cluster_averages{suffix}.meme")
        for name in ("pattern_to_cluster", "motif_class"):
            shutil.copy(args.src / f"{pre}_{name}.tsv", args.out)

        mixed = read_h5(args.src / f"{pre}_cluster_averages_mixed.h5")
        logo_root = args.out / f"{pre}_cluster_logos"
        for orient in ("fwd", "rev"):
            (logo_root / orient).mkdir(parents=True)
        fwd, rev, svgs = [], [], {}
        for rank, r in enumerate(meta.itertuples(), start=1):
            cwm = trim(mixed[(f"{r.posneg}_patterns", int(r.cluster_final))])
            stem = f"rank_{rank:04d}_cluster_{int(r.cluster_final):04d}"
            for orient, m, lst in (("fwd", cwm, fwd), ("rev", cwm[::-1, ::-1], rev)):
                rel = f"{orient}/{stem}_{orient}.svg"
                draw_logo(m, logo_root / rel)
                in_tar = f"{logo_root.name}/{rel}"  # path inside the logo archive
                svgs[in_tar] = (logo_root / rel).read_bytes()
                lst.append(in_tar)
        meta["logo_fwd_svg"], meta["logo_rev_svg"] = fwd, rev
        with tarfile.open(args.out / f"{pre}_cluster_logos.tar.gz", "w:gz") as tar:
            tar.add(logo_root, arcname=logo_root.name)
        shutil.rmtree(logo_root)
        meta[["cluster_final", "logo_fwd_svg", "logo_rev_svg"]].to_csv(
            args.out / f"{pre}_cluster_logo_paths.tsv", sep="\t", index=False)
        meta.to_csv(args.out / f"{pre}_cluster_metadata.tsv", sep="\t", index=False)
        (args.out / f"{pre}_cluster_summary.html").write_text(summary_html(meta, head, svgs))
        print(f"{head}: {len(meta)} clusters -> {args.out}")

    (args.out / "PROVENANCE.md").write_text(provenance(args.src))


if __name__ == "__main__":
    main()
