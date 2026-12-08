#!/usr/bin/env python3
"""Per-experiment Fi-NeMo hit density (hits per peak), for the manuscript and the HF hits bundle.

Reads hits_linked_encode_v30.tsv.gz and peaks_qc.tsv for every
hitcalls/bpnet/{exp}_{head}/trimcoords-*_min6bp dir (219 capped experiments x
both heads) and writes one row per experiment x head. Each count column is a
stricter filter than the one before it:

  peaks       regions hit-called (peaks_qc.tsv rows; 2,114 bp around each summit,
              the same window as ProCapNet's +/-1,057 bp)
  filtered    every Fi-NeMo filtered hit (the linked file has the same rows)
  linked      hits whose local motif is in the v30 compendium
  reportable  linked, minus core-promoter hits below the broad tier. The count
              head has no core-promoter tiers, so its core-promoter hits are all dropped
  pos         reportable, positive-contribution patterns only
  pos_loci    pos with overlapping hits merged into one locus (ProCapNet kept one
              instance per position; Cochran et al. 2024 report ~6 per peak, profile task)
  pos_klf_sp, pos_etv
              pos hits whose compendium_label is exactly KLF-SP / ETV, the two
              families that dominate the count head

Then prints per-head medians (10th-90th percentile) of each count and of each per peak.
Experiments run in parallel, one worker per experiment x head dir; with 24
workers the atlas takes ~4 min (it reads ~17 GB of gzipped hits from Oak).

Usage:
    python src/analysis/hit_density_summary.py
    python src/analysis/hit_density_summary.py --workers 8 --out /path/to/hit_density_per_experiment.tsv
"""
import argparse
import glob
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DROP = {"ENCSR882DWM", "ENCSR114HGS", "ENCSR756TPG", "ENCSR149ZRX",  # uncapped
        "ENCSR973QQI"}                                                # anomalous / blacklisted
CORE = {"ProCap_TBP_0", "ProCap_PRDM14_0", "ProCap_NACC2_0", "ProCap_SRY_0", "ProCap_NACC2_2"}
TIERS = {"high", "mid", "broad"}
COUNT_COLS = ["filtered", "linked", "reportable", "pos", "pos_loci"]


def merged_loci(h: pd.DataFrame) -> int:
    """Number of loci after merging overlapping [start, end) intervals per chromosome."""
    h = h.sort_values(["chr", "start"])
    n = 0
    for _, g in h.groupby("chr", sort=False):
        s, e = g["start"].to_numpy(), g["end"].to_numpy()
        prev_end = np.maximum.accumulate(e)[:-1]
        n += 1 + int((s[1:] >= prev_end).sum())
    return n


def count_dir(d) -> dict:
    """Count one experiment x head hit-call dir."""
    exp, head = Path(d).parent.name.rsplit("_", 1)
    cols = ["chr", "start", "end", "motif_name", "compendium_motif_name", "compendium_label"]
    if head == "profile":
        cols.append("core_tier")
    h = pd.read_csv(Path(d) / "hits_linked_encode_v30.tsv.gz", sep="\t", usecols=cols)
    with open(Path(d) / "peaks_qc.tsv") as f:
        peaks = sum(1 for _ in f) - 1
    linked = h["compendium_motif_name"].notna()
    core = h["compendium_motif_name"].isin(CORE)
    tiered = core & h["core_tier"].isin(TIERS) if head == "profile" else core & False
    rep = linked & (~core | tiered)
    pos = rep & h["motif_name"].str.startswith("pos")
    return dict(experiment=exp, head=head, peaks=peaks, filtered=len(h),
                linked=int(linked.sum()), reportable=int(rep.sum()),
                pos=int(pos.sum()), pos_loci=merged_loci(h.loc[pos, ["chr", "start", "end"]]),
                pos_klf_sp=int((pos & (h["compendium_label"] == "KLF-SP")).sum()),
                pos_etv=int((pos & (h["compendium_label"] == "ETV")).sum()))


def hit_dirs(hitcall_dir: Path) -> list[str]:
    return [d for d in sorted(glob.glob(str(hitcall_dir / "*_*" / "trimcoords-*min6bp")))
            if Path(d).parent.name.rsplit("_", 1)[0] not in DROP]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hitcall-dir", type=Path, default=REPO_ROOT / "hitcalls" / "bpnet")
    ap.add_argument("--out", type=Path,
                    default=REPO_ROOT / "figures" / "motif_atlas" / "hit_density_per_experiment.tsv")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    dirs = hit_dirs(args.hitcall_dir)
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(count_dir, dirs):
            rows.append(r)
            print(f"[{len(rows)}/{len(dirs)}]", r["experiment"], r["head"],
                  f"{r['pos_loci'] / r['peaks']:.2f} pos_loci/peak", flush=True)

    p = pd.DataFrame(rows).sort_values(["experiment", "head"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(args.out, sep="\t", index=False)
    print(f"\nWrote {args.out}: {p.experiment.nunique()} experiments, {len(p)} experiment x head\n")
    for head, g in p.groupby("head"):
        print(f"== {head} (n={len(g)})")
        for c in ["peaks"] + COUNT_COLS:
            q = g[c].quantile([0.1, 0.5, 0.9])
            line = f"  {c:10s} median {q[0.5]:>11,.0f} ({q[0.1]:,.0f}-{q[0.9]:,.0f})"
            if c != "peaks":
                r = (g[c] / g["peaks"]).quantile([0.1, 0.5, 0.9])
                line += f"   per peak {r[0.5]:.1f} ({r[0.1]:.1f}-{r[0.9]:.1f})"
            print(line)
        share = (g["pos_klf_sp"] + g["pos_etv"]) / g["pos"]
        q = share.quantile([0.1, 0.5, 0.9])
        print(f"  KLF-SP+ETV share of pos  {q[0.5]:.1%} ({q[0.1]:.1%}-{q[0.9]:.1%})")


if __name__ == "__main__":
    main()
