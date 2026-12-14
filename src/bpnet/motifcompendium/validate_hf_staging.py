#!/usr/bin/env python3
"""Check the HF staging tree before upload: hf_staging/procap-atlas-motifs/.

motifcompendium/encode_v30 (export_v30_hf_bundle.py), per head:
  - metadata, motif_class and both CWM h5 files cover the same clusters;
  - each MEME file parses to one motif per cluster;
  - the logo archive holds every path in cluster_logo_paths.tsv;
  - every (experiment, local motif) in pattern_to_cluster exists in
    modisco/bpnet/{exp}_{head}.modisco.h5, the files on HF under modisco/;
  - each head-specific CWM correlates with its v30 (mixed) CWM (best shift/strand);
  - display_name is set for every cluster.
hits (export_hf_hits.py):
  - one hits file per run in hit_counts.tsv; each has reportable/positive_pattern
    and, for a sample, the row count hit_counts.tsv reports;
  - run_metadata archives contain no absolute paths.
Both: no file mentions /oak, /scratch or a user directory.

Exits non-zero on any failure.
    python src/bpnet/motifcompendium/validate_hf_staging.py
"""

import argparse
import re
import sys
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_encode_figure_format import best_alignment  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGING = REPO_ROOT / "hf_staging" / "procap-atlas-motifs"
MODISCO = REPO_ROOT / "modisco" / "bpnet"
LEAK = re.compile(rb"/oak/|/scratch/|/home/users/|ayhe")
FAILS = []


def check(ok, msg):
    print(("ok    " if ok else "FAIL  ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def h5_keys(path):
    with h5py.File(path, "r") as f:
        return {(g, int(k)): f[g][k]["contrib_scores"][:] for g in f for k in f[g]}


def compendium(root):
    for head in ("count", "profile"):
        pre = root / f"motifcompendium_{head}"
        meta = pd.read_csv(f"{pre}_cluster_metadata.tsv", sep="\t")
        cls = pd.read_csv(f"{pre}_motif_class.tsv", sep="\t")
        keys = {(f"{r.posneg}_patterns", int(r.cluster_final)) for r in meta.itertuples()}
        check(set(cls.cluster_final) == set(meta.cluster_final), f"{head}: motif_class covers the {len(meta)} clusters")
        spec, mixed = h5_keys(f"{pre}_cluster_averages.h5"), h5_keys(f"{pre}_cluster_averages_mixed.h5")
        check(set(spec) == keys and set(mixed) == keys, f"{head}: both h5 files hold exactly the metadata clusters")
        for suffix in ("", "_mixed"):
            text = Path(f"{pre}_cluster_averages{suffix}.meme").read_text()
            n = len(re.findall(r"^MOTIF ", text, re.M))
            check(n == len(meta), f"{head}: MEME{suffix} has {n} motifs")
        with tarfile.open(f"{pre}_cluster_logos.tar.gz") as tar:
            names = set(tar.getnames())
        paths = pd.read_csv(f"{pre}_cluster_logo_paths.tsv", sep="\t")
        want = set(paths.logo_fwd_svg) | set(paths.logo_rev_svg)
        check(want <= names and len(want) == 2 * len(meta), f"{head}: logo archive holds all {len(want)} logos")
        check(meta.display_name.notna().all(), f"{head}: display_name set for every cluster")

        p2c = pd.read_csv(f"{pre}_pattern_to_cluster.tsv", sep="\t")
        missing = 0
        for exp, g in p2c.groupby("experiment"):
            h5 = MODISCO / f"{exp}_{head}.modisco.h5"
            if not h5.exists():
                missing += len(g)
                continue
            with h5py.File(h5, "r") as f:
                missing += sum(1 for m in g.local_motif_name if m.replace(".", "/") not in f)
        check(missing == 0, f"{head}: all {len(p2c)} mapped patterns ({p2c.experiment.nunique()} experiments) exist in modisco h5s ({missing} missing)")

        corrs = {k: best_alignment(mixed[k].astype(float), spec[k].astype(float))[1] for k in keys}
        low = {k: c for k, c in corrs.items() if c < 0.8}
        check(not low, f"{head}: head-specific vs v30 CWM r min {min(corrs.values()):.2f}, median "
                       f"{np.median(list(corrs.values())):.2f}; {len(low)} below 0.8: {sorted(low)[:5]}")


def hits(root):
    counts = pd.read_csv(root / "hit_counts.tsv", sep="\t")
    check(counts.experiment.nunique() == 219 and len(counts) == 438, f"hit_counts: {counts.experiment.nunique()} experiments, {len(counts)} runs")
    files = {p.name for p in root.glob("*.hits.tsv.gz")}
    want = {f"{e}_{h}.hits.tsv.gz" for e, h in zip(counts["experiment"], counts["head"])}
    check(files == want, f"hits: {len(files)} files match hit_counts")
    for r in counts.sample(6, random_state=0).itertuples():
        f = root / f"{r.experiment}_{r[2]}.hits.tsv.gz"
        df = pd.read_csv(f, sep="\t", usecols=["reportable", "positive_pattern"])
        check(len(df) == r.filtered and int(df.reportable.sum()) == r.reportable,
              f"hits: {f.name} rows {len(df)} / reportable {int(df.reportable.sum())} match hit_counts")
    for head in ("count", "profile"):
        with tarfile.open(root / f"run_metadata_{head}.tar.gz") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            leaks = [m.name for m in members if m.name.endswith("parameters.json")
                     and LEAK.search(tar.extractfile(m).read())]
        check(not leaks and len([m for m in members if m.name.endswith("parameters.json")]) == 219,
              f"run_metadata_{head}: 219 parameters.json, {len(leaks)} with absolute paths")
        with tarfile.open(root / f"reports_{head}.tar") as tar:
            n = len([m for m in tar.getmembers() if m.isfile()])
        check(n == 219, f"reports_{head}.tar: {n} report archives")


def leaks(root):
    bad = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in (".tsv", ".md", ".html", ".meme", ".json", ".txt"):
            if LEAK.search(p.read_bytes()):
                bad.append(str(p.relative_to(root)))
    check(not bad, f"no absolute paths or user names in text files ({bad[:5]})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=STAGING)
    ap.add_argument("--skip-hits", action="store_true")
    args = ap.parse_args()
    compendium(args.root / "motifcompendium" / "encode_v30")
    if not args.skip_hits:
        hits(args.root / "hits")
    leaks(args.root)
    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
