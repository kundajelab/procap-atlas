#!/usr/bin/env python3
"""Stage the Fi-NeMo hit calls for the HF procap-atlas-motifs dataset.

For each of the 219 capped experiments x both heads, reads the final linked
hits (hitcalls/bpnet/{exp}_{head}/trimcoords-*_min6bp/hits_linked_encode_v30.tsv.gz:
hits_filtered rows with ENCODE MotifCompendium v30 labels and, in the profile
head, core-promoter tiers) and writes, under
hf_staging/procap-atlas-motifs/hits/ by default:

  {exp}_{head}.hits.tsv.gz      the linked hits plus two flags:
      reportable        hit is linked to a v30 cluster and, for the
                        core-promoter clusters (TATA, TA-Inr, CA-Inr and the
                        untiered TG/CA negative cluster), is in the broad tier
                        or better. Count-head core-promoter hits are untiered,
                        so never reportable. Use this for hit counts.
      positive_pattern  hit comes from a positive-contribution TF-MoDISco pattern
  run_metadata/{exp}_{head}/{parameters.json, motif_data.tsv, peaks_qc.tsv.gz}
                                Fi-NeMo parameters (paths made relative to the
                                repository), per-motif data and per-region QC.
                                Packed into run_metadata_{head}.tar.gz by --pack.
  reports/{exp}_{head}.report.tar.gz
                                the Fi-NeMo report archive (cleanup_hitcalls.py
                                --archive-reports). Packed into reports_{head}.tar by --pack.
  hit_counts_shard{I}.tsv       per run: peaks, filtered, linked, reportable,
                                reportable positive hits and merged loci.

Excluded: the 4 uncapped experiments and ENCSR973QQI (no v30 labels), and the
raw hits_unique (core-promoter motifs are heavily overcalled before tiering).

Usage (CPU, Slurm; --shard splits the 438 runs, --pack runs once after all shards):
    python src/bpnet/hitcall/export_hf_hits.py --shard 0/8
    python src/bpnet/hitcall/export_hf_hits.py --pack
"""

import argparse
import glob
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compressed_io  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
HITCALLS = REPO_ROOT / "hitcalls" / "bpnet"
STAGING = REPO_ROOT / "hf_staging" / "procap-atlas-motifs" / "hits"
EXCLUDE = {"ENCSR882DWM", "ENCSR114HGS", "ENCSR756TPG", "ENCSR149ZRX",  # uncapped
           "ENCSR973QQI"}                                                # anomalous (red flag)
CORE = {"ProCap_TBP_0", "ProCap_PRDM14_0", "ProCap_NACC2_0", "ProCap_SRY_0", "ProCap_NACC2_2"}
TIERS = {"high", "mid", "broad"}
# Absolute path prefixes in parameters.json, replaced by repository-relative paths.
PATH_PREFIXES = (str(REPO_ROOT) + "/", "/scratch/users/ayhe/procap-atlas/")


def runs():
    out = []
    for d in sorted(glob.glob(str(HITCALLS / "*_*" / "trimcoords-*_trim_coords_min6bp"))):
        d = Path(d)
        if not d.name.endswith("_min6bp"):
            continue
        exp, head = d.parent.name.rsplit("_", 1)
        if exp not in EXCLUDE and head in ("count", "profile"):
            out.append((exp, head, d))
    return out


def merged_loci(h: pd.DataFrame) -> int:
    n = 0
    for _, g in h.sort_values(["chr", "start"]).groupby("chr", sort=False):
        s, e = g["start"].to_numpy(), g["end"].to_numpy()
        n += 1 + int((s[1:] >= np.maximum.accumulate(e)[:-1]).sum())
    return n


def relative_params(path: Path) -> str:
    params = json.loads(path.read_text())
    for k, v in params.items():
        if isinstance(v, str):
            for prefix in PATH_PREFIXES:
                if v.startswith(prefix):
                    params[k] = v[len(prefix):]
    return json.dumps(params, indent=4) + "\n"


def export_run(exp, head, d, out):
    h = pd.read_csv(d / "hits_linked_encode_v30.tsv.gz", sep="\t", low_memory=False)
    name = h["compendium_motif_name"]
    core = name.isin(CORE)
    tiered = core & h["core_tier"].isin(TIERS) if "core_tier" in h else core & False
    h["reportable"] = name.notna() & (~core | tiered)
    h["positive_pattern"] = h["motif_name"].str.startswith("pos_")
    tmp = out / f"{exp}_{head}.hits.tsv.gz.tmp"
    h.to_csv(tmp, sep="\t", index=False, compression={"method": "gzip", "compresslevel": 6})
    tmp.rename(out / f"{exp}_{head}.hits.tsv.gz")

    meta = out / "run_metadata" / f"{exp}_{head}"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "parameters.json").write_text(relative_params(d / "parameters.json"))
    shutil.copy(compressed_io.resolve(d / "motif_data.tsv"), meta)
    qc = compressed_io.resolve(d / "peaks_qc.tsv")
    if qc.suffix == ".gz":
        shutil.copy(qc, meta / "peaks_qc.tsv.gz")
    else:
        with open(qc, "rb") as src, open(meta / "peaks_qc.tsv.gz", "wb") as dst:
            subprocess.run(["gzip", "-c"], stdin=src, stdout=dst, check=True)
    report = d / "report.tar.gz"
    if report.exists():
        shutil.copy(report, out / "reports" / f"{exp}_{head}.report.tar.gz")

    peaks = len(pd.read_csv(qc, sep="\t", usecols=[0]))
    keep = h["reportable"] & h["positive_pattern"]
    return dict(experiment=exp, head=head, peaks=peaks, filtered=len(h), linked=int(name.notna().sum()),
                reportable=int(h["reportable"].sum()), reportable_positive=int(keep.sum()),
                reportable_positive_loci=merged_loci(h.loc[keep, ["chr", "start", "end"]]),
                report_archive=report.exists())


def pack(out):
    for head in ("count", "profile"):
        with tarfile.open(out / f"run_metadata_{head}.tar.gz", "w:gz") as tar:
            for d in sorted((out / "run_metadata").glob(f"*_{head}")):
                tar.add(d, arcname=f"run_metadata_{head}/{d.name}")
        reports = sorted((out / "reports").glob(f"*_{head}.report.tar.gz"))
        with tarfile.open(out / f"reports_{head}.tar", "w") as tar:
            for r in reports:
                tar.add(r, arcname=f"reports_{head}/{r.name}")
        print(f"{head}: packed {len(reports)} reports")
    shutil.rmtree(out / "run_metadata")
    shutil.rmtree(out / "reports")
    shards = sorted(out.glob("hit_counts_shard*.tsv"))
    counts = pd.concat([pd.read_csv(s, sep="\t") for s in shards]).sort_values(["experiment", "head"])
    counts.to_csv(out / "hit_counts.tsv", sep="\t", index=False)
    for s in shards:
        s.unlink()
    print(f"hit_counts.tsv: {counts.experiment.nunique()} experiments, {len(counts)} runs")
    for head, g in counts.groupby("head"):
        r = g.reportable_positive_loci / g.peaks
        print(f"  {head}: reportable positive loci per peak, median {r.median():.1f} "
              f"(10th-90th {r.quantile(.1):.1f}-{r.quantile(.9):.1f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=STAGING)
    ap.add_argument("--shard", default="0/1", metavar="I/N")
    ap.add_argument("--pack", action="store_true", help="after all shards: pack metadata and reports, merge counts")
    args = ap.parse_args()
    if args.pack:
        pack(args.out)
        return
    i, n = (int(x) for x in args.shard.split("/"))
    (args.out / "reports").mkdir(parents=True, exist_ok=True)
    rows = []
    for exp, head, d in runs()[i::n]:
        rows.append(export_run(exp, head, d, args.out))
        print(exp, head, rows[-1]["reportable"], flush=True)
    pd.DataFrame(rows).to_csv(args.out / f"hit_counts_shard{i}.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
