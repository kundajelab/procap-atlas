#!/usr/bin/env python3
"""Write plot_figure2.py's exemplar tables for the v30 compendium from a curated list.

Reads configs/figure2_v30_exemplars.tsv (band, v30_name) and the v30
concentration tables (motif_group_concentration.py run on
motifcompendium/encode_v30_procap/figure_format), and writes into --fig-dir:

  motif_exemplars_count_ubiquitous.tsv / motif_exemplars_count_restricted.tsv
  motif_exemplars_profile_core.tsv and profile_names.tsv (cluster_final, name)

Display names are v30 cluster names without the "ProCap_" prefix (v30 label
plus its index), so clusters that share a family label (ETV_0, ETV_3, ETV_4)
survive plot_figure2.rank_for_panel()'s one-per-name dedup.

Usage:
    python src/analysis/build_figure2_v30_exemplars.py --fig-dir figures/motif_atlas/encode_v30
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MC = REPO_ROOT / "motifcompendium" / "encode_v30_procap" / "figure_format"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fig-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "figure2_v30_exemplars.tsv")
    args = parser.parse_args()
    cfg = pd.read_csv(args.config, sep="\t", comment="#")
    missing_all = []
    for head, bands in (("count", ("ubiquitous", "restricted")), ("profile", ("profile",))):
        meta = pd.read_csv(MC / f"motifcompendium_{head}_cluster_metadata.tsv", sep="\t")[["cluster_final", "v30_name"]]
        conc = pd.read_csv(args.fig_dir / f"motif_concentration_{head}_tissue.tsv", sep="\t").merge(meta, on="cluster_final")
        for band in bands:
            want = cfg[cfg["band"] == band]
            rows = conc.set_index("v30_name").reindex(want["v30_name"])
            missing = rows.index[rows["cluster_final"].isna()].tolist()
            missing_all += [f"{band}:{m}" for m in missing]
            rows = rows.dropna(subset=["cluster_final"]).reset_index()
            rows["cluster_final"] = rows["cluster_final"].astype(int)
            rows["jaspar_name"] = rows["v30_name"].str.removeprefix("ProCap_")
            rows["name_also_broad"] = False
            rows["lineage"] = rows["groups"].fillna("") if band == "restricted" else ""
            flags = dict(zip(want["v30_name"], want["display_rc"])) if "display_rc" in want.columns else {}
            rows["display_rc"] = rows["v30_name"].map(flags).fillna(False).astype(bool)
            if "preprint_slot" in want.columns:  # plot_figure2.py --preprint-layout
                rows["preprint_slot"] = rows["v30_name"].map(dict(zip(want["v30_name"], want["preprint_slot"])))
            if "display_name" in want.columns:  # Figure 2a-c captions (plot_figure2.py preprint_caption)
                shown = rows["v30_name"].map(dict(zip(want["v30_name"], want["display_name"])))
                rows["display_name"] = shown.where(shown.notna() & (shown.astype(str).str.strip() != ""),
                                                   rows["jaspar_name"])
            name = "motif_exemplars_profile_core.tsv" if band == "profile" else f"motif_exemplars_count_{band}.tsv"
            rows.drop(columns=["v30_name"]).to_csv(args.fig_dir / name, sep="\t", index=False)
            if band == "profile":
                rows[["cluster_final", "display_name" if "display_name" in rows else "jaspar_name"]].set_axis(
                    ["cluster_final", "name"], axis=1).to_csv(
                    args.fig_dir / "profile_names.tsv", sep="\t", index=False)
            print(f"{band}: {len(rows)} rows -> {args.fig_dir / name}")
    if missing_all:
        print(f"WARNING: not in the v30 concentration tables (prevalence < 2 or not in this head): {missing_all}", file=sys.stderr)


if __name__ == "__main__":
    main()
