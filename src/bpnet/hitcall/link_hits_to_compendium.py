"""Relabel per-experiment Fi-NeMo hits with their atlas-wide MotifCompendium
cluster identity.

call_hits_bpnet.py calls hits against each experiment's own per-experiment
MoDISco motif set by default, so a hit's `motif_name` (e.g.
`pos_patterns.pattern_3`) is only meaningful within that experiment -- the
same string means a different motif in a different experiment. This script
adds a `compendium_motif_name` column (e.g. `pos_patterns.42`) giving the
atlas-wide MotifCompendium cluster each local motif was assigned to, via the
mapping table `src/bpnet/motifcompendium/cluster_motifs.py` exports
(`motifcompendium_{head}_pattern_to_cluster.tsv`), so hits become
cross-experiment comparable without having had to pay for calling hits
against the full atlas-wide motif set in the first place.

Requires cluster_motifs.py to have already been run for the requested head
(it builds the mapping from every experiment's own per-experiment motifs, so
it must be rerun whenever new experiments are added). Also requires
call_hits_bpnet.py to have been run for this experiment/head with the
default (per-experiment) motif source -- not --modisco-h5 pointed at the
compendium.

Usage:
    python src/bpnet/hitcall/link_hits_to_compendium.py -e ENCSR882DWM
    python src/bpnet/hitcall/link_hits_to_compendium.py -e ENCSR882DWM --head count
    python src/bpnet/hitcall/link_hits_to_compendium.py -e ENCSR882DWM --min-trim-len 6
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

import compressed_io
from call_hits_bpnet import resolve_experiment_paths, resolve_hits_path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-e",
        "--experiment",
        type=str,
        required=True,
        help="experiment accession ID (e.g. ENCSR882DWM)",
    )
    parser.add_argument(
        "-m",
        "--model-dir",
        type=str,
        default=None,
        help="override model directory, default derived from config",
    )
    parser.add_argument(
        "--head",
        type=str,
        default="profile",
        choices=["profile", "count"],
        help="attribution/motif head the hits were called against (default: profile)",
    )
    parser.add_argument(
        "--mapping-tsv",
        type=str,
        default=None,
        help=(
            "override the pattern-to-cluster mapping TSV; default is "
            "motifcompendium/bpnet/motifcompendium_{head}_pattern_to_cluster.tsv "
            "(cluster_motifs.py output)"
        ),
    )
    parser.add_argument(
        "--compendium-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "override the compendium directory (default: motifcompendium/bpnet/). "
            "Use to point at a force-merged compendium without specifying "
            "individual file paths. --mapping-tsv takes precedence."
        ),
    )
    parser.add_argument(
        "--min-trim-len",
        type=int,
        default=None,
        metavar="BP",
        help=(
            "must match the value hitcall/launch.py was run with, if any -- "
            "resolves the same per-experiment trim-coords-suffixed output "
            "directory rather than the plain {model_dir_name}_{head}/ one."
        ),
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default="hits_linked.tsv",
        help=(
            "output filename inside the hits directory (default: hits_linked.tsv). "
            "Use a different name to link against a second compendium without "
            "overwriting the first, e.g. hits_linked_encode_v30.tsv"
        ),
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="must match call_hits_bpnet.py's --output-tag, if any",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    _, hits_dir, _, _ = resolve_experiment_paths(
        args.experiment, args.head, args.min_trim_len, args.model_dir,
        args.output_tag,
    )

    # Prefer the most-processed hits available: cwm_similarity-filtered
    # (report_bpnet.py, which itself already reads hits_confidence_filtered.tsv/
    # hits_dedensified.tsv when present) > confidence-filtered
    # (filter_low_confidence_hits.py) > repeat-density-filtered
    # (filter_repeat_density.py) > raw deduplicated hits. Staleness-aware: a
    # rerun of an earlier stage with different settings makes a later
    # stage's file stale, so it's skipped in favor of the rerun's output.
    hits_path = resolve_hits_path(hits_dir, verbose=args.verbose)

    if args.mapping_tsv:
        mapping_path = Path(args.mapping_tsv)
    else:
        mc_dir = args.compendium_dir or (REPO_ROOT / "motifcompendium" / "bpnet")
        mapping_path = mc_dir / f"motifcompendium_{args.head}_pattern_to_cluster.tsv"

    if hits_path is None:
        print(f"Error: no hits found in {hits_dir}", file=sys.stderr)
        print("Run call_hits_bpnet.py first.", file=sys.stderr)
        sys.exit(1)
    if not compressed_io.exists(mapping_path):
        print(f"Error: pattern-to-cluster mapping not found: {mapping_path}", file=sys.stderr)
        print("Run src/bpnet/motifcompendium/cluster_motifs.py first.", file=sys.stderr)
        sys.exit(1)

    if args.verbose:
        print(f"Reading hits from {hits_path}")
        print(f"Reading mapping from {mapping_path}")

    hits = pd.read_csv(hits_path, sep="\t")
    mapping = pd.read_csv(compressed_io.resolve(mapping_path), sep="\t")
    # Any extra compendium_* columns (e.g. compendium_label) are carried over too
    keep = ["local_motif_name", "compendium_motif_name"] + [
        c for c in mapping.columns
        if c.startswith("compendium_") and c != "compendium_motif_name"
    ]
    mapping = mapping[mapping["experiment"] == args.experiment][keep]

    linked = hits.merge(
        mapping,
        left_on="motif_name",
        right_on="local_motif_name",
        how="left",
    ).drop(columns=["local_motif_name"])

    n_unmapped = int(linked["compendium_motif_name"].isna().sum())
    if n_unmapped:
        unmapped_motifs = sorted(
            linked.loc[linked["compendium_motif_name"].isna(), "motif_name"].unique()
        )
        print(
            f"WARNING: {n_unmapped}/{len(linked)} hits have no compendium mapping "
            f"(motif(s) {unmapped_motifs} missing from {mapping_path} for "
            f"experiment={args.experiment} -- cluster_motifs.py may need to be "
            "rerun to include this experiment).",
            file=sys.stderr,
        )

    out_path = hits_dir / args.out_name
    out_path = compressed_io.write_tsv(linked, out_path)

    n_compendium_motifs = linked["compendium_motif_name"].nunique()
    print(
        f"Linked {len(linked)} hits ({hits_path.name}) across "
        f"{hits['motif_name'].nunique()} local motifs to "
        f"{n_compendium_motifs} compendium clusters"
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
