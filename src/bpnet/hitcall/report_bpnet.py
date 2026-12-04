"""Generate a Fi-NeMo hit-calling report and filter hits by CWM similarity.

Runs `finemo report` on an existing `call_hits_bpnet.py` output directory and
uses its per-motif `cwm_similarity` metric -- the normalized dot product
between the CWM built from Fi-NeMo's own called hits and the reference motif
CWM -- as a quality gate. This follows the same principle as the Human
Development Multiomic Atlas fetal-atlas paper's hit-calling QC
(https://github.com/GreenleafLab/HDMA/blob/main/code/03-chrombpnet/02-compendium/06b-reconcile_hits.py),
which drops all hits for any motif whose hit-derived CWM correlates poorly
with the reference CWM (they used a 0.9 threshold on their `cwm_correlation`,
the equivalent metric in the older Fi-NeMo release they used).

--cwm-similarity-threshold's default is 0.8, not HDMA's 0.9:
filter_low_confidence_hits.py's hit_seqlet_confidence corroboration filter
substantially improves TATA/TA-Inr/GATA-family overcalling but doesn't
fully resolve it past 0.9 (e.g. TATA: 0.765 -> 0.853) -- 0.8 retains those
substantially-improved motifs instead of dropping them wholesale, while
still dropping motifs that remain clearly broken. See
filter_low_confidence_hits.py's module docstring and src/bpnet/README.md
for the full investigation.

Motifs that the ENCODE MotifCompendium v30 maps to a
--cwm-similarity-exempt-cluster are never dropped by the cutoff. The default
is the core-promoter clusters: TATA (ProCap_TBP_0), TA-Inr (ProCap_PRDM14_0)
and CA-Inr (ProCap_NACC2_0, ProCap_SRY_0, ProCap_NACC2_2). Their hit-derived
CWMs are diluted by background calls of these short, low-information motifs,
so their cwm_similarity sits near the cutoff (TATA ~0.78-0.83; TA-Inr median
0.875, with 24% of TA-Inr motifs failing in the 0.41 run) and the cutoff
otherwise removes all of a motif's calls, positioned sites included.
Core-promoter elements are judged by position instead (see
diagnose_motif_initiation.py and diagnose_hit_score_strata.py), and exempt
motifs still go through filter_low_confidence_hits.py.

`cwm_similarity` is computed from `regions.npz` + `hits.tsv` + the motif h5's
own CWMs, independent of TF-MoDISco seqlets, so `--no-recall` is always used
here for consistency between both motif sources this can run against: the
default per-experiment `modisco/bpnet/{experiment}_{head}.modisco.h5` is a
real TF-MoDISco-lite output and does retain seqlets, but the atlas-wide
MotifCompendium cluster-average h5 (`--modisco-h5` override,
`motifcompendium_{head}_cluster_averages.h5`) only stores averaged
`contrib_scores` per cluster, not seqlets, so seqlet-recall isn't available
in that mode. Even setting that aside, pooling seqlets across experiments
into one shared compendium cluster would make per-experiment recall
structurally biased low for any motif mostly discovered in other
experiments' peaks. cwm_similarity has no such issue, since it only compares
against this experiment's own called hits, in either mode.

If filter_repeat_density.py and/or filter_low_confidence_hits.py have been
run for this experiment/head, this reads their output
(hits_confidence_filtered.tsv, else hits_dedensified.tsv) instead of
hits_unique.tsv -- finemo report's own hits-directory mode always reads
hits.tsv regardless of filtering, so the filtered file is passed directly as
-H instead (deprecated-but-functional Fi-NeMo behavior) to get
cwm_similarity recomputed against the cleaned-up hit set. Picking which file
to use is staleness-aware (call_hits_bpnet.py's resolve_hits_path): if an
earlier stage was rerun with different settings (e.g. filter_repeat_density.py
with a new --cluster-window) after a later stage already ran, the later
stage's file is now stale and gets skipped in favor of the rerun's output,
rather than silently reporting on out-of-date hits.

Note: if call_hits_bpnet.py was run with --cwm-trim-thresholds/
--cwm-trim-coords overrides (e.g. from compute_trim_floor.py), `finemo
report` -- which only exposes a single global --cwm-trim-threshold, no
per-motif override -- can't exactly reproduce that trimming, so
cwm_similarity for those specific motifs may be computed against a slightly
different template width than was actually used to call hits.

`finemo report`'s own report.html visualizes the pre-filter hit set (from
`hits_unique.tsv`) only. This script additionally plots the cwm_similarity
distribution with the threshold marked, and re-runs Fi-NeMo's own
hit-stat/peak-distribution/co-occurrence plotting functions directly on the
post-filter hit set (`hits_filtered.tsv`), so the two are visually comparable
side by side rather than only having a pre-filter report and a plain
post-filter TSV.

Usage:
    python src/bpnet/hitcall/report_bpnet.py -e ENCSR882DWM
    python src/bpnet/hitcall/report_bpnet.py -e ENCSR882DWM --head count
    python src/bpnet/hitcall/report_bpnet.py -e ENCSR882DWM --cwm-similarity-threshold 0.85
"""

import argparse
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from finemo.evaluation import get_motif_occurences
from finemo.visualization import (
    plot_hit_peak_distributions,
    plot_hit_stat_distributions,
    plot_peak_motif_indicator_heatmap,
)

import compressed_io
from call_hits_bpnet import DEFAULT_CWM_TRIM_THRESHOLD, resolve_hits_path, trim_suffix

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
# ENCODE MotifCompendium v30 clusters exempt from the cwm_similarity cutoff
# (src/bpnet/motifcompendium/build_encode_mapping.py builds the mapping)
DEFAULT_EXEMPT_CLUSTERS = (
    "ProCap_TBP_0",     # TATA
    "ProCap_PRDM14_0",  # TA-Inr
    "ProCap_NACC2_0",   # CA-Inr (CTG/CAG)
    "ProCap_SRY_0",     # CA-Inr (TCAGT)
    "ProCap_NACC2_2",   # CA-Inr (TG/CA)
)
EXEMPT_MAPPING_TEMPLATE = str(
    REPO_ROOT / "motifcompendium" / "encode_v30_procap" / "motifcompendium_{head}_pattern_to_cluster.tsv"
)


def run(cmd, verbose):
    if verbose:
        print(" ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def plot_similarity_distribution(motif_report, threshold, out_path):
    """Histogram of per-motif cwm_similarity with the drop threshold marked."""
    similarities = motif_report["cwm_similarity"].to_numpy()
    n_dropped = int((similarities <= threshold).sum())

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(similarities, bins=30)
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("cwm_similarity")
    ax.set_ylabel("Number of motifs")
    ax.set_title(
        f"{n_dropped}/{motif_report.height} motifs at or below threshold "
        f"({threshold})"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_hit_comparison(hits, motif_names, out_dir):
    """Re-run Fi-NeMo's own hit-stat/peak-distribution/co-occurrence plots on
    an arbitrary hits DataFrame (used for both the pre- and post-filter sets),
    so the two are visually comparable side by side.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    hits_lazy = hits.lazy()
    occ_df, coocc = get_motif_occurences(hits_lazy, motif_names)
    plot_hit_stat_distributions(hits_lazy, motif_names, str(out_dir))
    plot_hit_peak_distributions(occ_df, motif_names, str(out_dir))
    plot_peak_motif_indicator_heatmap(coocc, motif_names, str(out_dir))


def exempt_local_motifs(mapping_path, experiment, clusters):
    """Local motif names (e.g. pos_patterns.pattern_12) of `experiment` that the
    pattern-to-cluster mapping assigns to any of `clusters`."""
    mapping = pl.read_csv(compressed_io.resolve(mapping_path), separator="\t")
    return set(
        mapping.filter(
            (pl.col("experiment") == experiment)
            & pl.col("compendium_motif_name").is_in(list(clusters))
        )["local_motif_name"].to_list()
    )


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
        "--modisco-h5",
        type=str,
        default=None,
        help=(
            "motif CWMs the hits were called against; must match what "
            "call_hits_bpnet.py used. Default is this experiment's own "
            "modisco/bpnet/{experiment}_{head}.modisco.h5."
        ),
    )
    parser.add_argument(
        "--cwm-trim-threshold",
        type=float,
        default=DEFAULT_CWM_TRIM_THRESHOLD,
        help=(
            "motif trim threshold; should match call_hits_bpnet.py's "
            "--cwm-trim-threshold (default: 0.3)"
        ),
    )
    parser.add_argument(
        "--cwm-trim-thresholds",
        type=str,
        default=None,
        help=(
            "path to the same -T/--cwm-trim-thresholds file call_hits_bpnet.py "
            "was run with, if any -- needed only to locate that run's output "
            "directory (encoded into the dir name via trim_suffix()); finemo "
            "report itself has no per-motif threshold override, so it can't "
            "exactly reproduce this trimming (see module docstring)"
        ),
    )
    parser.add_argument(
        "--cwm-trim-coords",
        type=str,
        default=None,
        help=(
            "path to the same -R/--cwm-trim-coords file call_hits_bpnet.py "
            "was run with, if any -- needed only to locate that run's output "
            "directory (encoded into the dir name via trim_suffix())"
        ),
    )
    parser.add_argument(
        "--cwm-similarity-exempt-cluster",
        type=str,
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "compendium cluster whose local motifs are never dropped by "
            "--cwm-similarity-threshold; repeatable (default: "
            f"{', '.join(DEFAULT_EXEMPT_CLUSTERS)}: the core-promoter clusters, "
            "TATA, TA-Inr and CA-Inr). Their hit-derived CWMs are diluted by "
            "background calls, so their cwm_similarity sits near the cutoff and "
            "the cutoff removes their positioned sites wholesale"
        ),
    )
    parser.add_argument(
        "--exempt-mapping-tsv",
        type=str,
        default=None,
        help=(
            "pattern-to-cluster mapping for --cwm-similarity-exempt-cluster "
            f"(default: {EXEMPT_MAPPING_TEMPLATE.format(head='{head}')})"
        ),
    )
    parser.add_argument(
        "--no-cwm-similarity-exempt",
        action="store_true",
        help="apply --cwm-similarity-threshold to every motif, with no exemptions",
    )
    parser.add_argument(
        "--modisco-region-width",
        type=int,
        default=1000,
        help=(
            "window TF-MoDISco took seqlets from; must match modisco/launch.py's "
            "-w/--window (default: 1000, its default). finemo report places "
            "seqlets and counts num_hits_restricted using this width, and its "
            "own default of 400 shifts every seqlet by (1000 - 400) / 2 = 300 bp"
        ),
    )
    parser.add_argument(
        "--cwm-similarity-threshold",
        type=float,
        default=0.8,
        help=(
            "drop all hits for motifs with cwm_similarity at or below this "
            "value (default: 0.8; the HDMA fetal atlas paper's own "
            "cwm_correlation filter uses 0.9, but K562 ENCSR220XSM's TATA "
            "box and other core-promoter motifs plateau around 0.85-0.9 "
            "even after filter_low_confidence_hits.py's hit_seqlet_confidence "
            "corroboration filter -- see that script's module docstring for "
            "the full investigation. Lowered to retain those motifs' "
            "substantially-improved-but-still-sub-0.9 hits instead of "
            "dropping them wholesale; motifs below 0.8 are still dropped)"
        ),
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help=(
            "must match call_hits_bpnet.py's --output-tag, if any -- resolves "
            "that run's tagged hits directory (a tag may include a "
            "lambda_{value} subdirectory, e.g. TAG/lambda_0.8)"
        ),
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    model_dir_name = Path(args.model_dir).name if args.model_dir else args.experiment
    suffix = trim_suffix(
        args.cwm_trim_threshold, args.cwm_trim_thresholds, args.cwm_trim_coords
    )
    if args.output_tag:
        suffix += f"_{args.output_tag}"
    # regions.npz is trim-independent and lives in the plain
    # {model_dir_name}_{head}/ cache dir; hits themselves live in that dir's
    # trim-suffixed subdirectory (see call_hits_bpnet.py).
    exp_dir = REPO_ROOT / "hitcalls" / "bpnet" / f"{model_dir_name}_{args.head}"
    hits_dir = exp_dir / suffix.lstrip("_") if suffix else exp_dir
    regions_npz = exp_dir / "regions.npz"
    # Prefer the most-processed pre-QC hits available: dropping dense
    # same-motif repeat clusters (filter_repeat_density.py), then a motif's
    # low-confidence hit mode (filter_low_confidence_hits.py), before
    # computing cwm_similarity lets a motif dragged down by that noise
    # (e.g. TATA/GATA) clear the QC threshold on its remaining real hits,
    # instead of losing every hit for that motif wholesale.
    # Staleness-aware: a rerun of an earlier stage with different settings
    # makes a later stage's file stale, so it's skipped in favor of the
    # rerun's output.
    hits_tsv = resolve_hits_path(
        hits_dir,
        stages=[
            "hits_confidence_filtered.tsv",
            "hits_dedensified.tsv",
            "hits_unique.tsv",
        ],
        verbose=args.verbose,
    )
    if hits_tsv is None:
        print(f"Error: no hits found in {hits_dir}", file=sys.stderr)
        print("Run call_hits_bpnet.py first.", file=sys.stderr)
        sys.exit(1)

    if args.modisco_h5:
        modisco_h5 = Path(args.modisco_h5)
    else:
        modisco_h5 = (
            REPO_ROOT
            / "modisco"
            / "bpnet"
            / f"{args.experiment}_{args.head}.modisco.h5"
        )

    for path, label in [
        (regions_npz, "regions.npz"),
        (hits_tsv, hits_tsv.name),
        (modisco_h5, "motif CWMs"),
    ]:
        if not Path(path).exists():
            print(f"Error: {label} not found: {path}", file=sys.stderr)
            print("Run call_hits_bpnet.py first.", file=sys.stderr)
            sys.exit(1)

    report_dir = hits_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    # finemo report's own (non-deprecated) directory mode always reads
    # hits.tsv from -H, ignoring any filtering; passing a direct .tsv path
    # instead (deprecated but functional Fi-NeMo behavior) is the only way
    # to have it recompute cwm_similarity against filter_repeat_density.py's/
    # filter_low_confidence_hits.py's cleaned-up hits, so only take that path
    # when one of those has actually been run. Compare against the logical
    # (uncompressed) name, since hits_tsv may resolve to hits_unique.tsv.gz.
    is_hits_unique = compressed_io.plain_name(hits_tsv).name == "hits_unique.tsv"
    with ExitStack() as stack:
        if is_hits_unique:
            hits_arg = str(hits_dir)
        else:
            # finemo's deprecated single-file -H mode dispatches on a
            # literal ".tsv" suffix; a ".tsv.gz" path fails that check and
            # gets silently treated as a directory instead. Decompress to a
            # real .tsv first rather than relying on finemo's own reader to
            # handle gzip, the same reasoning as compressed_io.ensure_plain's
            # other callers.
            hits_arg = str(stack.enter_context(compressed_io.ensure_plain(hits_tsv)))
        run(
            [
                "finemo",
                "report",
                "-r",
                str(regions_npz),
                "-H",
                hits_arg,
                "-m",
                str(modisco_h5),
                "-o",
                str(report_dir),
                "-t",
                str(args.cwm_trim_threshold),
                "-W",
                str(args.modisco_region_width),
                "-n",
            ],
            args.verbose,
        )

    motif_report_path = report_dir / "motif_report.tsv"
    motif_report = pl.read_csv(compressed_io.resolve(motif_report_path), separator="\t")
    low_similarity = motif_report.filter(
        pl.col("cwm_similarity") <= args.cwm_similarity_threshold
    )
    drop_motifs = set(low_similarity["motif_name"].to_list())

    exempt_clusters = [] if args.no_cwm_similarity_exempt else (
        args.cwm_similarity_exempt_cluster or list(DEFAULT_EXEMPT_CLUSTERS)
    )
    exempt_motifs = set()
    if exempt_clusters:
        mapping_path = Path(
            args.exempt_mapping_tsv
            or EXEMPT_MAPPING_TEMPLATE.format(head=args.head)
        )
        if not compressed_io.exists(mapping_path):
            print(
                f"Error: cwm_similarity exemption needs {mapping_path}; build it with "
                "src/bpnet/motifcompendium/build_encode_mapping.py, or pass "
                "--no-cwm-similarity-exempt",
                file=sys.stderr,
            )
            sys.exit(1)
        exempt_motifs = exempt_local_motifs(mapping_path, args.experiment, exempt_clusters)
        exempted = sorted(drop_motifs & exempt_motifs)
        drop_motifs -= exempt_motifs
        print(
            f"cwm_similarity exemption: {len(exempt_motifs)} local motif(s) map to "
            f"{exempt_clusters} ({mapping_path.name}); "
            f"{len(exempted)} would otherwise be dropped: {exempted}"
        )
        low_similarity = low_similarity.filter(~pl.col("motif_name").is_in(exempt_motifs))
    motif_names = motif_report["motif_name"].to_list()

    plot_similarity_distribution(
        motif_report,
        args.cwm_similarity_threshold,
        report_dir / "cwm_similarity_distribution.png",
    )

    print(
        f"{len(drop_motifs)}/{motif_report.height} motifs at or below "
        f"cwm_similarity {args.cwm_similarity_threshold}:"
    )
    for row in low_similarity.sort("cwm_similarity").iter_rows(named=True):
        print(
            f"  {row['motif_name']}: cwm_similarity={row['cwm_similarity']:.3f} "
            f"num_hits_total={row['num_hits_total']}"
        )

    hits = pl.read_csv(hits_tsv, separator="\t")
    hits_filtered = hits.filter(~pl.col("motif_name").is_in(drop_motifs))
    hits_filtered_path = compressed_io.write_tsv(hits_filtered, hits_dir / "hits_filtered.tsv")

    print(
        f"\nKept {hits_filtered.height}/{hits.height} hits "
        f"({hits.height - hits_filtered.height} dropped from "
        f"{len(drop_motifs)} low-similarity motifs)"
    )
    print(f"Wrote {hits_filtered_path}")

    comparison_dir = hits_dir / "comparison"
    plot_hit_comparison(hits, motif_names, comparison_dir / "pre_filter")
    plot_hit_comparison(hits_filtered, motif_names, comparison_dir / "post_filter")
    print(
        f"Wrote pre/post-filter comparison plots (hit-stat distributions, "
        f"hits-per-peak distributions, motif co-occurrence heatmap) to "
        f"{comparison_dir}"
    )


if __name__ == "__main__":
    main()
