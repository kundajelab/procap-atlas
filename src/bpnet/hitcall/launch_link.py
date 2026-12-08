#!/usr/bin/env python3
"""Submit SLURM jobs to relabel per-experiment Fi-NeMo hits with their
atlas-wide MotifCompendium cluster identity.

Reads experiment IDs from configs/experiment_config.yaml and submits one
sbatch job per (experiment, head) pair via link_hits_to_compendium.py.

Jobs are skipped if hits_linked.tsv already exists or if neither
hits_filtered.tsv nor hits_unique.tsv exists yet (run
call_hits_bpnet.py/hitcall/launch.py, and optionally
report_bpnet.py/hitcall/launch_post_hoc_pipeline.py, first). This step does
not use a GPU, so it runs as its own cheap CPU-only launcher.

Jobs are submitted with --requeue, matching launch_post_hoc_pipeline.py's
reasoning: the default --partition includes `owners`, which is preemptible
(`normal`/`akundaje`/`gpu` are not), and without --requeue a preempted job
just dies with no automatic resubmission. A requeued job reruns
link_hits_to_compendium.py from scratch, which is safe -- it deterministically
overwrites its own hits_linked.tsv from the same inputs every time.

Usage:
    python src/bpnet/hitcall/launch_link.py                    # submit all experiments, profile head
    python src/bpnet/hitcall/launch_link.py --dry-run           # print sbatch scripts without submitting
    python src/bpnet/hitcall/launch_link.py --head profile --head count
    python src/bpnet/hitcall/launch_link.py --min-reads 20000000
    python src/bpnet/hitcall/launch_link.py --min-trim-len 6  # match hitcall/launch.py's floor
    python src/bpnet/hitcall/launch_link.py --min-trim-len 6 --head profile --head count \
        --compendium-dir motifcompendium/encode_v30_procap --out-name hits_linked_encode_v30.tsv
"""

import argparse
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import yaml

import compressed_io
from call_hits_bpnet import resolve_experiment_paths

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "experiment_config.yaml"
N_READS_PATH = REPO_ROOT / "configs" / "n_reads.txt"
LINK_SCRIPT = REPO_ROOT / "src" / "bpnet" / "hitcall" / "link_hits_to_compendium.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print sbatch scripts without submitting",
    )
    parser.add_argument(
        "--head",
        type=str,
        action="append",
        choices=["profile", "count"],
        default=None,
        metavar="HEAD",
        help="attribution/motif head(s) to link; repeatable (default: profile)",
    )
    # SLURM resource flags
    parser.add_argument("--partition", type=str, default="normal,akundaje,owners")
    parser.add_argument("--cpus-per-task", type=int, default=1)
    parser.add_argument("--mem", type=str, default="16G")
    parser.add_argument("--time", type=str, default="30:00")
    parser.add_argument(
        "--min-reads",
        type=int,
        default=0,
        help="skip experiments with fewer total reads than this (default: 0, disabled)",
    )
    parser.add_argument(
        "--compendium-dir",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "override the compendium directory, forwarded to "
            "link_hits_to_compendium.py (default: motifcompendium/bpnet/). "
            "Use to point at a force-merged compendium."
        ),
    )
    parser.add_argument(
        "--link-args",
        type=str,
        default="",
        help="extra arguments forwarded to link_hits_to_compendium.py",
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
            "output filename, forwarded to link_hits_to_compendium.py and used "
            "for the already-linked skip check (default: hits_linked.tsv)"
        ),
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="must match call_hits_bpnet.py's --output-tag, if any",
    )
    parser.add_argument(
        "-e",
        "--experiment",
        type=str,
        action="append",
        default=None,
        metavar="ID",
        help="only these experiment(s); repeatable (default: every experiment in the config)",
    )
    args = parser.parse_args()

    heads = args.head if args.head is not None else ["profile"]

    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    experiments = list(config["experiments"].keys())
    if args.experiment:
        unknown = sorted(set(args.experiment) - set(experiments))
        if unknown:
            sys.exit(f"Error: not in config: {', '.join(unknown)}")
        experiments = [e for e in experiments if e in args.experiment]

    read_counts_df = pd.read_csv(
        N_READS_PATH, sep="\t", usecols=["experiment", "total_reads"]
    )
    read_counts = dict(zip(read_counts_df["experiment"], read_counts_df["total_reads"]))

    log_dir = REPO_ROOT / "logs" / "bpnet_hitcall_link"
    log_dir.mkdir(parents=True, exist_ok=True)

    submitted = 0
    skipped_done = 0
    skipped_missing = 0
    skipped_reads = 0
    for exp_id in experiments:
        n_reads = read_counts.get(exp_id, 0)
        if n_reads < args.min_reads:
            skipped_reads += 1
            continue

        for head in heads:
            _, hits_dir, _, suffix = resolve_experiment_paths(
                exp_id, head, args.min_trim_len, output_tag=args.output_tag
            )

            hits_filtered = hits_dir / "hits_filtered.tsv"
            hits_unique = hits_dir / "hits_unique.tsv"
            if not compressed_io.exists(hits_filtered) and not compressed_io.exists(hits_unique):
                skipped_missing += 1
                continue

            hits_linked = hits_dir / args.out_name
            if compressed_io.exists(hits_linked):
                skipped_done += 1
                continue

            out_stem = Path(args.out_name).name.split(".")[0]
            out_suffix = "" if out_stem == "hits_linked" else f"_{out_stem}"
            job_name = f"bpnet_hitcall_link_{exp_id}_{head}{suffix}{out_suffix}".replace("/", "_")
            link_cmd = (
                f"uv run --project {REPO_ROOT} --extra sherlock --frozen python {LINK_SCRIPT} "
                f"-e {exp_id} --head {head} -v"
            )
            if args.min_trim_len is not None:
                link_cmd += f" --min-trim-len {args.min_trim_len}"
            if args.compendium_dir is not None:
                link_cmd += f" --compendium-dir {Path(args.compendium_dir).resolve()}"
            if args.out_name != "hits_linked.tsv":
                link_cmd += f" --out-name {args.out_name}"
            if args.output_tag:
                link_cmd += f" --output-tag {args.output_tag}"
            link_cmd += f" {args.link_args}"

            sbatch_script = textwrap.dedent(f"""\
                #!/bin/bash -l
                #SBATCH --job-name={job_name}
                #SBATCH --ntasks=1
                #SBATCH --ntasks-per-node=1
                #SBATCH --nodes=1
                #SBATCH --cpus-per-task={args.cpus_per_task}
                #SBATCH --mem={args.mem}
                #SBATCH --partition={args.partition}
                #SBATCH --time={args.time}
                #SBATCH --output={log_dir}/{job_name}.out
                #SBATCH --error={log_dir}/{job_name}.err
                #SBATCH -C NO_GPU
                #SBATCH --requeue

                ml biology
                ml htslib

                mamba activate "${{PROCAP_ATLAS_ENV:-procap-atlas}}"
                {link_cmd}
            """)

            if args.dry_run:
                print(f"--- {job_name} ---")
                print(sbatch_script)
                submitted += 1
                continue

            result = subprocess.run(
                ["sbatch"], input=sbatch_script, capture_output=True, text=True
            )
            if result.returncode == 0:
                print(f"{job_name}: {result.stdout.strip()}")
                submitted += 1
            else:
                print(
                    f"ERROR submitting {job_name}: {result.stderr.strip()}",
                    file=sys.stderr,
                )

    action = "Would submit" if args.dry_run else "Submitted"
    total = len(experiments) * len(heads)
    print(
        f"\n{action} {submitted} jobs, skipped {skipped_reads} experiments "
        f"with <{args.min_reads:,} reads, skipped {skipped_missing} missing "
        f"hits_filtered.tsv/hits_unique.tsv, skipped {skipped_done} already "
        f"linked ({total} total)"
    )


if __name__ == "__main__":
    main()
