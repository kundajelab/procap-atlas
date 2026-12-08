#!/usr/bin/env python3
"""Submit SLURM jobs to call Fi-NeMo motif hits from BPNet attributions.

Reads experiment IDs from configs/experiment_config.yaml and submits one
sbatch job per (experiment, head) pair via call_hits_bpnet.py, calling hits
against that experiment's own per-experiment MoDISco motif set (matching
call_hits_bpnet.py's default). Run link_hits_to_compendium.py afterward to
relabel each experiment's hits with the atlas-wide MotifCompendium cluster
ID they belong to.

Jobs are skipped if call-hits output (hits.tsv or hits_unique.tsv, plain or
.gz -- finished directories may only keep hits_unique.tsv.gz) already exists or if the required
OHE/attribution/per-experiment MoDISco files are missing (run
attribute/launch.py and modisco/launch.py first). If --min-trim-len is set,
jobs are also skipped when the corresponding compute_trim_floor.py -e output
is missing for that experiment/head.

Usage:
    python src/bpnet/hitcall/launch.py                    # submit all experiments, profile head
    python src/bpnet/hitcall/launch.py --dry-run           # print sbatch scripts without submitting
    python src/bpnet/hitcall/launch.py --head count        # count head only
    python src/bpnet/hitcall/launch.py --head profile --head count  # both heads
    python src/bpnet/hitcall/launch.py --time 12:00:00 --mem 32G
    python src/bpnet/hitcall/launch.py --min-reads 20000000  # only well-covered experiments
    python src/bpnet/hitcall/launch.py --min-trim-len 6  # apply compute_trim_floor.py's floor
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
CALL_HITS_SCRIPT = REPO_ROOT / "src" / "bpnet" / "hitcall" / "call_hits_bpnet.py"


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
        help="attribution/motif head(s) to call hits against; repeatable (default: profile)",
    )
    # SLURM resource flags
    parser.add_argument(
        "--gpus",
        type=str,
        default="GPU_GEN:AMP|GPU_GEN:LOV|GPU_GEN:HPR",
    )
    parser.add_argument("--partition", type=str, default="akundaje,owners")
    parser.add_argument("--cpus-per-task", type=int, default=4)
    parser.add_argument("--mem", type=str, default="64G")
    parser.add_argument("--time", type=str, default="48:00:00")
    parser.add_argument(
        "--min-reads",
        type=int,
        default=0,
        help="skip experiments with fewer total reads than this (default: 0, disabled)",
    )
    parser.add_argument(
        "--call-hits-args",
        type=str,
        default="",
        help="extra arguments forwarded to call_hits_bpnet.py (e.g. '--global-lambda 0.6')",
    )
    parser.add_argument(
        "--min-trim-len",
        type=int,
        default=None,
        metavar="BP",
        help=(
            "apply compute_trim_floor.py's minimum motif-trim-length floor by "
            "passing its --cwm-trim-coords output "
            "(modisco/bpnet/{experiment}_{head}_trim_coords_min{BP}bp.tsv) to "
            "each job. Requires compute_trim_floor.py -e {experiment} --head "
            "{head} --min-len {BP} to have already been run for every "
            "experiment/head being launched; disabled by default (Fi-NeMo's "
            "plain threshold-based trimming with no floor)."
        ),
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
    parser.add_argument(
        "--bundle-heads",
        action="store_true",
        help="submit one job per experiment that calls its pending heads in turn, "
             "instead of one job per (experiment, head)",
    )
    args = parser.parse_args()

    heads = args.head if args.head is not None else ["profile"]

    # Load experiment list
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    experiments = list(config["experiments"].keys())
    if args.experiment:
        unknown = sorted(set(args.experiment) - set(experiments))
        if unknown:
            sys.exit(f"Error: not in config: {', '.join(unknown)}")
        experiments = [e for e in experiments if e in args.experiment]

    # Load read counts for filtering
    read_counts_df = pd.read_csv(
        N_READS_PATH, sep="\t", usecols=["experiment", "total_reads"]
    )
    read_counts = dict(zip(read_counts_df["experiment"], read_counts_df["total_reads"]))

    attr_dir = REPO_ROOT / "attributions" / "bpnet"
    modisco_dir = REPO_ROOT / "modisco" / "bpnet"
    log_dir = REPO_ROOT / "logs" / "bpnet_hitcall"
    log_dir.mkdir(parents=True, exist_ok=True)

    submitted = 0
    pending = []
    skipped_done = 0
    skipped_no_modisco_h5 = 0
    skipped_no_trim_floor = 0
    skipped_no_ohe = 0
    skipped_no_attr = 0
    skipped_reads = 0
    for exp_id in experiments:
        # Skip experiments with too few reads
        n_reads = read_counts.get(exp_id, 0)
        if n_reads < args.min_reads:
            skipped_reads += 1
            continue

        model_dir_name = exp_id
        ohe_path = REPO_ROOT / "attributions" / "ohe" / f"{exp_id}_ohe.npz"

        for head in heads:
            # Unlike the shared atlas-wide MotifCompendium h5 this used to
            # check once per head, the default motif source is now this
            # experiment's own per-experiment MoDISco h5, so it has to be
            # checked per (experiment, head) instead.
            modisco_h5 = modisco_dir / f"{exp_id}_{head}.modisco.h5"
            if not modisco_h5.exists():
                skipped_no_modisco_h5 += 1
                continue

            # Mirrors call_hits_bpnet.py's own path resolution so the skip
            # check looks in the same directory that job will actually
            # write to. --call-hits-args isn't a structured flag, so a
            # --cwm-trim-threshold/--cwm-trim-thresholds override passed
            # through it won't be reflected here -- only --min-trim-len is.
            _, call_hits_dir, trim_coords, suffix = resolve_experiment_paths(
                exp_id, head, args.min_trim_len
            )
            if trim_coords is not None and not compressed_io.exists(trim_coords):
                skipped_no_trim_floor += 1
                continue

            if not ohe_path.exists():
                skipped_no_ohe += 1
                continue

            attr_path = attr_dir / f"{model_dir_name}_{head}.npz"
            if not attr_path.exists():
                skipped_no_attr += 1
                continue

            if any(
                compressed_io.exists(call_hits_dir / name)
                for name in ("hits.tsv", "hits_unique.tsv")
            ):
                skipped_done += 1
                continue

            job_name = f"bpnet_hitcall_{exp_id}_{head}{suffix}"
            call_hits_cmd = (
                f"uv run --project {REPO_ROOT} --extra sherlock --frozen python {CALL_HITS_SCRIPT} "
                f"-e {exp_id} --head {head} -v"
            )
            if trim_coords is not None:
                call_hits_cmd += f" --cwm-trim-coords {trim_coords}"
            call_hits_cmd += f" {args.call_hits_args}"
            pending.append((exp_id, head, job_name, call_hits_cmd))

    # One job per (experiment, head), or with --bundle-heads one per experiment
    # running its pending heads in turn (single heads can take only 5-10 min)
    groups = {}
    for exp_id, head, job_name, cmd in pending:
        key = exp_id if args.bundle_heads else (exp_id, head)
        groups.setdefault(key, []).append((head, job_name, cmd))
    for key, items in groups.items():
        if len(items) == 1:
            job_name = items[0][1]
        else:
            job_name = f"bpnet_hitcall_{key}_{'+'.join(h for h, _, _ in items)}_bundle"
        body = "\n".join(
            f'echo "=== {h} $(date)"; {cmd} || status=1' for h, _, cmd in items
        )
        sbatch_script = textwrap.dedent(f"""\
            #!/bin/bash -l
            #SBATCH --job-name={job_name}
            #SBATCH --ntasks=1
            #SBATCH --ntasks-per-node=1
            #SBATCH --nodes=1
            #SBATCH --gpus=1
            #SBATCH -C {args.gpus}
            #SBATCH --cpus-per-task={args.cpus_per_task}
            #SBATCH --mem={args.mem}
            #SBATCH --partition={args.partition}
            #SBATCH --time={args.time}
            #SBATCH --output={log_dir}/{job_name}.out
            #SBATCH --error={log_dir}/{job_name}.err

            ml biology
            ml htslib

            mamba activate "${{PROCAP_ATLAS_ENV:-procap-atlas}}"
            # Unbuffered, so a stall shows up as a log that stops advancing
            export PYTHONUNBUFFERED=1
            echo "=== $SLURM_JOB_ID on $(hostname) $(date)"
            nvidia-smi -L
            status=0
            {{body}}
            exit $status
        """).replace("{body}", body)

        if args.dry_run:
            print(f"--- {job_name} ---")
            print(sbatch_script)
            submitted += len(items)
            continue

        result = subprocess.run(
            ["sbatch"], input=sbatch_script, capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"{job_name}: {result.stdout.strip()}")
            submitted += len(items)
        else:
            print(
                f"ERROR submitting {job_name}: {result.stderr.strip()}",
                file=sys.stderr,
            )

    action = "Would submit" if args.dry_run else "Submitted"
    total = len(experiments) * len(heads)
    print(
        f"\n{action} {submitted} jobs, skipped {skipped_reads} experiments "
        f"with <{args.min_reads:,} reads, skipped {skipped_no_modisco_h5} missing "
        f"the per-experiment MoDISco h5, skipped {skipped_no_trim_floor} "
        f"missing the trim-coords floor file, skipped {skipped_no_ohe} "
        f"missing OHE sequences, skipped {skipped_no_attr} missing "
        f"attributions, skipped {skipped_done} already called ({total} total)"
    )


if __name__ == "__main__":
    main()
