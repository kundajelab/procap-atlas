#!/bin/bash -l
#SBATCH --job-name=cleanup_hitcalls
#SBATCH --partition=akundaje,normal
#SBATCH --array=0-15
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --output=/oak/stanford/groups/akundaje/ayhe/procap-atlas/logs/cleanup_hitcalls/%A_%a.out
#SBATCH --error=/oak/stanford/groups/akundaje/ayhe/procap-atlas/logs/cleanup_hitcalls/%A_%a.err
# cleanup_hitcalls.py categories 1, 2 and 4 over hitcalls/bpnet in 16 shards:
# delete hits.tsv, bgzip hits.bed, gzip hits_unique.tsv, and archive every
# report/ and comparison/ into verified .tar.gz. Category 3 (abandoned trim
# dirs) is left out on purpose. Not on owners: a preempted shard could leave a
# report half-removed, which the rerun then refuses (entry count mismatch).
# Submit from the repo root (logs/cleanup_hitcalls must exist):
#   mkdir -p logs/cleanup_hitcalls && sbatch src/bpnet/hitcall/cleanup_hitcalls.sbatch
set -euo pipefail
export PYTHONUNBUFFERED=1
source ~/bs.sh
mamba activate "${PROCAP_ATLAS_ENV:-procap-atlas}"   # bgzip (htslib) comes from here
cd /oak/stanford/groups/akundaje/ayhe/procap-atlas
uv run --extra sherlock --frozen python src/bpnet/hitcall/cleanup_hitcalls.py \
    --execute --archive-reports --shard "${SLURM_ARRAY_TASK_ID}/16"
