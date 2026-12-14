#!/bin/bash
# Stage the procap-atlas-motifs HF upload under hf_staging/procap-atlas-motifs/ (uploads nothing):
#   1. motifcompendium/encode_v30  (export_v30_hf_bundle.py)
#   2. hits/                       (export_hf_hits.py, 8 shards, then --pack)
#   3. validate_hf_staging.py      (after 1 and 2)
# Run from the repo root in a shell with ~/bs.sh sourced and procap-atlas active.
set -euo pipefail
cd /oak/stanford/groups/akundaje/ayhe/procap-atlas
L=logs/hf_staging; mkdir -p "$L"
PRE='source ~/bs.sh; mamba activate "${PROCAP_ATLAS_ENV:-procap-atlas}"; cd /oak/stanford/groups/akundaje/ayhe/procap-atlas; export PYTHONUNBUFFERED=1'
RUN="uv run --extra sherlock --frozen python"
S="sbatch --parsable --partition=akundaje,normal"
c=$($S -J hf_compendium -t 1:00:00 -c 2 --mem 16G -o $L/compendium_%j.out \
      --wrap "bash -lc '$PRE; $RUN src/bpnet/motifcompendium/export_v30_hf_bundle.py'")
h=$($S -J hf_hits -t 4:00:00 -c 2 --mem 16G --array=0-7 -o $L/hits_%A_%a.out \
      --wrap "bash -lc '$PRE; $RUN src/bpnet/hitcall/export_hf_hits.py --shard \$SLURM_ARRAY_TASK_ID/8'")
p=$($S -J hf_pack -t 2:00:00 -c 2 --mem 32G -d afterok:$c:$h -o $L/pack_validate_%j.out \
      --wrap "bash -lc '$PRE; $RUN src/bpnet/hitcall/export_hf_hits.py --pack && $RUN src/bpnet/motifcompendium/validate_hf_staging.py'")
echo "compendium=$c hits=$h pack+validate=$p (logs in $L/)"
