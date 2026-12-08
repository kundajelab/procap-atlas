#!/bin/bash
#SBATCH --job-name=fig1e_figS2
#SBATCH --partition=akundaje,owners
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=logs/fig1e_figS2_%j.out
# Submit from the repo root in a shell that ran: source ~/bs.sh; mamba activate procap-atlas
set -euo pipefail
cd /oak/stanford/groups/akundaje/ayhe/procap-atlas
nvidia-smi -L
RUN="uv run --extra sherlock --extra hf --frozen python notebooks/run_dual_locus_figure.py"
OUT=figures/preprint_v2/fig1e_figS2

$RUN all --seqlets \
  --exp-a ENCSR342WAR --exp-b ENCSR083AMN \
  --region chr2:181680497-181680896 --reverse-complement \
  --motifs configs/figure1e_motifs.tsv \
  --tss 181680517:-:NEUROD1 \
  --track-value-clip 200 --n-folds 7 \
  --out $OUT --name fig1e_neurod1

$RUN all --seqlets \
  --exp-a ENCSR618ZHM --exp-b ENCSR676YGJ \
  --region chr2:97869480-97869650 \
  --motifs configs/figureS2_motifs.tsv \
  --tss 97869536:+ --tss 97869620:+ \
  --track-value-clip 200 --n-folds 7 \
  --out $OUT --name figS2_tmem131
