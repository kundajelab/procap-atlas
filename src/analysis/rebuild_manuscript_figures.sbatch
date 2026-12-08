#!/bin/bash -l
#SBATCH --job-name=fig_rebuild
#SBATCH --partition=akundaje,owners
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH -C NO_GPU
#SBATCH --output=/oak/stanford/groups/akundaje/ayhe/procap-atlas/logs/figures/rebuild_manuscript_figures.%j.out
#SBATCH --error=/oak/stanford/groups/akundaje/ayhe/procap-atlas/logs/figures/rebuild_manuscript_figures.%j.err
# Merge the orientation-split ETS:CRE pair (ProCap_SPI_0 + ProCap_SPI::ATF-CREB_0)
# in the v30 figure-format export, rebuild the Figure 2 / S3 tables from it,
# then regenerate Figure 2 (both variants), S3 and supplementary notes Fig 1.
# Submit from the repo root: sbatch src/analysis/rebuild_manuscript_figures.sbatch
set -e
mkdir -p logs/figures
export PYTHONUNBUFFERED=1
source ~/bs.sh
mamba activate "${PROCAP_ATLAS_ENV:-procap-atlas}"
cd /oak/stanford/groups/akundaje/ayhe/procap-atlas
RUN="uv run --extra sherlock --frozen python"
MC=motifcompendium/encode_v30_procap/figure_format
FIG=figures/motif_atlas/encode_v30

echo "== merge"; $RUN src/bpnet/motifcompendium/merge_figure_format_clusters.py
rm -f $FIG/metaplot_cache/*_pos_patterns.16_*.npz $FIG/metaplot_cache/*_pos_patterns.29_*.npz

echo "== rarefaction"
$RUN src/analysis/plot_motif_rarefaction.py --head count --compendium-dir $MC --min-cluster-experiments 2 \
  --sweep --annotation-tsv $MC/motifcompendium_count_motif_class.tsv --out-dir $FIG
for lvl in tissue biosample; do
  echo "== concentration $lvl"
  $RUN src/analysis/motif_group_concentration.py --head count --compendium-dir $MC --group-level $lvl \
    --save-null-draws --annotation-tsv $MC/motifcompendium_count_motif_class.tsv --out-dir $FIG
done

echo "== Figure 2"
$RUN src/analysis/build_figure2_v30_exemplars.py --fig-dir $FIG
for variant in headspecific mixed; do
  suffix=""; plain=""; [ $variant = mixed ] && suffix="_mixed" && plain="--preprint-plain-headers"
  $RUN src/analysis/plot_figure2.py --head count --in-dir $FIG --compendium-dir $MC     --modisco-h5 $MC/motifcompendium_count_cluster_averages${suffix}.h5     --profile-h5 $MC/motifcompendium_profile_cluster_averages${suffix}.h5     --profile-exemplars $FIG/motif_exemplars_profile_core.tsv --profile-names $FIG/profile_names.tsv --n-profile 3     --n-restricted 14 --with-metaplots --metaplot-min-trim-len 6     --metaplot-mapping-tsv "$MC/motifcompendium_{head}_pattern_to_cluster.tsv"     --metaplot-cache-dir $FIG/metaplot_cache     --preprint-layout configs/figure2_preprint_layout.tsv $plain     --out-stem $FIG/figure2_count_${variant}
done
echo "== S3"; $RUN src/analysis/plot_cross_celltype_figure.py --layout s3
echo "== Notes Fig 1"
R=$SCRATCH/suppnotes/modisco_reports
$RUN src/analysis/plot_gata_investigation.py \
  --modisco-dirs $R/{ENCSR220XSM,ENCSR261KBXtracks_ENCSR220XSMpeaks,ENCSR220XSMtracks_ENCSR261KBXpeaks,ENCSR261KBX,ENCSR261KBX_dnase}_count.modisco \
  --peak-class-csv figures/gata_investigation/peak_class_breakdown.csv \
  -o figures/preprint_v2/supp_notes/notes_fig1_gata_investigation.pdf
echo all done
