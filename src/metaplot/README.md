# TSS Metaplots

TSS-centered PRO-cap metaplots and heatmaps from processed signal BigWigs and
GENCODE annotations.

## Status

This is an active analysis utility for visualizing sense and antisense signal
around gene or transcript TSSs.

## Prerequisites

- `configs/experiment_config.yaml`
- `configs/n_reads.txt`
- Processed strand BigWigs from preprocessing
- `data/gencode.v49.annotation.gff3.gz` from `src/download/download_annotations.sh`

## Commands

```bash
python src/metaplot/metaplot_tss.py
python src/metaplot/metaplot_tss.py --window 1000 --bin-size 5
python src/metaplot/metaplot_tss.py --experiment ENCSR882DWM
python src/metaplot/metaplot_tss.py --feature transcript
python src/metaplot/metaplot_tss.py --plot-type heatmap --max-tss 5000
python src/metaplot/metaplot_tss.py --plot-type both --min-reads 10000000
```

## Outputs

```text
figures/metaplots/
```

The script saves butterfly metaplots and/or per-TSS heatmaps depending on
`--plot-type`.

## Supplementary Figure S1 (TSS QC exemplars)

```bash
python src/metaplot/metaplot_tss.py \
  --experiment ENCSR220XSM ENCSR261KBX ENCSR114HGS ENCSR882DWM ENCSR282IJP ENCSR973QQI \
  --plot-type none --save-profile data/metaplot_profiles      # Slurm job: ~7 min, 2 GB
python src/metaplot/plot_tss_qc_figure.py                     # quick plot
```

- `--save-profile DIR` writes each experiment's mean sense/antisense RPM
  profile to `DIR/{exp}_tss_profile.{npz,tsv}`. `--experiment` takes several
  IDs, and `--plot-type none` skips the per-experiment plot.
- `plot_tss_qc_figure.py` reads those profiles and read depths from
  `configs/n_reads.txt`. It writes two versions to `figures/preprint_v2/figS1/`:
  - `figS1_tss_qc_panels.{pdf,png}`: panels a-d on one shared RPM y-range, so
    TSS enrichment is comparable across libraries. It is one row of six axes
    (a-d) on a 183 mm page. Type sizes (`TICK_PT`, `ANN_PT`, `LETTER_PT`) are
    set so the printed sizes match the preprint S1 at 6.5 in. Experiments in
    `INSET_SUMMIT` (ENCSR973QQI) get an axes `INSET_WIDTH` (1.6x) wide with a
    zoom inset on `INSET_XLIM` (-12 to +14 bp). The inset shows their sense
    profile over the ENCSR220XSM reference outline, with a bracket from the
    reference summit to theirs ("+6 bp"). That off-TSS summit is the reason for
    exclusion, and it is too small to see on a +/-200 bp axis.
    Sense/antisense are labelled in panel a.
  - `figS1_tss_qc_overlay.{pdf,png}`: all six profiles on one axes, with
    ENCSR220XSM as the black reference and the others coloured by QC category
    (`figure_style.COLORS["qc_*"]`).
- Needs `data/gencode.v49.annotation.gff3.gz` (`src/download/download_annotations.sh`).

## Notes

- Signal is normalized to RPM with `configs/n_reads.txt`.
- Windows are oriented by gene or transcript strand so downstream points to the
  right.
- Sense signal is shown above the axis and antisense signal below the axis in
  the butterfly plots.
- Only canonical chromosomes `chr1` through `chr22`, `chrX`, and `chrY` are
  included.
