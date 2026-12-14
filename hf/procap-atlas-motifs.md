---
license: mit
tags:
- genomics
- transcriptomics
- pro-cap
- grch38
- hg38
- transcription-start-sites
- tss
- transcription
- initiation
- promoter
- enhancer
- encode
- motifs
- tfmodisco
- tf-modisco
- motif-discovery
- cwm
- contribution-weight-matrix
- motifcompendium
---

# PRO-cap Atlas Motifs

This dataset contains the motif results for BPNet models trained on the ENCODE PRO-cap atlas (GRCh38/hg38):

- per-experiment TF-MoDISco results (`.h5` files and HTML report archives) for 224 experiments;
- the atlas-wide motif compendium: the PRO-cap subset of the ENCODE MotifCompendium v30, which collapses per-experiment motifs into shared clusters across biosamples (219 experiments);
- motif instances (hits) called with Fi-NeMo for both heads of the same 219 experiments, labelled with compendium clusters.

This repository is intended to be used together with:

- BPNet models: https://huggingface.co/adamyhe/procap-atlas-bpnet
- Track assets (signal, peaks, contribution scores): https://huggingface.co/datasets/adamyhe/procap-atlas-tracks
- Atlas metadata: https://huggingface.co/datasets/adamyhe/procap-atlas-metadata
- Code repository: https://github.com/kundajelab/procap-atlas

## Dataset Details

- **Curated by:** Adam Y. He, Claire Tian, Chang M. Yun, Anshul Kundaje
- **Source project:** ENCODE PRO-cap atlas
- **Assay:** PRO-cap
- **Organism:** Homo sapiens
- **Genome assembly:** GRCh38/hg38
- **Number of experiments:** 224
- **Number of biosamples:** 126
- **Attribution heads:** profile, count
- **License:** MIT
- **Dataset repo:** https://huggingface.co/datasets/adamyhe/procap-atlas-motifs
- **Code repository:** https://github.com/kundajelab/procap-atlas

## Uses

### Direct Use

Use this dataset to:

- explore motifs discovered by TF-MoDISco from BPNet attribution scores across ENCODE PRO-cap experiments
- load per-experiment contribution weight matrices (CWMs) and seqlet counts from `.modisco.h5` files
- browse per-experiment HTML motif reports (`.modisco.tar` archives)
- access the atlas-wide motif compendium: clusters with average CWMs, cluster metadata, family labels, the names used in the manuscript, and logos
- match per-experiment motifs to shared atlas-wide cluster identities via pattern-to-cluster mappings
- load genome-wide motif instances for each experiment, with cluster labels and, for core promoter elements, confidence tiers

### Out-of-Scope Use

This dataset does not contain trained model checkpoints, raw sequencing data, or processed signal tracks. Models are hosted in [`adamyhe/procap-atlas-bpnet`](https://huggingface.co/adamyhe/procap-atlas-bpnet), and track assets are hosted in [`adamyhe/procap-atlas-tracks`](https://huggingface.co/datasets/adamyhe/procap-atlas-tracks). CWMs are attribution-derived motif representations, not position frequency matrices (PFMs); they reflect model-learned sequence contributions and should not be treated as binding affinity measurements. These are research artifacts and should not be used for clinical or diagnostic decision-making.

## Dataset Structure

```text
modisco/
├── {experiment}_{head}.modisco.h5         # TF-MoDISco results (CWMs, seqlets, metaclusters)
└── {experiment}_{head}.modisco.tar        # HTML motif report archive

motifcompendium/encode_v30/
├── PROVENANCE.md                              # How the compendium was built
├── motifcompendium_cluster_metadata.tsv       # One row per cluster: labels, display_name, heads, support
├── motifcompendium_cluster_averages.h5        # v30 cluster CWMs, pooled over both heads (modisco-lite h5 layout)
├── motifcompendium_cluster_averages.meme      # The same CWMs as MEME-format text (signed values)
├── motifcompendium_pattern_to_cluster.tsv     # Per-experiment, per-head motif → cluster mapping
├── motifcompendium_cluster_summary.html       # All clusters with inline logos (self-contained)
├── motifcompendium_cluster_logos.tar.gz       # fwd/ and rev/ SVG logos
└── by_head/
    └── motifcompendium_{head}_cluster_averages.{h5,meme}  # Each head's own CWM for its clusters

hits/
├── {experiment}_{head}.hits.tsv.gz        # Fi-NeMo motif instances, labelled (438 files)
├── hit_counts.tsv                         # Per experiment and head: peaks and hit counts
├── run_metadata_{head}.tar.gz             # Per run: Fi-NeMo parameters.json, motif_data.tsv, peaks_qc.tsv.gz
└── reports_{head}.tar                     # Per run: Fi-NeMo HTML report archive ({experiment}_{head}.report.tar.gz)
```

`{experiment}` is an ENCODE experiment accession (e.g., `ENCSR882DWM`). `{head}` is `profile` or `count`, corresponding to the BPNet prediction head whose DeepLIFT attributions were used for motif discovery.

### Per-Experiment MoDISco Results

Each `.modisco.h5` file contains the full TF-MoDISco output for one experiment and attribution head, including:

- Discovered motif patterns organized into positive and negative metaclusters
- Contribution weight matrices (CWMs) and hypothetical contribution scores for each pattern
- Seqlet coordinates and per-seqlet attribution snippets
- Pattern similarity and clustering metadata

The `.modisco.tar` archives contain the corresponding HTML motif reports with interactive logos, seqlet counts, and TOMTOM matches. Extract with `tar xf {experiment}_{head}.modisco.tar`.

### Atlas-Wide Motif Compendium

The compendium is the PRO-cap subset of the ENCODE MotifCompendium v30, built with [MotifCompendium](https://github.com/kundajelab/MotifCompendium) from this atlas's TF-MoDISco results for 219 experiments: the 224 minus 4 uncapped libraries and ENCSR973QQI. It has 229 clusters. v30 clusters motifs from both BPNet heads together, so each cluster has one ID and one CWM: 80 clusters contain motifs from both heads, 69 only count-head motifs and 80 only profile-head motifs. `PROVENANCE.md` describes the build.

- **`cluster_metadata.tsv`**: one row per cluster.
  - `cluster_final`, `v30_name` and `MCID`: identifiers.
  - `display_name`: the name used in the manuscript (the `jaspar_name`, or the `v30_name` for unmatched clusters, when the manuscript gives none).
  - `core_element`: TATA, TA-Inr or CA-Inr for the four core-promoter clusters whose hits are tiered.
  - `jaspar_name`, `jaspar_score` and `label_confidence`: v30's family label.
  - `heads`: the BPNet heads (`count`, `profile`) whose motifs make up the cluster.
  - `n_motifs`, `total_seqlets`, `n_experiments` and `experiments`: how the cluster is supported, over both heads; `*_count` and `*_profile` columns give the same counts per head.
  - `posneg`, `class` (TF-matched or unmatched: core promoter / repeat) and the logo paths inside `cluster_logos.tar.gz`.

  v30 labels the Initiator clusters by their closest JASPAR motif (NACC2, PRDM14, SRY). Use `display_name`, which names them as the core promoter elements they are.
- **`cluster_averages.h5`**: v30's CWMs, pooled over both heads, in the modisco-lite layout (`{pos,neg}_patterns/{cluster_final}/contrib_scores`).
- **`by_head/`**: for each head, the CWM of each cluster that has motifs from that head: the seqlet-weighted mean of those motifs, aligned to the v30 CWM (correlation ≥ 0.93 with it). Most users need only the pooled CWMs.
- **`.meme`**: the same matrices as MEME-format text. The values are signed CWM contributions, not probabilities. Use these files to load CWMs, not for MEME Suite scanning.
- **`pattern_to_cluster.tsv`**: maps each `(experiment, head, local_motif_name)` to its cluster (`compendium_motif_name`, the `{posneg}_patterns.{cluster_final}` key, and `v30_name`). It is the authoritative link between `modisco/{experiment}_{head}.modisco.h5` motifs and clusters.
- **Logos**: trimmed v30 CWMs, in forward and reverse-complement orientation. They are inlined in `cluster_summary.html` and archived as SVGs in `cluster_logos.tar.gz`.

One change from v30: an orientation-split pair, `ProCap_SPI::ATF-CREB_0` and `ProCap_SPI_0`, is merged into `ProCap_SPI_0`. This is the ETS–CRE composite CCGGAAGTGACGT, with CWM cosine 0.99 after reverse-complementing, labelled ETS:CRE.

### Motif Instances (Hits)

Fi-NeMo (commit 457a71f) was run on each experiment's profile and count DeepLIFT scores. It scanned 2,114-bp windows centred on each peak summit, used that experiment's own TF-MoDISco CWMs, and used λ = 0.7, a CWM trimming threshold of 0.3 and a 6-bp minimum motif length. The hits then went through the post-hoc pipeline described in `src/bpnet/README.md`:

- removal of dense same-motif clusters;
- a CWM-similarity QC on each motif's hits;
- a low-confidence filter;
- tiering of core-promoter hits.

Each hit was then labelled with its compendium cluster.

Each `{experiment}_{head}.hits.tsv.gz` row is one hit. The columns are:

- **Position and motif:** `chr`, `start`, `end` (trimmed motif core; `*_untrimmed` is the full CWM window), `strand`, `motif_name` (the experiment's TF-MoDISco pattern) and `peak_name`/`peak_id`.
- **Fi-NeMo scores:** `hit_coefficient`, `hit_coefficient_global`, `hit_similarity`, `hit_correlation` and `hit_importance`.
- **Compendium labels:** `compendium_motif_name` (the cluster's `v30_name`; join `cluster_metadata.tsv` on `v30_name` for `display_name`), `compendium_MCID` and `compendium_label*` (v30 labels). These are empty for patterns that are not in the compendium.
- **Core-promoter tiering (profile head only):** `core_element`, `core_score`/`core_prob` (log-odds and probability that PRO-cap initiation sits at the motif's expected position), `core_rank` (within-motif rank fraction) and `core_tier` (`high`, `mid`, `broad` or `none`).
- **`reportable`:** the hit is linked to a compendium cluster and, for a core-promoter cluster, is in the broad tier or better. Short core-promoter elements (TATA, Initiators) are called far more often than they are used, so untiered core-promoter hits outnumber everything else. Filter on `reportable` before counting hits. Count-head core-promoter hits are untiered and never reportable.
- **`positive_pattern`:** the hit comes from a positive-contribution TF-MoDISco pattern.

How the core-promoter tiers are defined (`configs/core_promoter_tiers.json`, fitted on 11 experiments):

| element | high | mid | broad |
|---|---|---|---|
| TATA | probability ≥ 0.5 | | probability ≥ 0.3 |
| TA-Inr | top 2% of the motif's hits | | top 5% |
| CA-Inr | top 2% | top 5% | top 30% |

How they performed on the 208 experiments not used for fitting. Precision is the chance-corrected share of hits whose local PRO-cap reads peak at the expected position; values are medians over motifs × experiments, with 10th–90th percentiles in brackets:

| element | high | mid | broad | TF-MoDISco seqlets |
|---|---|---|---|---|
| TATA | 66% (51–80) | | 53% (38–65) | 58% |
| CA-Inr | 86% (68–92) | 73% (54–81) | 34% (20–42) | 83% |
| TA-Inr | 39% (12–59) | | 25% | 79% |

`hit_counts.tsv` gives, per experiment and head:
- the number of peaks;
- filtered, linked and reportable hits;
- reportable hits from positive patterns;
- `reportable_positive_loci`: those hits with overlapping calls merged, comparable to ProCapNet's motif instances per peak.

Across the 219 experiments, the median number of reportable positive loci per peak is 9.0 in the profile head (10th–90th percentile 7.1–10.6) and 13.8 in the count head (11.8–15.8). For comparison, ProCapNet reported about six predictive motif instances per peak with its profile task, using manual thresholds rather than Fi-NeMo.

## Dataset Creation

### Source Data

MoDISco results are generated from DeepLIFT attribution scores computed on trained BPNet models from the companion model repository. Each experiment's attribution scores are computed over its processed peak regions and GC-matched negative regions across all seven chromosome folds. The models are trained on ENCODE PRO-cap experiments generated and released by ENCODE consortium laboratories; the majority of these datasets are described in the preprint: [Shah et al., 2025](https://www.biorxiv.org/content/10.1101/2025.09.24.676871).

### Processing

1. **Attributions**: BPNet DeepLIFT attributions are computed per experiment and prediction head using `src/bpnet/attribute/attribute_bpnet.py`.
2. **MoDISco**: `tfmodisco-lite` discovers motifs from attribution scores using `src/bpnet/modisco/launch.py`. HTML reports are generated with `src/bpnet/modisco/launch_report.py` and tarred for upload.
3. **MotifCompendium**: the ENCODE MotifCompendium v30 pipeline clustered the TF-MoDISco motifs (Leiden within cell type at similarity 0.88, forced merging at 0.92, heads combined). It then applied sequence-quality filters: a flagged motif is kept only if its best single-motif cosine match to the ENCODE 2026 HUMAN-QC reference exceeds 0.8. The pipeline also labelled clusters. `src/bpnet/motifcompendium/` maps the v30 output back to this atlas's motifs, merges the ETS:CRE pair and exports this folder (`export_v30_hf_bundle.py`).
4. **Hits**: `src/bpnet/hitcall/call_hits_bpnet.py` (Fi-NeMo), then `launch_post_hoc_pipeline.py` (filters and core-promoter tiers), then `link_hits_to_compendium.py`. `export_hf_hits.py` adds the `reportable`/`positive_pattern` flags and packs this folder.

## Bias, Risks, and Limitations

- CWMs are model-derived attribution summaries, not direct measurements of TF binding affinity. They reflect what the model learned and are subject to model limitations and training data biases.
- ENCODE biosample coverage is uneven across cell types, tissues, and conditions. Motif recovery depends on sequencing depth, peak set size, and negative training set composition (see Supplementary Note 1 in the [companion paper](https://www.biorxiv.org/content/10.64898/2026.10.29.762743v2) for an example with GATA motifs).
- Compendium cluster identities (`cluster_final`, `v30_name`) are specific to ENCODE MotifCompendium v30. Later versions (v32 and on) rename or change about a third of the clusters. `pattern_to_cluster.tsv` is the authoritative link between per-experiment motifs and clusters.
- Hit calls are model- and threshold-dependent. Raw counts of short core-promoter elements are dominated by mispositioned calls; use `reportable`. TA-Inr hits are the least reliable: precision falls in experiments with more TA-Inr calls (Spearman ρ ≈ −0.46).
- The 5 experiments without compendium labels (4 uncapped libraries and ENCSR973QQI) have TF-MoDISco results in `modisco/` but no compendium mapping or hits here.
- The `.modisco.tar` report archives can be large. Extract individual archives as needed rather than unpacking all at once.

## How to Use

### Load a MoDISco h5 file

```python
import h5py

with h5py.File("modisco/ENCSR882DWM_count.modisco.h5", "r") as f:
    # List discovered patterns
    for metacluster in f["pos_patterns"]:
        pattern = f["pos_patterns"][metacluster]
        cwm = pattern["contrib_scores"][:]
        n_seqlets = pattern["seqlets"]["n_seqlets"][()]
        print(f"{metacluster}: {n_seqlets} seqlets, shape {cwm.shape}")
```

### Load the atlas-wide compendium

```python
import h5py
import pandas as pd

d = "motifcompendium/encode_v30"
metadata = pd.read_csv(f"{d}/motifcompendium_cluster_metadata.tsv", sep="\t")
mapping = pd.read_csv(f"{d}/motifcompendium_pattern_to_cluster.tsv", sep="\t")
print(metadata[["cluster_final", "display_name", "v30_name", "heads", "n_experiments"]].head(10))

with h5py.File(f"{d}/motifcompendium_cluster_averages.h5", "r") as f:
    r = metadata.iloc[0]
    cwm = f[f"{r.posneg}_patterns"][str(r.cluster_final)]["contrib_scores"][:]  # (length, 4), ACGT
```

### Load motif instances

```python
import pandas as pd

hits = pd.read_csv("hits/ENCSR008TSD_profile.hits.tsv.gz", sep="\t")
hits = hits[hits.reportable]
names = metadata.set_index("v30_name").display_name
hits["display_name"] = hits.compendium_motif_name.map(names)
print(hits.display_name.value_counts().head(10))
```

See `src/bpnet/README.md` in the companion repository for full hit calling, compendium relabeling, and motif analysis workflows.

## Citation

If you use these motif results, please cite the PRO-cap atlas preprint:

> He, A. Y., Tian, C., Yun, C. M. & Kundaje, A. A comprehensive map of the sequence basis of transcription initiation in humans. *bioRxiv* (2026). [doi:10.64898/2026.10.29.762743](https://www.biorxiv.org/content/10.64898/2026.10.29.762743v2)

```bibtex
@article{he2026procapatlas,
  title   = {A comprehensive map of the sequence basis of transcription initiation in humans},
  author  = {He, Adam Y. and Tian, Claire and Yun, Chang M. and Kundaje, Anshul},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.10.29.762743},
  url     = {https://www.biorxiv.org/content/10.64898/2026.10.29.762743v2}
}
```

Please also reference this Hugging Face repository by URL: <https://huggingface.co/datasets/adamyhe/procap-atlas-motifs>.

## Contact

For questions, bug reports, or reuse notes, please use the GitHub repository issues: https://github.com/kundajelab/procap-atlas/issues
