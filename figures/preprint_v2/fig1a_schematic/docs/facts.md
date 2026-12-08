# Facts — every on-screen string and data element, with its source

Reference = panel a of `procap-atlas-paper/fig/procap-atlas-01.pdf` (v2 Overleaf artboard).
Data = `figures/preprint_v2/fig1e_figS2/cache/ENCSR342WAR_chr2_181680497-181680896.npz`
(neuron, 7-fold ensemble), via `figure/data/make_data.py`.

## Strings (all from the reference unless noted)
- "OUT:", "predicted profile", "predicted counts", "1000 bp" — reference; the cached
  prediction is 1000 bp wide.
- "DeepLIFT", "profile and counts" — reference.
- "BPNet", "convolutional neural", "network" — reference.
- "IN:", "DNA sequence (2114 bp)" — reference; cache `X` is (1, 4, 2114).
- "OUT:", "Base-level contribution scores" — reference.
- "Training", "Interpretation", "1", "2", "3", "4" — reference.
- "1", "2", "…", "N=224", "Biosample" — reference; 224 ENCODE PRO-cap experiments
  (src/analysis/README.md, "Experiment universe").
- "IN:", "Profile and counts contribution scores" — reference.
- "TF-MoDISco +", "MotifCompendium", "CWMs" — reference (line-broken so it fits).
- "Motif discovery", "+ clustering" — reference.
- "OUT:", "profile/counts motif databases" — reference.
- "Fi-NeMo" — reference; main.tex methods.
- "OUT:", "annotated motif instances", "profile", "counts", "224×" — reference.
- "Motif", "instance", "calling" — reference.
- "SP/KLF", "ZBTB14", "TATA", "Inr" — `configs/figure1e_motifs.tsv` (panel e's names;
  the reference wrote "SP").
- "A", "C", "G", "T" — one-hot row labels (reference).
- "CTGGGCTATATAACCTGAGC" — cache `X`, chr2:181680535-181680554, reverse complement
  (contains the TATA box, 181680540-549).

## Data elements
- Predicted profile: cache `prediction` (2, 1000); row 1 (sum 2442) is the minus strand =
  NEUROD1 sense, row 0 (841) antisense; reverse-complemented, max-pooled to 250 points,
  both strands on the sense max, **clipped at 12 % of the TSS spike** (display choice).
- Predicted counts bar: illustrative (no axis values).
- One-hot grid and contribution heatmap/logo: cache `X` and profile DeepLIFT over the 20-mer;
  heatmap = |score| of the observed base, viridis, other cells 0.
- Step-3 track and step-4 rows: profile / counts DeepLIFT over chr2:181680505-181680680
  (176 bp, reverse complement).
- Seqlet bars and motif positions: `configs/figure1e_motifs.tsv`.
- CWMs: **illustrative** — the locus's own profile DeepLIFT at SP/KLF (181680570-580),
  TATA (181680540-549) and Inr (181680514-520), not compendium cluster averages.
- Step-4 instance bars: **display rule, not Fi-NeMo output** — a motif is marked in a head's
  row when its positive attribution mass is ≥ 25 % of that head's strongest annotated motif.
  Counts-head TATA falls just under (0.0838 vs 0.0843) and is not marked.

## Joined forms (as the gate reads multi-line and bold-run labels; same sources as above)
"DeepLIFTprofile and counts", "BPNetconvolutional neuralnetwork", "IN: DNA sequence (2114 bp)",
"OUT: Base-level contribution scores", "IN: Profile and counts contribution scores",
"TF-MoDISco +MotifCompendium", "Motif discovery+ clustering", "OUT: profile/counts motif databases",
"OUT: annotated motif instances", "Motifinstancecalling"
