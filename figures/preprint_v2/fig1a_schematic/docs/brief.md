# Brief — Fig. 1a (PRO-cap model atlas workflow)

- **Mode:** replicate. Reference: panel a of the v2 Overleaf artboard
  `procap-atlas-paper/fig/procap-atlas-01.pdf` (x 0–265 pt, y 0–305 pt). Same content,
  layout and text, restyled to `src/analysis/figure_style.py`.
- **Format:** journal (Nature). Slot 94 × 105.8 mm (266.5 × 300 pt) at the artboard's
  top-left; panels b–d start at x ≈ 268 pt, panel e at y ≈ 303 pt.
- **Reader:** genomics / ML readers of a Brief Communication.
- **Takeaway:** one BPNet model per PRO-cap experiment (224) is trained on sequence,
  interpreted with DeepLIFT, and its contribution scores are turned into motifs
  (TF-MoDISco + MotifCompendium) and motif instances (Fi-NeMo).
- **Key ideas** (from the reference, in order):
  1. Training: 2114 bp one-hot DNA → BPNet → predicted profile (1000 bp) and counts.
  2. Interpretation: DeepLIFT on both heads → base-level contribution scores.
  3. Repeated for every biosample (N = 224).
  4. Motif discovery + clustering: seqlets → CWMs → profile/counts motif databases.
  5. Motif instance calling (Fi-NeMo) annotates instances per head, per experiment (224×).
- **Must not imply:** that the CWMs shown are the compendium's cluster averages (they
  are the locus's own attributions, illustrative); that panel-a instance calls are
  Fi-NeMo output (display rule, see facts); any colour meaning beyond figure_style roles
  (red/blue only for PRO-cap strands).
- **Scope:** overview only; performance (b–d) and the locus (e) carry the evidence.
- **Style:** the reference's layout, figure_style type (Helvetica 7/6 pt, 0.5 pt rules),
  tangermeme ACGT colours, viridis for contribution heatmaps (as the 1b hexbin).
