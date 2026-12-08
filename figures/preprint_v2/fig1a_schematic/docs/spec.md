# Spec card — Fig. 1a

**Structure:** pipeline (four numbered steps, top to bottom), as the reference.
**Takeaway (one sentence):** each of 224 PRO-cap models is trained, interpreted, and its
contribution scores mined for motifs and motif instances.
**Size:** 94 mm × 105.8 mm
**Hero:** none — a workflow diagram; route flat, no physical object.

## Panels
| Panel | Job | Position |
|---|---|---|
| a | workflow overview | artboard top-left, 0–266.5 × 0–300 pt |

## Components
| Component | Label | Look | Source |
|---|---|---|---|
| card stack (3 cards) | 1, 2, …, N=224, Biosample | rounded light-grey cards offset down-right | draw (`L.rect`) |
| predicted profile | OUT: predicted profile; 1000 bp | framed track, sense red up / antisense blue down | compute: 1e cache `prediction` |
| predicted counts | predicted counts | framed grey bar | draw |
| BPNet | BPNet convolutional neural network | inner box; slate conv slabs; node network | draw (`L.polygon`, `L.network`-like circles) |
| input sequence | IN: DNA sequence (2114 bp) | coloured 20-mer + one-hot grid (grey = 1) | compute: 1e cache `X` |
| contribution scores | OUT: Base-level contribution scores | logo + viridis heatmap | compute: 1e cache `profile` |
| step arrows | Training ①, Interpretation ② | solid up arrow / dashed down arrow | draw |
| step 3 track | IN: Profile and counts contribution scores | logo with seqlet bars | compute |
| seqlet stacks + CWMs | TF-MoDISco + MotifCompendium; CWMs | line stacks, logos, heatmaps | compute (illustrative) |
| databases | OUT: profile/counts motif databases | text | — |
| Fi-NeMo | Fi-NeMo | text + grey elbow arrow | draw |
| step 4 card | OUT: annotated motif instances; profile; counts; SP/KLF, TATA, Inr; 224× | card, two logos with bars | compute |

## Relations
| From | To | Kind | Drawn as |
|---|---|---|---|
| sequence | BPNet | input | solid arrow |
| BPNet | profile, counts | output | two solid arrows |
| outputs | BPNet → contributions | DeepLIFT | dashed elbow + dashed arrow |
| cards | step-3 track | all experiments | three grey elbow arrows |
| seqlet bars | seqlet stacks | discovery | solid arrows |
| CWMs | step 4 | Fi-NeMo uses CWMs | solid arrow |
| Fi-NeMo | step 4 card | scanning | grey elbow arrow |

## Conventions
- Red/blue only for PRO-cap strands; ACGT logo colours as tangermeme (A green, C blue, G orange, T red).
- Locus shown reverse-complemented (NEUROD1 on minus strand), as panel e.
- Motif names as panel e (`SP/KLF`, not v1's `SP`).

## Negative constraints
- No invented data: every logo, heatmap and track is cache data.
- Nothing past x 266.5 pt or y 300 pt.
