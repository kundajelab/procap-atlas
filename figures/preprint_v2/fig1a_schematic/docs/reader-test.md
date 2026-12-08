# Reader test (own cold read of the thumbnail)

Read: one model per biosample (224) is trained from DNA sequence to predict a strand-specific
profile and a count; DeepLIFT turns it into per-base scores; seqlets from those scores are
clustered into CWMs with TF-MoDISco + MotifCompendium; Fi-NeMo then marks motif instances
(SP/KLF, ZBTB14, TATA, Inr) separately for the profile and counts heads.

Key ideas 1–5: all conveyed. False / must-not claims: none read; the CWMs could be taken
as compendium averages — the caption says they are illustrative.
