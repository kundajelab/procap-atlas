**a.** Overview of PRO-cap model atlas training and interpretation. ① A BPNet model is
trained for each of the 224 PRO-cap experiments to predict the base-resolution profile and
total counts of PRO-cap signal from 2114 bp of DNA sequence. ② DeepLIFT attributes both
outputs to base-level contribution scores. ③ TF-MoDISco discovers motifs (CWMs) from the
contribution scores of each experiment, and MotifCompendium clusters them into profile and
counts motif databases. ④ Fi-NeMo calls motif instances with these CWMs in every experiment.
Data shown are from the neuron model at the *NEUROD1* promoter (panel e): predicted profile
(clipped at 12% of the TSS peak), one-hot input and profile contribution scores over the
TATA box, and profile and counts contribution scores over the TSS-proximal 176 bp. CWMs and
instance marks are illustrative.
