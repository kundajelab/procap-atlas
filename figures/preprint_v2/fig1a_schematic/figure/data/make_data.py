"""Data for the Fig. 1a schematic, from the Fig. 1e NEUROD1 cache (neuron, ENCSR342WAR).

Everything the schematic draws as data comes from the real 7-fold ensemble output
cached by notebooks/run_dual_locus_figure.py, so panel a shows the same locus as 1e:

- predicted profile (1000 bp, both strands)
- one-hot input and profile DeepLIFT for a 20 bp window over the TATA box
- profile and counts DeepLIFT over the TSS-proximal 176 bp (SP/KLF ... Inr)
- illustrative "CWMs": the locus's own attribution at three annotated motifs
  (not the compendium cluster averages)

The locus is shown reverse-complemented (NEUROD1 is on the minus strand), as in 1e.

Run from the repo root:
    uv run --frozen python figures/preprint_v2/fig1a_schematic/figure/data/make_data.py
Writes figure/data/fig1a.json and figure/art/logo_*.svg.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tangermeme.plot import plot_logo

REPO = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
ART = HERE.parent / "art"
CACHE = REPO / "figures/preprint_v2/fig1e_figS2/cache/ENCSR342WAR_chr2_181680497-181680896.npz"

z = np.load(CACHE)
LOGO0 = int(z["logo_start"])  # 0-based start of the 400 bp attribution window
LOGO1 = int(z["logo_end"])
assert LOGO1 - LOGO0 == 400


def rc(m):
    return m[::-1, ::-1].copy()  # ACGT rows -> TGCA, columns reversed


def window(arr, g_lo, g_hi):
    """Columns for 1-based inclusive genomic [g_lo, g_hi], reverse-complemented."""
    i0, i1 = g_lo - 1 - LOGO0, g_hi - LOGO0
    return rc(arr[:, i0:i1])


# Attribution arrays are DeepLIFT x one-hot (one nonzero base per column).
prof, cnt = z["profile"], z["count"]
X = z["X"][0]  # (4, 2114) one-hot, full model input
mid = X.shape[1] // 2
onehot400 = X[:, mid - 200: mid + 200]
assert np.allclose((np.abs(prof) > 0).astype(float).sum(0) <= 1, True)

out = {"source": str(CACHE.relative_to(REPO)), "orientation": "reverse complement"}

# Predicted profile: 1000 bp centred on the peak. Rows assumed [plus, minus];
# in the rc view the minus strand is sense.
pred = z["prediction"]
sense, anti = pred[1][::-1], pred[0][::-1]
out["pred_sense_peak_bp"] = int(np.argmax(sense))
out["pred_sum"] = {"row0": float(pred[0].sum()), "row1": float(pred[1].sum())}
k = 4  # 250 points per strand
out["pred_sense"] = (sense.reshape(-1, k).max(1) / sense.max()).round(4).tolist()
out["pred_anti"] = (anti.reshape(-1, k).max(1) / sense.max()).round(4).tolist()

# 20 bp input / contribution window over the TATA box (TATA 181680540-549).
SEQ_LO, SEQ_HI = 181680535, 181680554
oh = window(onehot400, SEQ_LO, SEQ_HI)
pa = window(prof, SEQ_LO, SEQ_HI)
out["seq"] = "".join("ACGT"[i] for i in oh.argmax(0))
out["onehot"] = oh.astype(int).tolist()
mx = np.abs(pa).max()
out["contrib"] = (np.abs(pa) / mx).round(4).tolist()  # |score| in the observed base's cell

# TSS-proximal track: 181680505-181680680 (176 bp), reverse-complemented.
TR_LO, TR_HI = 181680505, 181680680
L = TR_HI - TR_LO + 1
MOTIFS = [  # configs/figure1e_motifs.tsv
    ("SP/KLF", 181680651, 181680665, "SP"),
    ("ZBTB14", 181680613, 181680631, None),  # step 4 only: no CWM drawn in step 3
    ("SP/KLF", 181680570, 181680580, "SP"),
    ("TATA", 181680540, 181680549, "TATA"),
    ("Inr", 181680514, 181680520, "Inr"),
]


def disp(g_lo, g_hi):
    """Display columns [c0, c1) of a genomic interval inside the rc track."""
    return TR_HI - g_hi, TR_HI - g_lo + 1


tracks = {"profile": window(prof, TR_LO, TR_HI), "counts": window(cnt, TR_LO, TR_HI)}
out["track_len"] = L
out["motifs"] = []
for name, lo, hi, cwm in MOTIFS:
    c0, c1 = disp(lo, hi)
    mass = {h: float(np.clip(t[:, c0:c1], 0, None).sum()) for h, t in tracks.items()}
    out["motifs"].append({"name": name, "c0": c0, "c1": c1, "cwm": cwm, "mass": mass})
# A head's row annotates a motif when its positive attribution mass is at least
# 25 % of that head's strongest annotated motif (a display rule, not Fi-NeMo).
for h in tracks:
    top = max(m["mass"][h] for m in out["motifs"])
    for m in out["motifs"]:
        m.setdefault("called", {})[h] = m["mass"][h] >= 0.25 * top


def save_logo(mat, name, w_in, h_in, ylim=None):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    plot_logo(torch.tensor(mat, dtype=torch.float32), ax=ax)
    ax.set_xlim(-0.5, mat.shape[1] - 0.5)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.axis("off")
    fig.savefig(ART / f"{name}.svg", transparent=True)
    plt.close(fig)
    return list(ax.get_ylim())


ART.mkdir(exist_ok=True)
# Shared y-limits per head so heights compare across the two step-4 rows' own scales.
lims = {}
for h, t in tracks.items():
    lo, hi = t.min(), t.max()
    lims[h] = (lo * 1.05, hi * 1.05)
PT = 1 / 72  # logos are exported at their placed size (pt) so svgFile need not rescale
out["logo_ylim"] = {
    "track3_profile": save_logo(tracks["profile"], "logo_track3_profile", 198 * PT, 22 * PT, lims["profile"]),
    "row4_profile": save_logo(tracks["profile"], "logo_row4_profile", 180 * PT, 12 * PT, lims["profile"]),
    "row4_counts": save_logo(tracks["counts"], "logo_row4_counts", 180 * PT, 12 * PT, lims["counts"]),
    "seq20": save_logo(pa, "logo_seq20", 95 * PT, 12 * PT),
}
out["track_baseline_frac"] = {h: float(-lims[h][0] / (lims[h][1] - lims[h][0])) for h in tracks}
out["seq20_baseline_frac"] = float(-out["logo_ylim"]["seq20"][0] / np.diff(out["logo_ylim"]["seq20"])[0])

# Illustrative CWMs: the locus's own profile attribution at three motifs.
out["cwms"] = {}
for key, (lo, hi) in {"SP": (181680570, 181680580), "TATA": (181680540, 181680549),
                      "Inr": (181680514, 181680520)}.items():
    m = window(prof, lo, hi)
    save_logo(np.clip(m, 0, None), f"logo_cwm_{key}", m.shape[1] * 2.2 * PT, 8 * PT, (0, np.clip(m, 0, None).max() * 1.02))
    out["cwms"][key] = {"len": m.shape[1], "heat": (np.abs(m) / np.abs(m).max()).round(4).tolist()}

(HERE / "fig1a.json").write_text(json.dumps(out))
print(json.dumps({k: v for k, v in out.items() if k in ("seq", "pred_sense_peak_bp", "pred_sum", "track_len")}))
for m in out["motifs"]:
    print(m["name"], m["c0"], m["c1"], {h: round(v, 4) for h, v in m["mass"].items()}, m["called"])
sys.exit(0)
