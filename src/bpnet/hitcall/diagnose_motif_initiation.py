#!/usr/bin/env python3
"""PRO-cap initiation signal around motif hits and TF-MoDISco seqlets.

For each (experiment, motif), reads the experiment's processed strand-specific
PRO-cap bigWigs at base resolution around every Fi-NeMo hit (raw
hits_unique.tsv and final hits_filtered.tsv) and every TF-MoDISco seqlet of
that motif (report/seqlets.tsv), oriented by the instance's strand. No peak
summits are used: summits move between calls and a CRE can initiate at
several positions on one strand, so a motif's expected position is judged
against the reads themselves.

Each instance's +/-200 bp profile (both strands) is divided by its total reads
there, so profiles are comparable between seqlets (strong sites) and hits
(mostly weaker ones); instances with no reads are counted separately. The
expected initiation window is taken from where the seqlet profile peaks
(+/-5 bp), and each set's share of local reads in that window is compared with
same-width control windows at -150..-60 and +60..+150 bp, on both strands.
"excess instances" estimates how many instances carry initiation at the
window beyond the control expectation.

Outputs (figures/bpnet/hitcall_diagnostics/motif_initiation/):
  motif_initiation_metaplots.png  normalized profiles, one row per (experiment, motif)
  motif_initiation_summary.tsv    summary statistics per set
  motif_initiation_profiles.tsv   the plotted mean profiles (table view)

Usage:
    python src/bpnet/hitcall/diagnose_motif_initiation.py \\
        --spec ENCSR074XOP:pos_patterns.pattern_12:TATA --spec ENCSR074XOP:pos_patterns.pattern_4:CA-Inr
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pybigtools
import yaml

import compressed_io
from call_hits_bpnet import resolve_experiment_paths

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "experiment_config.yaml"
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "motif_initiation"
REGION_WIDTH = 2114
FLANK = 200
WIN_HALF = 5
CONTROL_OFFSETS = [o for o in range(-150, -59, 10)] + [o for o in range(60, 151, 10)]
# Validated categorical slots 1-3 (light surface); text stays in ink colours
SET_COLORS = {"seqlets": "#2a78d6", "raw hits": "#eb6834", "final hits": "#1baf7a"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def read_tsv(path):
    return pl.read_csv(compressed_io.resolve(path), separator="\t", infer_schema_length=10000)


def load_region_signal(experiment, region_starts, chroms):
    """(N, 2, REGION_WIDTH) int32: plus-strand and |minus-strand| reads per region."""
    cfg = yaml.safe_load(open(CONFIG_PATH))["experiments"][experiment]["processed"]
    out = np.zeros((len(region_starts), 2, REGION_WIDTH), dtype=np.int32)
    for k, key in enumerate(["pl_bigwig", "mn_bigwig"]):
        bw = pybigtools.open(str(REPO_ROOT / cfg[key]))
        sizes = bw.chroms()
        for i, (c, s) in enumerate(zip(chroms, region_starts)):
            a, b = max(s, 0), min(s + REGION_WIDTH, sizes[c])
            if b <= a:
                continue
            v = np.nan_to_num(bw.values(c, int(a), int(b)))
            out[i, k, a - s : b - s] = np.abs(np.rint(v)).astype(np.int32)
        bw.close()
    return out


def instance_profiles(signal, inst):
    """(n, 2, 2*FLANK+1) profiles oriented by instance strand: channel 0 = reads on
    the motif's strand, 1 = opposite strand; x increases downstream of the motif."""
    rows = inst["row"].to_numpy()
    off = inst["offset"].to_numpy()
    plus = inst["strand"].to_numpy() == "+"
    idx = off[:, None] + np.arange(-FLANK, FLANK + 1)[None, :]
    w = signal[rows[:, None, None], np.arange(2)[None, :, None], idx[:, None, :]]  # (n, 2, L)
    # minus-strand instances: take the minus track as "same strand" and reverse,
    # so x runs downstream of the motif
    same = np.where(plus[:, None], w[:, 0], w[:, 1][:, ::-1])
    opp = np.where(plus[:, None], w[:, 1], w[:, 0][:, ::-1])
    return np.stack([same, opp], axis=1)


def normalized_profiles(signal, tab, motif, qc):
    """(instances in window, normalized profiles of those with reads)."""
    inst = (
        tab.filter(pl.col("motif_name") == motif)
        .join(qc.select("peak_id", "row", "peak_region_start"), on="peak_id")
        .with_columns(offset=((pl.col("start") + pl.col("end")) // 2 - pl.col("peak_region_start")).cast(pl.Int64))
        .filter((pl.col("offset") >= FLANK) & (pl.col("offset") < REGION_WIDTH - FLANK))
        .select("row", "offset", "strand")
    )
    if inst.height == 0:
        return 0, None
    prof = instance_profiles(signal, inst).astype(np.float32)
    tot = prof.sum(axis=(1, 2))
    return inst.height, prof[tot > 0] / tot[tot > 0][:, None, None]


def window_share(prof_norm, ch, centre):
    """Per-instance share of local reads in [centre-WIN_HALF, centre+WIN_HALF] on channel ch."""
    c = centre + FLANK
    return prof_norm[:, ch, c - WIN_HALF : c + WIN_HALF + 1].sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", action="append", required=True, metavar="EXP:MOTIF:LABEL",
                        help="experiment, local motif name and a display label; repeatable")
    parser.add_argument("--head", default="profile", choices=["profile", "count"])
    parser.add_argument("--min-trim-len", type=int, default=6)
    parser.add_argument("--output-tag", default=None)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    specs = [s.split(":", 2) for s in args.spec]
    by_exp = {}
    for e, m, lab in specs:
        by_exp.setdefault(e, []).append((m, lab))

    summary, profiles, panels = [], [], []
    for e, motifs in by_exp.items():
        _, hits_dir, _, _ = resolve_experiment_paths(e, args.head, args.min_trim_len, output_tag=args.output_tag)
        qc = read_tsv(hits_dir / "peaks_qc.tsv").select("peak_id", "chr", "peak_region_start").with_row_index("row")
        print(f"{e}: loading PRO-cap signal for {qc.height:,} regions", flush=True)
        signal = load_region_signal(e, qc["peak_region_start"].to_list(), qc["chr"].to_list())
        sets = {
            "seqlets": read_tsv(hits_dir / "report" / "seqlets.tsv"),
            "raw hits": read_tsv(hits_dir / "hits_unique.tsv"),
            "final hits": read_tsv(hits_dir / "hits_filtered.tsv"),
        }
        for m, lab in motifs:
            mean_prof, norms = {}, {}
            for name, tab in sets.items():
                n, norm = normalized_profiles(signal, tab, m, qc)
                if n == 0:
                    summary.append(dict(experiment=e, motif=m, label=lab, set=name, instances=0))
                    continue
                mean_prof[name] = (norm.mean(axis=0), n, norm.shape[0])
                norms[name] = norm
            if "seqlets" not in mean_prof:
                continue
            # expected initiation position: where the seqlet profile peaks (either strand)
            sp = mean_prof["seqlets"][0]
            ch, pos = np.unravel_index(np.argmax(sp), sp.shape)
            centre = int(pos) - FLANK
            for name, (mp, n, n_has) in mean_prof.items():
                norm = norms[name]
                obs = window_share(norm, ch, centre)
                ctrl = np.stack([window_share(norm, c2, centre + o) for c2 in (0, 1) for o in CONTROL_OFFSETS
                                 if abs(centre + o) + WIN_HALF <= FLANK], axis=1)
                ctrl_mean = ctrl.mean(axis=1)
                # instances whose window holds more of their reads than any control window
                beats_all = (obs > ctrl.max(axis=1)).mean()
                chance_beats = 1.0 / (ctrl.shape[1] + 1)  # exchangeable windows: chance of being the largest
                excess = (beats_all - chance_beats) / (1 - chance_beats) * len(obs)
                summary.append(dict(
                    experiment=e, motif=m, label=lab, set=name, instances=n,
                    pct_with_reads=round(100 * n_has / n, 1),
                    window=f"{'same' if ch == 0 else 'opposite'} strand {centre:+d}±{WIN_HALF}",
                    window_share_pct=round(100 * float(obs.mean()), 2),
                    control_share_pct=round(100 * float(ctrl_mean.mean()), 2),
                    enrichment=round(float(obs.mean() / max(ctrl_mean.mean(), 1e-9)), 2),
                    pct_window_beats_all_controls=round(100 * float(beats_all), 1),
                    chance_pct=round(100 * chance_beats, 1),
                    excess_instances=int(round(excess)),
                ))
                for c2, strand_lab in ((0, "same"), (1, "opposite")):
                    for x, y in zip(range(-FLANK, FLANK + 1), mp[c2]):
                        profiles.append(dict(experiment=e, label=lab, set=name, strand=strand_lab, offset=x, mean_share=float(y)))
            panels.append((e, lab, m, mean_prof, ch, centre))

    pl.DataFrame(summary).write_csv(OUT_DIR / "motif_initiation_summary.tsv", separator="\t")
    pl.DataFrame(profiles).write_csv(OUT_DIR / "motif_initiation_profiles.tsv", separator="\t")

    # Small multiples: one row per (experiment, motif); same-strand and opposite-strand panels share y
    fig, axes = plt.subplots(len(panels), 2, figsize=(10, 2.6 * len(panels)), sharex=True, squeeze=False)
    for r, (e, lab, m, mean_prof, ch, centre) in enumerate(panels):
        ymax = max(mp[c].max() for mp, _, _ in mean_prof.values() for c in (0, 1)) * 100 * 1.1
        for c, title in ((0, "reads on the motif's strand"), (1, "reads on the opposite strand")):
            ax = axes[r, c]
            for name, (mp, n, n_has) in mean_prof.items():
                ax.plot(np.arange(-FLANK, FLANK + 1), 100 * mp[c], color=SET_COLORS[name], linewidth=1.2,
                        label=f"{name} (n={n:,})")
            if c == ch:
                ax.axvspan(centre - WIN_HALF, centre + WIN_HALF, color=GRID, zorder=0)
            ax.set_ylim(0, ymax)
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK_2, labelsize=8)
            ax.set_title(f"{e} {lab} ({m.replace('_patterns.pattern_', '')}): {title}", fontsize=9, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel("% of local reads per bp", fontsize=8, color=INK_2)
        axes[r, 0].legend(fontsize=7, frameon=False, labelcolor=INK)
    for ax in axes[-1]:
        ax.set_xlabel("bp from motif centre (downstream of motif = positive)", fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "motif_initiation_metaplots.png", dpi=200)
    print(pl.read_csv(OUT_DIR / "motif_initiation_summary.tsv", separator="\t"))
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
