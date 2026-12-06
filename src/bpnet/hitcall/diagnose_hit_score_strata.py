#!/usr/bin/env python3
"""Precision of a motif's hits by hit-score decile, judged against PRO-cap signal.

For calibrating a per-motif score cutoff. For each (experiment, motif) the
motif's expected initiation window (strand and offset) is taken from its
TF-MoDISco seqlets (placed from the MoDISco h5), as in diagnose_motif_initiation.py. Each hit is then
"positioned" if, among its reads within +/-200 bp, the expected window holds
more than any same-width control window (both strands, 60-150 bp away). One
hit is a noisy call; over a bin of hits,

  precision = (fraction positioned - chance) / (1 - chance)

estimates the share of hits with initiation at the expected position, with
chance = 1 / (number of windows compared). Hits with no reads count as not
positioned. Hits are binned into within-motif deciles of each score
(hit_coefficient, hit_coefficient_global, hit_similarity, hit_importance), for
all chromosomes and separately for even- and odd-numbered model folds
(configs/chrom_splits.yaml), so a cutoff chosen on one half can be checked on
the other. Reads only calibrate the cutoff; no hit is kept or dropped by its
own reads.

Outputs (figures/bpnet/hitcall_diagnostics/hit_score_strata/):
  hit_score_strata.tsv        per experiment, motif, stage, score, fold half, decile:
                              hits, with reads, positioned, precision, real hits;
                              and the same cumulatively for "keep this decile and above"
  hit_score_strata.png        precision by decile, one panel per experiment x motif x stage

Usage:
    python src/bpnet/hitcall/diagnose_hit_score_strata.py \\
        --spec ENCSR074XOP:pos_patterns.pattern_12:TATA --spec ENCSR074XOP:pos_patterns.pattern_4:CA-Inr
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

from call_hits_bpnet import resolve_experiment_paths
from diagnose_motif_initiation import (
    CONTROL_OFFSETS, FLANK, REGION_WIDTH, WIN_HALF, instance_profiles, load_region_signal, modisco_seqlets,
    read_tsv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "hit_score_strata"
SCORES = ["hit_coefficient", "hit_coefficient_global", "hit_similarity", "hit_importance"]
STAGE_FILES = {"raw": "hits_unique.tsv", "dedensified": "hits_dedensified.tsv",
               "confidence-filtered": "hits_confidence_filtered.tsv", "final": "hits_filtered.tsv"}
# Validated categorical slots 1-4; light-surface contrast warnings are relieved by
# markers, direct labels and the TSV table view
SCORE_COLORS = dict(zip(SCORES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
SCORE_MARKERS = dict(zip(SCORES, ["o", "s", "^", "D"]))
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
N_BINS = 10


def fold_half(chrom_splits_path):
    folds = yaml.safe_load(open(chrom_splits_path))["folds"]
    return {c: ("even folds" if int(k) % 2 == 0 else "odd folds") for k, cs in folds.items() for c in cs}


def instances(tab, motif, qc):
    return (tab.filter(pl.col("motif_name") == motif)
              .join(qc.select("peak_id", "row", "peak_region_start"), on="peak_id")
              .with_columns(offset=((pl.col("start") + pl.col("end")) // 2 - pl.col("peak_region_start")).cast(pl.Int64))
              .filter((pl.col("offset") >= FLANK) & (pl.col("offset") < REGION_WIDTH - FLANK)))


def positioned_calls(signal, inst, ch, centre):
    """Per instance: has reads, and expected window > every control window."""
    prof = instance_profiles(signal, inst).astype(np.float32)
    c = centre + FLANK
    win = prof[:, ch, c - WIN_HALF:c + WIN_HALF + 1].sum(axis=1)
    ctrl = np.stack([prof[:, c2, c + o - WIN_HALF:c + o + WIN_HALF + 1].sum(axis=1)
                     for c2 in (0, 1) for o in CONTROL_OFFSETS if abs(centre + o) + WIN_HALF <= FLANK], axis=1)
    has = prof.sum(axis=(1, 2)) > 0
    return has, has & (win > ctrl.max(axis=1)), 1.0 / (ctrl.shape[1] + 1)


def seqlet_window(signal, seqlets):
    prof = instance_profiles(signal, seqlets).astype(np.float32)
    tot = prof.sum(axis=(1, 2))
    mean = (prof[tot > 0] / tot[tot > 0][:, None, None]).mean(axis=0)
    ch, pos = np.unravel_index(np.argmax(mean), mean.shape)
    return int(ch), int(pos) - FLANK


def stats(has, pos, chance):
    n = len(pos)
    frac = pos.mean() if n else np.nan
    prec = (frac - chance) / (1 - chance) if n else np.nan
    return dict(hits=n, with_reads=int(has.sum()), positioned=int(pos.sum()),
                precision=round(float(prec), 4) if n else None, real_hits=round(float(prec * n), 1) if n else None)


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", action="append", required=True, metavar="EXP:MOTIF:LABEL")
    parser.add_argument("--head", default="profile", choices=["profile", "count"])
    parser.add_argument("--min-trim-len", type=int, default=6)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument("--stages", nargs="+", default=["raw", "final"], choices=list(STAGE_FILES))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    OUT_DIR = args.out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    half_of = fold_half(REPO_ROOT / "configs" / "chrom_splits.yaml")

    by_exp = {}
    for s in args.spec:
        e, m, lab = s.split(":", 2)
        by_exp.setdefault(e, []).append((m, lab))
    rows, panels = [], []
    for e, motifs in by_exp.items():
        _, d, _, _ = resolve_experiment_paths(e, args.head, args.min_trim_len, output_tag=args.output_tag)
        qc = read_tsv(d / "peaks_qc.tsv").select("peak_id", "chr", "peak_region_start").with_row_index("row")
        print(f"{e}: loading PRO-cap signal for {qc.height:,} regions", flush=True)
        signal = load_region_signal(e, qc["peak_region_start"].to_list(), qc["chr"].to_list())
        stage_tabs = {st: read_tsv(d / STAGE_FILES[st]) for st in args.stages}
        for m, lab in motifs:
            ch, centre = seqlet_window(signal, instances(modisco_seqlets(e, args.head, m, qc), m, qc))
            for st, tab in stage_tabs.items():
                inst = instances(tab, m, qc)
                if inst.height == 0:
                    continue
                has, pos, chance = positioned_calls(signal, inst, ch, centre)
                halves = np.array([half_of.get(c, "other") for c in inst["chr"].to_list()])
                curves = {}
                for score in SCORES:
                    x = inst[score].to_numpy()
                    edges = np.quantile(x, np.linspace(0, 1, N_BINS + 1))
                    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, N_BINS - 1)
                    for half in ("all", "even folds", "odd folds"):
                        sel = np.ones(len(x), bool) if half == "all" else halves == half
                        for k in range(N_BINS):
                            for mode, mask in (("decile", b == k), ("keep_at_or_above", b >= k)):
                                mm = sel & mask
                                rows.append(dict(experiment=e, motif=m, label=lab, stage=st, score=score,
                                                 fold_half=half, mode=mode, decile=k + 1,
                                                 score_lower=float(edges[k]), window=f"{'same' if ch == 0 else 'opposite'} {centre:+d}",
                                                 chance=round(chance, 4), **stats(has[mm], pos[mm], chance)))
                    curves[score] = [r["precision"] for r in rows[-N_BINS * 2 * 3:] if r["fold_half"] == "all" and r["mode"] == "decile"]
                panels.append((e, lab, m, st, inst.height, curves, stats(has, pos, chance)["precision"]))
                print(f"  {e} {lab} {st}: {inst.height:,} hits, overall precision {stats(has, pos, chance)['precision']}", flush=True)
    pl.DataFrame(rows).write_csv(OUT_DIR / "hit_score_strata.tsv", separator="\t")
    if args.no_plot:
        print(f"Wrote {OUT_DIR}")
        return

    fig, axes = plt.subplots(len(panels) // 2 + len(panels) % 2, 2, figsize=(10, 2.6 * (len(panels) // 2 + len(panels) % 2)),
                             squeeze=False, sharex=True)
    for i, (e, lab, m, st, n, curves, overall) in enumerate(panels):
        ax = axes[i // 2, i % 2]
        ax.axhline(0, color=INK_2, linewidth=0.6, linestyle="--")
        ax.axhline(100 * overall, color=GRID, linewidth=1.2)
        for score, ys in curves.items():
            ys = [100 * y if y is not None else np.nan for y in ys]
            ax.plot(range(1, N_BINS + 1), ys, color=SCORE_COLORS[score], marker=SCORE_MARKERS[score],
                    markersize=4, linewidth=1.4, label=score)
            ax.annotate(score.replace("hit_", ""), (N_BINS, ys[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=6, color=INK_2, va="center")
        ax.set_title(f"{e} {lab} ({m.replace('_patterns.pattern_', '')}), {st} hits (n={n:,})", fontsize=8.5, color=INK, loc="left")
        ax.set_ylabel("% hits positioned", fontsize=8, color=INK_2)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=7)
        ax.set_xlim(0.5, N_BINS + 1.8)
    for ax in axes[-1]:
        ax.set_xlabel("score decile within motif (1 = lowest)", fontsize=8, color=INK_2)
        ax.set_xticks(range(1, N_BINS + 1))
    for j in range(len(panels), axes.size):
        axes.flat[j].set_axis_off()
    axes[0, 0].legend(fontsize=6.5, frameon=False, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hit_score_strata.png", dpi=200)
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
