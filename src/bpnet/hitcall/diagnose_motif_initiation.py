#!/usr/bin/env python3
"""PRO-cap initiation signal around motif hits and TF-MoDISco seqlets.

For each (experiment, motif), reads the experiment's processed strand-specific
PRO-cap bigWigs at base resolution around every Fi-NeMo hit (raw
hits_unique.tsv and final hits_filtered.tsv) and every TF-MoDISco seqlet of
that motif (placed from its MoDISco h5; see modisco_seqlets()), oriented by
the instance's strand. No peak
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

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pybigtools
import yaml

import compressed_io
from call_hits_bpnet import DEFAULT_CWM_TRIM_THRESHOLD, resolve_experiment_paths
from finemo.data_io import trim_motif

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "experiment_config.yaml"
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "motif_initiation"
MODISCO_DIR = REPO_ROOT / "modisco" / "bpnet"
REGION_WIDTH = 2114
FLANK = 200
WIN_HALF = 5
FLANK_FOLD_START = 100  # flank background for fold change: |offset| > 100 bp, both strands
BIN = 5  # bp per bin in the fold-change figure, as in the preprint metaprofiles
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


def modisco_seqlets(experiment, head, local_motif_name, qc):
    """Seqlets of one local motif as a hits-like table (peak_id, motif_name, start,
    end, strand), placed straight from the experiment's MoDISco h5 rather than a
    report's seqlets.tsv: reports made before report_bpnet.py passed -W 1000
    place every seqlet 300 bp too far right. Mirrors
    metaplot_motif.seqlet_positions(): seqlet coordinates are local to the
    h5's window_size crop of each region, example_idx is the region's peak_id,
    and each seqlet is trimmed to the pattern's informative core
    (trim_motif at the default threshold), mirrored for reverse-complement
    matches. strand is "-" for reverse-complement matches, as for hits. One row
    per genomic site."""
    grp, pat = local_motif_name.split(".")
    with h5py.File(MODISCO_DIR / f"{experiment}_{'count' if head == 'count' else 'profile'}.modisco.h5", "r") as f:
        window = int(f.attrs["window_size"])
        s = f[grp][pat]["seqlets"]
        starts, ends, idx, rc = s["start"][:], s["end"][:], s["example_idx"][:], s["is_revcomp"][:].astype(bool)
        cwm = f[grp][pat]["contrib_scores"][:]
    t0, t1 = trim_motif(cwm.T, DEFAULT_CWM_TRIM_THRESHOLD)
    crop = REGION_WIDTH // 2 - window // 2
    region_start = dict(zip(qc["peak_id"].to_list(), qc["peak_region_start"].to_list()))
    keep = np.array([int(i) in region_start for i in idx])
    base = np.array([region_start.get(int(i), 0) for i in idx]) + crop
    start = np.where(rc, base + ends - t1, base + starts + t0)
    out = pl.DataFrame({
        "peak_id": idx[keep].astype(np.int64), "motif_name": local_motif_name,
        "start": start[keep].astype(np.int64), "end": (start[keep] + (t1 - t0)).astype(np.int64),
        "strand": np.where(rc[keep], "-", "+"),
    })
    # A seqlet in overlapping peak regions appears once per region; keep one per
    # genomic site, as the report's seqlets.tsv does
    return (out.join(qc.select(pl.col("peak_id").cast(pl.Int64), "chr"), on="peak_id")
               .unique(subset=["chr", "start", "strand"], keep="first", maintain_order=True))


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


def plot_fold_over_flank(panels, out_path):
    """Each set's mean profile divided by its own flank background (|offset| > 100 bp,
    both strands), in 5-bp bins on a log axis, so seqlets and hits read on one scale.
    Rows are oriented so the strand carrying the seqlet initiation peak comes first."""
    x = np.arange(-FLANK, FLANK + 1)
    nb = len(x) // BIN
    xb = x[: nb * BIN].reshape(nb, BIN).mean(axis=1)
    fig, axes = plt.subplots(len(panels), 2, figsize=(10, 2.4 * len(panels)), sharex=True, squeeze=False)
    for r, (e, lab, m, mean_prof, ch, centre) in enumerate(panels):
        order = (ch, 1 - ch)
        for col, c in enumerate(order):
            ax = axes[r, col]
            ax.axhline(1, color=INK_2, linewidth=0.6, linestyle="--")
            for name, (mp, n, n_has) in mean_prof.items():
                flank = np.concatenate([mp[:, :FLANK - FLANK_FOLD_START], mp[:, FLANK + FLANK_FOLD_START + 1:]], axis=1).mean()
                y = mp[c][: nb * BIN].reshape(nb, BIN).mean(axis=1) / max(flank, 1e-12)
                ax.plot(xb, np.maximum(y, 1e-2), color=SET_COLORS[name], linewidth=1.4, label=f"{name} (n={n:,})")
            ax.set_yscale("log")
            if col == 0:
                ax.axvspan(centre - WIN_HALF, centre + WIN_HALF, color=GRID, zorder=0)
                ax.set_ylabel("fold over own flank (log)", fontsize=8, color=INK_2)
            ax.grid(axis="y", color=GRID, linewidth=0.6, which="major")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK_2, labelsize=8)
            strand = "initiation strand (seqlet peak)" if col == 0 else "other strand"
            ax.set_title(f"{e} {lab} ({m.replace('_patterns.pattern_', '')}): {strand}", fontsize=9, color=INK, loc="left")
        axes[r, 1].legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("bp from motif centre, 5-bp bins (downstream of motif = positive)", fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", action="append", required=True, metavar="EXP:MOTIF:LABEL",
                        help="experiment, local motif name and a display label; repeatable")
    parser.add_argument("--head", default="profile", choices=["profile", "count"])
    parser.add_argument("--min-trim-len", type=int, default=6)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR,
                        help=f"output directory (default: {OUT_DIR})")
    args = parser.parse_args()
    OUT_DIR = args.out_dir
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
        hit_sets = {
            "raw hits": read_tsv(hits_dir / "hits_unique.tsv"),
            "final hits": read_tsv(hits_dir / "hits_filtered.tsv"),
        }
        for m, lab in motifs:
            mean_prof, norms = {}, {}
            sets = {"seqlets": modisco_seqlets(e, args.head, m, qc), **hit_sets}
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
                c0 = centre + FLANK
                flank = np.concatenate([mp[:, :FLANK - FLANK_FOLD_START], mp[:, FLANK + FLANK_FOLD_START + 1:]], axis=1)
                summary.append(dict(
                    experiment=e, motif=m, label=lab, set=name, instances=n,
                    peak_over_flank=round(float(mp[ch, c0 - WIN_HALF:c0 + WIN_HALF + 1].mean() / max(flank.mean(), 1e-12)), 1),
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
    plt.close(fig)
    plot_fold_over_flank(panels, OUT_DIR / "motif_initiation_fold_over_flank.png")
    print(pl.read_csv(OUT_DIR / "motif_initiation_summary.tsv", separator="\t"))
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
