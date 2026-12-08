#!/usr/bin/env python3
"""QC metrics and PRO-cap metaplots for every core-promoter motif, at every cutoff.

For each experiment's profile-head local motifs in the ENCODE MotifCompendium
v30 core-promoter clusters (TATA ProCap_TBP_0, TA-Inr ProCap_PRDM14_0, CA-Inr
ProCap_NACC2_0 / ProCap_SRY_0, and the untiered ProCap_NACC2_2), compares
TF-MoDISco seqlets, all hits (hits_dedensified.tsv, the set the tiers rank),
and the top fraction of hits by the tier model's score
(tier_core_promoter_hits.py, configs/core_promoter_tiers.json) and by
hit_coefficient_global alone, at 1, 2, 5, 10, 20, 30 and 50%, and hits at or
above model probabilities 0.2-0.7 (TATA's tiers are probability floors).

Per set: hits, hits per peak region, share with local reads, share
"positioned" (initiation in the seqlet-defined window, as in
diagnose_hit_score_strata.py), chance-corrected precision, real hits and
their share of all hits' real hits, and the fold enrichment of reads in the
expected window over the profile's own flank. Reads only evaluate; the model
and tiers do not see them.

Outputs (figures/bpnet/hitcall_diagnostics/core_promoter_qc/):
  qc_metrics.tsv              one row per experiment x motif x set
  mean_profiles.tsv.gz        mean normalised profile per set, both strands, +/-200 bp
  metaplots/{exp}_{motif}.png fold over own flank, model and score rankings

Usage:
    python src/bpnet/hitcall/dump_core_promoter_qc.py                    # every experiment with hits
    python src/bpnet/hitcall/dump_core_promoter_qc.py -e ENCSR074XOP
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import compressed_io
from call_hits_bpnet import resolve_experiment_paths
from diagnose_hit_score_strata import instances, positioned_calls, seqlet_window
from diagnose_motif_initiation import (
    BIN, FLANK, FLANK_FOLD_START, WIN_HALF, instance_profiles, load_region_signal, modisco_seqlets, read_tsv,
)
from tier_core_promoter_hits import CONFIG, MAPPING, feature_exprs, load_config, score, within_motif_rank

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO_ROOT / "figures" / "bpnet" / "hitcall_diagnostics" / "core_promoter_qc"
CLUSTERS = {"ProCap_TBP_0": "TATA", "ProCap_PRDM14_0": "TA-Inr", "ProCap_NACC2_0": "CA-Inr",
            "ProCap_SRY_0": "CA-Inr", "ProCap_NACC2_2": "CA-Inr (NACC2_2, untiered)"}
FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
PLOT_FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.30]
PROBABILITIES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
PLOT_PROBABILITIES = [0.7, 0.6, 0.5, 0.4, 0.3]
# Ordinal blue ramp, strictest darkest (validated --ordinal); seqlets categorical orange
RAMP = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#84b9f3"]
SEQLET_COLOR, ALL_COLOR = "#eb6834", "#8a8985"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def mean_norm(prof):
    tot = prof.sum(axis=(1, 2))
    if not (tot > 0).any():
        return np.zeros(prof.shape[1:], np.float32)
    return (prof[tot > 0] / tot[tot > 0][:, None, None]).mean(axis=0)


def flank_fold(mp):
    flank = np.concatenate([mp[:, :FLANK - FLANK_FOLD_START], mp[:, FLANK + FLANK_FOLD_START + 1:]], axis=1).mean()
    return mp / max(flank, 1e-12)


def metrics(has, pos, chance, n_regions, total_real, fold_win):
    n = len(pos)
    prec = (pos.mean() - chance) / (1 - chance) if n else np.nan
    real = prec * n if n else 0.0
    return dict(hits=n, hits_per_region=round(n / n_regions, 4), pct_with_reads=round(100 * has.mean(), 1) if n else None,
                pct_positioned=round(100 * pos.mean(), 2) if n else None, chance_pct=round(100 * chance, 2),
                precision_pct=round(100 * prec, 2) if n else None, real_hits=round(real, 1),
                pct_real_kept=round(100 * real / total_real, 1) if total_real > 0 else None,
                window_fold_over_flank=round(float(fold_win), 2))


def experiments_with_core(mapping, min_trim_len, output_tag):
    out = []
    for e in sorted(mapping["experiment"].unique().to_list()):
        try:
            _, d, _, _ = resolve_experiment_paths(e, "profile", min_trim_len, output_tag=output_tag)
        except Exception:
            continue
        if compressed_io.exists(d / "hits_dedensified.tsv"):
            out.append(e)
    return out


def plot_motif(e, m, label, window, curves, out_path):
    """curves: {ranking: {set_name: (fold profile (2, L), n)}}; seqlets/all in every ranking."""
    ch, centre = window
    x = np.arange(-FLANK, FLANK + 1)
    nb = len(x) // BIN
    xb = x[: nb * BIN].reshape(nb, BIN).mean(axis=1)
    rankings = list(curves)
    fig, axes = plt.subplots(len(rankings), 2, figsize=(11, 2.7 * len(rankings)), sharex=True, sharey=True, squeeze=False)
    for r, rk in enumerate(rankings):
        for col, c in enumerate((ch, 1 - ch)):
            ax = axes[r, col]
            ax.axhline(1, color=INK_2, linewidth=0.6, linestyle="--")
            if col == 0:
                ax.axvspan(centre - WIN_HALF, centre + WIN_HALF, color=GRID, zorder=0)
            for name, (fp, n) in curves[rk].items():
                y = fp[c][: nb * BIN].reshape(nb, BIN).mean(axis=1)
                if name == "seqlets":
                    kw = dict(color=SEQLET_COLOR, linewidth=2)
                elif name == "all hits":
                    kw = dict(color=ALL_COLOR, linewidth=1.4, linestyle="--")
                else:
                    kw = dict(color=RAMP[list(curves[rk]).index(name) - 2], linewidth=1.4)
                ax.plot(xb, np.maximum(y, 1e-2), label=f"{name} (n={n:,})", **kw)
            ax.set_yscale("log")
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK_2, labelsize=7)
            strand = "initiation strand" if col == 0 else "other strand"
            ax.set_title(f"ranked by {rk}: {strand}", fontsize=8.5, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel("fold over own flank (log)", fontsize=8, color=INK_2)
        axes[r, 1].legend(fontsize=6.5, frameon=False, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1))
    for ax in axes[-1]:
        ax.set_xlabel("bp from motif centre, 5-bp bins (downstream of motif = positive)", fontsize=8, color=INK_2)
    fig.suptitle(f"{e} {label} ({m}); shaded = seqlet initiation window", fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-e", "--experiment", action="append", default=None)
    parser.add_argument("--min-trim-len", type=int, default=6)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    (args.out_dir / "metaplots").mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    mapping = pl.read_csv(MAPPING, separator="\t").filter(pl.col("compendium_motif_name").is_in(list(CLUSTERS)))
    exps = args.experiment or experiments_with_core(mapping, args.min_trim_len, args.output_tag)
    print(f"{len(exps)} experiment(s)", flush=True)

    rows, prof_rows = [], []
    for e in exps:
        motifs = mapping.filter(pl.col("experiment") == e)
        if motifs.height == 0:
            continue
        _, d, _, _ = resolve_experiment_paths(e, "profile", args.min_trim_len, output_tag=args.output_tag)
        qc = read_tsv(d / "peaks_qc.tsv").select("peak_id", "chr", "peak_region_start").with_row_index("row")
        print(f"{e}: loading PRO-cap signal for {qc.height:,} regions", flush=True)
        signal = load_region_signal(e, qc["peak_region_start"].to_list(), qc["chr"].to_list())
        hits = read_tsv(d / "hits_dedensified.tsv")
        for r in motifs.iter_rows(named=True):
            m, cl = r["local_motif_name"], r["compendium_motif_name"]
            label = CLUSTERS[cl]
            seq = instances(modisco_seqlets(e, "profile", m, qc), m, qc)
            if seq.height == 0:
                continue
            ch, centre = seqlet_window(signal, seq)
            inst = instances(hits, m, qc)
            if inst.height == 0:
                continue
            inst = inst.with_columns(**feature_exprs()).with_columns(
                rank_score=within_motif_rank("hit_coefficient_global", "motif_name"))
            rankings = {"hit_coefficient_global": "rank_score"}
            el = config["clusters"].get(cl)
            if el is not None:
                sc = score(inst, config["elements"][el])
                inst = inst.with_columns(core_score=pl.Series(sc), core_prob=pl.Series(1 / (1 + np.exp(-sc)))).with_columns(
                    rank_model=within_motif_rank("core_score", "motif_name"))
                rankings = {"tier model": "rank_model", **rankings}
            model = config["elements"][el] if el else {}
            tier_kind = model.get("tier_kind", "rank")
            tiers = {(tier_kind, v): k for k, v in model.get("tiers", {}).items()}

            prof = instance_profiles(signal, inst).astype(np.float32)
            has, pos, chance = positioned_calls(signal, inst, ch, centre)
            total_real = (pos.mean() - chance) / (1 - chance) * len(pos)
            seq_prof = instance_profiles(signal, seq).astype(np.float32)
            s_has, s_pos, _ = positioned_calls(signal, seq, ch, centre)
            c = centre + FLANK

            def add(set_name, ranking, mask_prof, h, p, threshold=None, kind="rank"):
                mp = mean_norm(mask_prof)
                fp = flank_fold(mp)
                fold_win = fp[ch, c - WIN_HALF:c + WIN_HALF + 1].mean()
                rows.append(dict(experiment=e, motif=m, cluster=cl, element=label, ranking=ranking, set=set_name,
                                 cutoff_kind=kind if threshold is not None else "", cutoff=threshold,
                                 tier=tiers.get((kind, threshold), "") if ranking.startswith("tier model") else "",
                                 window=f"{'same' if ch == 0 else 'opposite'} {centre:+d}",
                                 **metrics(h, p, chance, qc.height, total_real, fold_win)))
                for strand_i, strand in ((ch, "initiation"), (1 - ch, "other")):
                    prof_rows.append(dict(experiment=e, motif=m, ranking=ranking, set=set_name, strand=strand,
                                          profile=",".join(f"{v:.5g}" for v in mp[strand_i])))
                return fp, len(p)

            curves = {rk: {} for rk in rankings}
            fp_seq = add("seqlets", "", seq_prof, s_has, s_pos)
            fp_all = add("all hits", "", prof, has, pos)
            for rk, col in rankings.items():
                curves[rk]["seqlets"] = fp_seq
                curves[rk]["all hits"] = fp_all
                rank = inst[col].to_numpy()
                for f in FRACTIONS:
                    sel = rank <= f
                    name = f"top {round(100 * f)}%"
                    out = add(name, rk, prof[sel], has[sel], pos[sel], threshold=f)
                    if f in PLOT_FRACTIONS:
                        curves[rk][name] = out
            if el is not None:
                rk = "tier model probability"
                curves[rk] = {"seqlets": fp_seq, "all hits": fp_all}
                prob = inst["core_prob"].to_numpy()
                for q in PROBABILITIES:
                    sel = prob >= q
                    name = f"p >= {q}"
                    out = add(name, rk, prof[sel], has[sel], pos[sel], threshold=q, kind="probability")
                    if q in PLOT_PROBABILITIES:
                        curves[rk][name] = out
                curves[rk] = {k: curves[rk][k] for k in ["seqlets", "all hits"] + [f"p >= {q}" for q in PLOT_PROBABILITIES]}
            print(f"  {m} ({cl}): {seq.height:,} seqlets, {inst.height:,} hits", flush=True)
            if not args.no_plot:
                plot_motif(e, m, label, (ch, centre), curves,
                           args.out_dir / "metaplots" / f"{e}_{m.replace('_patterns.', '_')}.png")
        del signal

    pl.DataFrame(rows).write_csv(args.out_dir / "qc_metrics.tsv", separator="\t")
    compressed_io.write_tsv(pl.DataFrame(prof_rows), args.out_dir / "mean_profiles.tsv")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
