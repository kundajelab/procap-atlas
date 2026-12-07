"""Manuscript-style dual-locus browser figure (Fig. 1e, Fig. S2).

Two experiments at one region, each as a block of four rows -- observed
PRO-cap coverage, predicted coverage, counts DeepLIFT (rescaled to RPM),
profile DeepLIFT -- with a left label column (biosample once per block, track
names per row), shaded and labelled motif columns from a TSV, and optional
TSS arrows.

Compute and plotting are split: ``compute`` runs the fold ensemble and
DeepLIFT (GPU) and caches raw arrays per experiment in ``<out>/cache/``;
``plot`` redraws from that cache (light enough for a login node). ``all``
does both. The science path is the same as the dual-locus notebook
(``setup_experiment``/``region_input``/``ensemble_prediction``/
``deeplift_attributions``/``cpm_scale_for``/``paired_*`` from
``notebooks/locus_viewer.py``); only the drawing differs.

Example (repo root):

    uv run --extra sherlock --extra hf --frozen python \
        notebooks/run_dual_locus_figure.py all \
        --exp-a ENCSR342WAR --exp-b ENCSR083AMN \
        --region chr2:181680497-181680896 --reverse-complement \
        --motifs configs/figure1e_motifs.tsv \
        --tss 181680517:-:NEUROD1 \
        --out figures/preprint_v2/fig1e_figS2 --name fig1e

Motif TSV: tab-separated, ``#`` comments allowed, columns ``name``, ``start``,
``end`` in 1-based inclusive genomic coordinates (start <= end, regardless of
display orientation).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src" / "analysis"))

import figure_style as fs  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from tangermeme.plot import plot_logo  # noqa: E402

import notebooks.locus_viewer as lv  # noqa: E402

LOCAL_MODEL_DIR = REPO / "models" / "bpnet"
LOCAL_BIGWIG_DIR = REPO / "data" / "processed" / "bigwigs"
LOCAL_FASTA = REPO / "data" / "hg38.fa"
LOCAL_CONFIG = REPO / "configs" / "experiment_config.yaml"
LOCAL_MOTIF_DB = REPO / lv.DEFAULT_MOTIF_PATH

ROW_KINDS = ("observed", "predicted", "count", "profile")
ROW_NAMES = {
    "observed": "Observed (RPM)",
    "predicted": "Predicted (RPM)",
    "count": "Counts DeepLIFT",
    "profile": "Profile DeepLIFT",
}

# Layout, millimetres.
LABEL_COL_MM = 29.0  # left label column (biosample + track names)
TICK_COL_MM = 6.0  # y tick labels between label column and data
RIGHT_PAD_MM = 1.5
TOP_STRIP_MM = 8.0  # coordinates + TSS arrows
HEADER_MM = 3.6  # biosample header row above each block
ROW_MM = {"observed": 8.0, "predicted": 8.0, "count": 8.5, "profile": 8.5}
ROW_GAP_MM = 1.2  # keeps one row's top tick clear of the next row's 0
BLOCK_GAP_MM = 1.5
MOTIF_STRIP_MM = 6.5
TRACK_LW = 0.6
GRID_COLOR = "#d9d9d9"
TSS_COLOR = "#7f7f7f"


# ---------------------------------------------------------------- resources
def local_resources(exp_id: str, n_folds: int, work_dir: Path) -> dict:
    """Resources dict as `lv.setup_experiment` returns, from local files.

    Falls back to the Hugging Face path (`setup_experiment`) when any local
    model, BigWig or the genome is missing.
    """
    with open(LOCAL_CONFIG) as handle:
        config = yaml.safe_load(handle)["experiments"]
    if exp_id not in config:
        raise KeyError(f"{exp_id} is absent from {LOCAL_CONFIG}")
    cfg = config[exp_id]
    processed = cfg.get("processed", {})
    observed = {
        "plus": REPO / processed.get("pl_bigwig", "missing"),
        "minus": REPO / processed.get("mn_bigwig", "missing"),
    }
    models = [
        LOCAL_MODEL_DIR / exp_id / f"{exp_id}.fold{fold}.torch"
        for fold in range(n_folds)
    ]
    paths = [*observed.values(), *models, LOCAL_FASTA]
    if all(p.exists() for p in paths):
        return {
            "exp_id": exp_id,
            "config": cfg,
            "fasta": LOCAL_FASTA,
            "observed": observed,
            "model_paths": models,
        }
    missing = [str(p) for p in paths if not p.exists()]
    print(f"{exp_id}: local inputs missing ({missing[:3]}...); using Hugging Face")
    return lv.setup_experiment(exp_id, work_dir, n_folds)


def cache_path(out_dir: Path, exp_id: str, region: str) -> Path:
    tag = region.replace(":", "_").replace(",", "")
    return out_dir / "cache" / f"{exp_id}_{tag}.npz"


def compute_experiment(
    exp_id: str,
    region: str,
    out_dir: Path,
    n_folds: int,
    batch_size: int,
    device: str,
    reverse_complement: bool,
    seqlets: bool,
    seqlet_threshold: float,
    work_dir: Path,
) -> Path:
    """Run the fold ensemble + DeepLIFT for one experiment and cache raw arrays."""
    resources = local_resources(exp_id, n_folds, work_dir)
    _, _, _, _, X = lv.region_input(resources, region)
    _, logo_start, logo_end, logo_offsets = lv.logo_offsets_for_region(region)
    prediction = lv.ensemble_prediction(resources, X, n_folds, device)
    attributions = lv.deeplift_attributions(
        resources, X, logo_offsets, n_folds, batch_size, device
    )
    path = cache_path(out_dir, exp_id, region)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        prediction=prediction,
        profile=attributions["profile"],
        count=attributions["count"],
        X=lv.as_numpy(X),
        logo_start=logo_start,
        logo_end=logo_end,
        region=np.asarray(region),
        n_folds=n_folds,
    )
    if seqlets:
        motif_db = LOCAL_MOTIF_DB if LOCAL_MOTIF_DB.exists() else None
        calls = lv.call_and_annotate_seqlets(
            attributions,
            X,
            logo_offsets,
            motif_path=motif_db,
            reverse_complement=reverse_complement,
            threshold=seqlet_threshold,
        )
        frames = [frame for frame in calls.values() if not frame.empty]
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if not table.empty:
            # Display index -> 1-based genomic coordinates, start <= end.
            s, e = table["start"].astype(int), table["end"].astype(int)
            if reverse_complement:
                table["genomic_start"] = logo_end - e + 1
                table["genomic_end"] = logo_end - s
            else:
                table["genomic_start"] = logo_start + 1 + s
                table["genomic_end"] = logo_start + e
        table.to_csv(path.with_suffix(".seqlets.tsv"), sep="\t", index=False)
    print(f"Cached {path}")
    lv.free_device_memory()
    return path


def load_cache(path: Path) -> dict:
    data = np.load(path)
    return {
        "prediction": data["prediction"],
        "attributions": {"profile": data["profile"], "count": data["count"]},
        "logo_start": int(data["logo_start"]),
        "logo_end": int(data["logo_end"]),
    }


# ---------------------------------------------------------------- plotting
def nice_ceiling(value: float) -> float:
    """Smallest 1/2/2.5/5 x 10^k >= value, so the top tick is a round number."""
    if value <= 0:
        return 1.0
    exponent = math.floor(math.log10(value))
    for mantissa in (1, 2, 2.5, 5, 10):
        candidate = mantissa * 10**exponent
        if candidate >= value * (1 - 1e-9):
            return float(f"{candidate:.6g}")
    return 10.0 ** (exponent + 1)


def tick_label(value: float) -> str:
    """One rule for every row: '0', '20', '0.1', '0.002' (no trailing zeros)."""
    return "0" if value == 0 else f"{value:g}"


def read_motifs(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=["name", "start", "end"])
    table = pd.read_csv(path, sep="\t", comment="#")
    missing = {"name", "start", "end"} - set(table.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    if (table["end"] < table["start"]).any():
        raise ValueError(f"{path}: every motif needs start <= end (genomic)")
    return table


def parse_tss(specs: list[str]) -> list[dict]:
    """``POS:STRAND[:LABEL]`` -> dicts; STRAND is + or -."""
    result = []
    for spec in specs or []:
        parts = spec.split(":", 2)
        if len(parts) < 2 or parts[1] not in "+-":
            raise ValueError(f"--tss {spec!r}: expected POS:STRAND[:LABEL]")
        result.append(
            {
                "pos": int(parts[0].replace(",", "")),
                "strand": parts[1],
                "label": parts[2] if len(parts) == 3 else "",
            }
        )
    return result


def style_data_axis(ax, x_limits, ylim, negative_fraction, top_tick) -> None:
    ax.set_xlim(*x_limits)
    ax.set_ylim(-ylim * negative_fraction, ylim)
    ax.set_facecolor("none")
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(fs.AXIS_PT)
    ax.spines["left"].set_color(fs.COLORS["ink"])
    ax.set_xticks([])
    ax.set_yticks([0, top_tick])
    ax.set_yticklabels([tick_label(0), tick_label(top_tick)])
    ax.tick_params(axis="y", labelsize=fs.SMALL_PT, colors=fs.COLORS["ink"])
    ax.axhline(0, color=fs.COLORS["context"], linewidth=0.4, zorder=1)


def draw_logo(ax, matrix, logo_start, logo_end, reverse_complement) -> None:
    plot_logo(torch.tensor(matrix, dtype=torch.float32), ax=ax)
    lv.shift_logo_to_genomic_axis(ax, logo_start, logo_end, reverse_complement)


def plot_dual_locus_figure(
    run_a: dict,
    run_b: dict,
    resources_a: dict,
    resources_b: dict,
    region: str,
    reverse_complement: bool = False,
    motifs: pd.DataFrame | None = None,
    tss: list[dict] | None = None,
    track_value_clip: float | None = 200,
    track_negative_fraction: float = 0.25,
    logo_negative_fraction: float = 0.25,
    cpm_scale_a: float | None = None,
    cpm_scale_b: float | None = None,
    labels: tuple[str, str] | None = None,
    width_mm: float = fs.WIDTH_2COL_MM,
):
    """Draw the manuscript dual-locus figure; returns ``(fig, axes_dict)``.

    Shared y-scales follow the notebook: one uniform coverage limit across all
    four coverage rows (`paired_track_ylim`) and one per DeepLIFT head
    (`paired_logo_clip`), both rounded up to a 1/2/2.5/5 x 10^k number so the
    single top tick is round.
    """
    motifs = motifs if motifs is not None else read_motifs(None)
    tss = tss or []
    runs = {"a": run_a, "b": run_b}
    res = {"a": resources_a, "b": resources_b}
    scales = {"a": cpm_scale_a, "b": cpm_scale_b}
    tracks = {
        k: lv.clip_track_arrays(
            lv.track_arrays(
                runs[k]["prediction"], res[k], region, region,
                reverse_complement, scales[k],
            ),
            track_value_clip,
        )
        for k in runs
    }
    track_lim = lv.paired_track_ylim(tracks["a"], tracks["b"])["observed"] or 1.0
    logo_lim = lv.paired_logo_clip(
        run_a["attributions"], run_b["attributions"], cpm_scale_a, cpm_scale_b
    )
    limits = {
        "observed": nice_ceiling(track_lim),
        "predicted": nice_ceiling(track_lim),
        "count": nice_ceiling(logo_lim["count"] or 1.0),
        "profile": nice_ceiling(logo_lim["profile"] or 1.0),
    }
    x = tracks["a"]["x"]
    x_limits = (float(x[0]) - 0.5, float(x[-1]) + 0.5) if not reverse_complement else (
        float(x[0]) + 0.5, float(x[-1]) - 0.5)
    logo_start, logo_end = run_a["logo_start"], run_a["logo_end"]
    if labels is None:
        labels = tuple(
            res[k]["config"].get("biosample", res[k]["exp_id"]) for k in ("a", "b")
        )
    labels = [label[:1].upper() + label[1:] for label in labels]

    # Vertical layout (mm from the top).
    block_mm = HEADER_MM + sum(ROW_MM.values()) + ROW_GAP_MM * (len(ROW_KINDS) - 1)
    height_mm = TOP_STRIP_MM + 2 * block_mm + BLOCK_GAP_MM + MOTIF_STRIP_MM
    fig = plt.figure(figsize=fs.size(width_mm, height_mm))
    left = (LABEL_COL_MM + TICK_COL_MM) / width_mm
    right = 1 - RIGHT_PAD_MM / width_mm

    def ybox(top_mm, h_mm):
        return 1 - (top_mm + h_mm) / height_mm, h_mm / height_mm

    data_top_mm = TOP_STRIP_MM
    data_bottom_mm = height_mm - MOTIF_STRIP_MM
    # Background: shading + gridlines spanning every row and the motif strip.
    y0, h = ybox(data_top_mm, data_bottom_mm - data_top_mm + MOTIF_STRIP_MM * 0.62)
    bg = fig.add_axes([left, y0, right - left, h], zorder=0)
    bg.set_xlim(*x_limits)
    bg.set_ylim(0, 1)
    bg.axis("off")
    ticks = lv.shared_ticks((float(x[0]), float(x[-1])))
    for tick in ticks[1:-1]:
        bg.axvline(tick, color=GRID_COLOR, linewidth=0.4, zorder=0)
    for _, motif in motifs.iterrows():
        bg.axvspan(
            motif["start"] - 0.5, motif["end"] + 0.5,
            color=fs.COLORS["motif_shade"], linewidth=0, zorder=0,
        )

    axes = {}
    top_mm = TOP_STRIP_MM
    for which in ("a", "b"):
        # Biosample header in the label column, once per block.
        y_head, _ = ybox(top_mm, HEADER_MM)
        fig.text(
            1.0 / width_mm, y_head + 0.15 * HEADER_MM / height_mm, labels[which == "b"],
            fontsize=fs.TEXT_PT, fontweight="bold", ha="left", va="bottom",
            color=fs.COLORS["ink"],
        )
        top_mm += HEADER_MM
        for kind in ROW_KINDS:
            y_row, h_row = ybox(top_mm, ROW_MM[kind])
            ax = fig.add_axes([left, y_row, right - left, h_row], zorder=2)
            limit = limits[kind]
            if kind in ("observed", "predicted"):
                t = tracks[which]
                ax.plot(x, t[f"{kind}_minus"], color=fs.COLORS["antisense_line"],
                        linewidth=TRACK_LW, zorder=3, solid_joinstyle="round")
                ax.plot(x, t[f"{kind}_plus"], color=fs.COLORS["sense_line"],
                        linewidth=TRACK_LW, zorder=4, solid_joinstyle="round")
                negative_fraction = track_negative_fraction
            else:
                matrix = lv.oriented_logo_matrix(
                    runs[which]["attributions"][kind], reverse_complement
                )
                if kind == "count" and scales[which] is not None:
                    matrix = matrix * scales[which]
                draw_logo(ax, matrix, logo_start, logo_end, reverse_complement)
                negative_fraction = logo_negative_fraction
            style_data_axis(ax, x_limits, limit, negative_fraction, limit)
            fig.text(
                2.6 / width_mm, y_row + h_row * (negative_fraction / (1 + negative_fraction)
                                                + 1) / 2,
                ROW_NAMES[kind], fontsize=fs.SMALL_PT, ha="left", va="center",
                color=fs.COLORS["ink"],
            )
            axes[(which, kind)] = ax
            top_mm += ROW_MM[kind] + ROW_GAP_MM
        top_mm += BLOCK_GAP_MM - ROW_GAP_MM

    # TSS: dashed guide through all rows + bent arrow in the top strip.
    y_top, h_top = ybox(0, TOP_STRIP_MM)
    top_ax = fig.add_axes([left, y_top, right - left, h_top], zorder=3)
    top_ax.set_xlim(*x_limits)
    top_ax.set_ylim(0, 1)
    top_ax.axis("off")
    span = abs(x_limits[1] - x_limits[0])
    bg_height_mm = data_bottom_mm - data_top_mm + MOTIF_STRIP_MM * 0.62
    for site in tss:
        bg.axvline(site["pos"], color=TSS_COLOR, linewidth=0.5,
                   linestyle=(0, (2.5, 1.5)), zorder=1, ymax=1.0,
                   ymin=MOTIF_STRIP_MM * 0.62 / bg_height_mm)
        rightward = (site["strand"] == "+") != reverse_complement
        direction = 1 if rightward else -1
        # In data units: + direction is increasing x unless the axis is inverted.
        step = direction * span * 0.035 * (-1 if reverse_complement else 1)
        y_arm = 0.62
        top_ax.plot([site["pos"], site["pos"]], [0, y_arm], color=TSS_COLOR,
                    linewidth=0.5, linestyle=(0, (2.5, 1.5)))
        top_ax.annotate(
            "", xy=(site["pos"] + step, y_arm), xytext=(site["pos"], y_arm),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                            color=TSS_COLOR, linewidth=0.5, linestyle=(0, (2.5, 1.5)),
                            shrinkA=0, shrinkB=0),
        )
        if site["label"]:
            top_ax.text(site["pos"] - step * 0.12, y_arm, site["label"],
                        fontsize=fs.SMALL_PT, fontstyle="italic",
                        ha="right" if rightward else "left", va="center",
                        color=fs.COLORS["ink"])

    # Coordinates: region at left, interior tick positions above the rows.
    chrom = region.split(":", 1)[0]
    strand_note = " (reverse strand)" if reverse_complement else ""
    lo, hi = lv.parse_interval(region)[1:]
    fig.text(1.0 / width_mm, y_top + 0.05 * h_top,
             f"{chrom}:{lo + 1}-{hi}" + (f"\n{strand_note.strip()}" if strand_note else ""),
             fontsize=fs.SMALL_PT, ha="left", va="bottom", color=fs.COLORS["ink"],
             linespacing=1.15)
    tss_x = [site["pos"] for site in tss]
    for tick in ticks[1:-1]:
        if any(abs(tick - p) < span * 0.06 for p in tss_x):
            continue
        top_ax.text(tick, 0.05, f"{int(tick):,}", fontsize=fs.SMALL_PT, ha="center",
                    va="bottom", color=fs.COLORS["ink"])

    # Motif labels below the last row; staggered to a second line on overlap.
    strip = fig.add_axes(
        [left, 0, right - left, MOTIF_STRIP_MM / height_mm], zorder=3
    )
    strip.set_xlim(*x_limits)
    strip.set_ylim(0, 1)
    strip.axis("off")
    order = motifs.assign(mid=(motifs["start"] + motifs["end"]) / 2)
    order = order.sort_values("mid", ascending=not reverse_complement)
    renderer = fig.canvas.get_renderer()
    placed = []  # (x0, x1, line) in display pixels
    for _, motif in order.iterrows():
        text = strip.text(motif["mid"], 0.78, motif["name"], fontsize=fs.SMALL_PT,
                          ha="center", va="top", color=fs.COLORS["ink"])
        bb = text.get_window_extent(renderer)
        line = 0
        while any(line == ln and bb.x0 < x1 + 2 and bb.x1 > x0 - 2
                  for x0, x1, ln in placed):
            line += 1
        if line:
            text.set_y(0.78 - 0.42 * line)
        placed.append((bb.x0, bb.x1, line))
    return fig, axes


def plot_from_cache(args) -> list[Path]:
    work_dir = Path(args.work_dir)
    runs, resources, scales = [], [], []
    for exp_id in (args.exp_a, args.exp_b):
        runs.append(load_cache(cache_path(Path(args.out), exp_id, args.region)))
        resources.append(local_resources(exp_id, args.n_folds, work_dir))
        scales.append(lv.cpm_scale_for(exp_id))
    labels = (args.label_a, args.label_b) if args.label_a and args.label_b else None
    with plt.rc_context(fs.RC):
        fig, _ = plot_dual_locus_figure(
            runs[0], runs[1], resources[0], resources[1], args.region,
            reverse_complement=args.reverse_complement,
            motifs=read_motifs(Path(args.motifs) if args.motifs else None),
            tss=parse_tss(args.tss),
            track_value_clip=args.track_value_clip,
            track_negative_fraction=args.track_negative_fraction,
            logo_negative_fraction=args.logo_negative_fraction,
            cpm_scale_a=scales[0], cpm_scale_b=scales[1],
            labels=labels,
        )
        out = Path(args.out)
        paths = [out / f"{args.name}.pdf", out / f"{args.name}.png"]
        for path in paths:
            fig.savefig(path, dpi=600 if path.suffix == ".png" else None)
        plt.close(fig)
    for path in paths:
        print(f"Wrote {path}")
    return paths


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["compute", "plot", "all"])
    parser.add_argument("--exp-a", required=True)
    parser.add_argument("--exp-b", required=True)
    parser.add_argument("--region", required=True, help="chr:start-end, 1-based")
    parser.add_argument("--reverse-complement", action="store_true")
    parser.add_argument("--motifs", help="TSV with name/start/end (genomic, 1-based)")
    parser.add_argument("--tss", action="append", default=[],
                        help="POS:STRAND[:LABEL], repeatable")
    parser.add_argument("--label-a", help="Block label (default: biosample)")
    parser.add_argument("--label-b")
    parser.add_argument("--out", default="figures/preprint_v2/fig1e_figS2")
    parser.add_argument("--name", required=True, help="Output file stem")
    parser.add_argument("--track-value-clip", type=float, default=200)
    parser.add_argument("--track-negative-fraction", type=float, default=0.25)
    parser.add_argument("--logo-negative-fraction", type=float, default=0.25)
    parser.add_argument("--n-folds", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seqlets", action="store_true",
                        help="Also call/annotate seqlets (JASPAR) and write TSVs")
    parser.add_argument("--seqlet-threshold", type=float, default=0.05)
    parser.add_argument(
        "--work-dir",
        default=str(Path(lv.os.environ.get("SCRATCH", ".cache"))
                    / "procap_atlas_locus_viewer"),
        help="Hugging Face fallback download directory",
    )
    args = parser.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.step in ("compute", "all"):
        device = args.device or lv.best_device()
        print(f"Device: {device}")
        for exp_id in (args.exp_a, args.exp_b):
            compute_experiment(
                exp_id, args.region, Path(args.out), args.n_folds, args.batch_size,
                device, args.reverse_complement, args.seqlets, args.seqlet_threshold,
                Path(args.work_dir),
            )
    if args.step in ("plot", "all"):
        plot_from_cache(args)


if __name__ == "__main__":
    main()
