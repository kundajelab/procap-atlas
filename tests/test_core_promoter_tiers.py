"""tier_core_promoter_hits.py: model scoring, within-motif ranks and tiers."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "bpnet" / "hitcall"))

pl = pytest.importorskip("polars")
tier = pytest.importorskip("tier_core_promoter_hits")  # imports call_hits_bpnet (finemo, Linux only)

FEATURES = ["log_coef_global", "log_coef", "hit_similarity", "log_importance", "dist_centre"]


def config(tiers):
    model = dict(features=FEATURES, mean=[0.0] * 5, sd=[1.0] * 5, weights=[0.0, 1.0, 0, 0, 0, 0], tiers=tiers)
    return dict(clusters={"ProCap_TBP_0": "TATA"}, elements={"TATA": model})


def hits_table(n, motif="pos_patterns.pattern_1"):
    coef = np.arange(1, n + 1, dtype=float)
    return pl.DataFrame({
        "peak_id": [0] * n, "motif_name": [motif] * n, "start": [1000] * n, "end": [1010] * n,
        "hit_coefficient_global": coef, "hit_coefficient": coef, "hit_similarity": [0.9] * n,
        "hit_importance": [1.0] * n,
    })


def test_tier_of_takes_tightest_tier():
    out = tier.tier_of(np.array([0.01, 0.02, 0.03, 0.05, 0.3, 0.31]), {"high": 0.02, "mid": 0.05, "broad": 0.30})
    assert out.tolist() == ["high", "high", "mid", "mid", "broad", "none"]


def test_tier_of_probability_takes_tightest_floor():
    out = tier.tier_of_probability(np.array([0.1, 0.3, 0.49, 0.5, 0.9]), {"high": 0.5, "broad": 0.3})
    assert out.tolist() == ["none", "broad", "broad", "high", "high"]


def test_probability_tiers_ignore_rank():
    # every hit has the same probability: all one tier, whatever its rank
    hits = hits_table(100).with_columns(hit_coefficient_global=pl.lit(1.0))
    starts = pl.DataFrame({"peak_id": [0], "peak_region_start": [0]})
    cfg = config({"high": 0.5, "broad": 0.3})
    cfg["elements"]["TATA"]["tier_kind"] = "probability"
    out = tier.tier_hits(hits, starts, {"pos_patterns.pattern_1": "TATA"}, cfg)
    assert out["core_prob"].to_list() == pytest.approx([0.5] * 100)  # log(1 + eps) ~ 0 -> p = 0.5
    assert set(out["core_tier"].to_list()) == {"high"}


def test_tier_hits_ranks_within_motif_and_leaves_others_null():
    hits = pl.concat([hits_table(100), hits_table(10, "pos_patterns.pattern_2"), hits_table(5, "pos_patterns.pattern_9")])
    starts = pl.DataFrame({"peak_id": [0], "peak_region_start": [0]})
    out = tier.tier_hits(hits, starts, {"pos_patterns.pattern_1": "TATA", "pos_patterns.pattern_2": "TATA"},
                         config({"high": 0.02, "broad": 0.10}))
    assert out.height == hits.height
    assert out["motif_name"].to_list() == hits["motif_name"].to_list()  # row order kept
    p1 = out.filter(pl.col("motif_name") == "pos_patterns.pattern_1")
    # score = log coef_global, so the two largest coefficients are the top 2%
    assert sorted(p1.filter(pl.col("core_tier") == "high")["hit_coefficient_global"].to_list()) == [99.0, 100.0]
    assert p1.filter(pl.col("core_tier") != "none").height == 10
    assert out.filter(pl.col("motif_name") == "pos_patterns.pattern_2")["core_rank"].min() == pytest.approx(0.1)
    other = out.filter(pl.col("motif_name") == "pos_patterns.pattern_9")
    assert other["core_tier"].null_count() == other.height


def test_tier_hits_is_idempotent():
    hits = hits_table(50)
    starts = pl.DataFrame({"peak_id": [0], "peak_region_start": [0]})
    cfg = config({"high": 0.02})
    once = tier.tier_hits(hits, starts, {"pos_patterns.pattern_1": "TATA"}, cfg)
    twice = tier.tier_hits(once, starts, {"pos_patterns.pattern_1": "TATA"}, cfg)
    assert once.equals(twice)


def test_shipped_config_matches_requested_tiers():
    if not tier.CONFIG.exists():
        pytest.skip(f"{tier.CONFIG} not fitted (fit_core_promoter_tiers.py)")
    cfg = json.loads(tier.CONFIG.read_text())
    assert cfg["elements"]["TATA"]["tier_kind"] == "probability"
    assert cfg["elements"]["TATA"]["tiers"] == {"high": 0.5, "broad": 0.3}
    assert cfg["elements"]["TA-Inr"]["tier_kind"] == cfg["elements"]["CA-Inr"]["tier_kind"] == "rank"
    assert cfg["elements"]["TA-Inr"]["tiers"] == {"high": 0.02, "broad": 0.20}
    assert cfg["elements"]["CA-Inr"]["tiers"] == {"high": 0.02, "mid": 0.05, "broad": 0.30}
    assert "ProCap_NACC2_2" not in cfg["clusters"]
    for el in cfg["elements"].values():
        assert len(el["weights"]) == len(el["features"]) + 1
