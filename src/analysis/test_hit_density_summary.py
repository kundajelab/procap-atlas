import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hit_density_summary as hds  # noqa: E402


def _write_dir(root: Path, exp: str, head: str, hits: pd.DataFrame, n_peaks: int) -> Path:
    d = root / f"{exp}_{head}" / "trimcoords-0.3_min6bp"
    d.mkdir(parents=True)
    hits.to_csv(d / "hits_linked_encode_v30.tsv.gz", sep="\t", index=False)
    pd.DataFrame({"peak_id": range(n_peaks)}).to_csv(d / "peaks_qc.tsv", sep="\t", index=False)
    return d


def test_merged_loci_merges_overlaps_per_chromosome():
    h = pd.DataFrame({"chr": ["chr1", "chr1", "chr1", "chr1", "chr2"],
                      "start": [0, 5, 20, 10, 5],
                      "end": [10, 12, 30, 15, 12]})
    # chr1: [0,10)+[5,12)+[10,15) -> one locus, [20,30) another; chr2 one. Touching ends don't merge.
    assert hds.merged_loci(h) == 3
    assert hds.merged_loci(h.iloc[:0]) == 0


def test_count_dir_filter_cascade(tmp_path):
    hits = pd.DataFrame({
        "chr": ["chr1"] * 6,
        "start": [0, 100, 200, 300, 400, 405],
        "end": [10, 110, 210, 310, 410, 415],
        "motif_name": ["pos_patterns.pattern_0", "pos_patterns.pattern_1", "neg_patterns.pattern_0",
                       "pos_patterns.pattern_2", "pos_patterns.pattern_3", "pos_patterns.pattern_4"],
        "compendium_motif_name": [None, "ProCap_TBP_0", "ProCap_KLF_0", "ProCap_TBP_0",
                                  "ProCap_ETV_0", "ProCap_ETV_0"],
        "compendium_label": [None, "TATA", "KLF-SP", "TATA", "ETV", "ETV"],
        "core_tier": [None, "high", None, None, None, None],
    })
    d = _write_dir(tmp_path, "ENCSR000AAA", "profile", hits, n_peaks=4)
    r = hds.count_dir(d)
    assert r == dict(experiment="ENCSR000AAA", head="profile", peaks=4, filtered=6, linked=5,
                     reportable=4, pos=3, pos_loci=2, pos_klf_sp=0, pos_etv=2)

    # Count head: no core_tier column, so every core-promoter hit is dropped from reportable.
    d = _write_dir(tmp_path, "ENCSR000AAA", "count", hits.drop(columns="core_tier"), n_peaks=4)
    r = hds.count_dir(d)
    assert (r["linked"], r["reportable"], r["pos"], r["pos_loci"]) == (5, 3, 2, 1)


def test_hit_dirs_skips_dropped_experiments(tmp_path):
    empty = pd.DataFrame(columns=["chr", "start", "end", "motif_name", "compendium_motif_name",
                                  "compendium_label"])
    _write_dir(tmp_path, "ENCSR000AAA", "count", empty, 1)
    _write_dir(tmp_path, "ENCSR973QQI", "count", empty, 1)
    assert [Path(d).parent.name for d in hds.hit_dirs(tmp_path)] == ["ENCSR000AAA_count"]
