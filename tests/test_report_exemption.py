"""report_bpnet.py's cwm_similarity exemption lookup."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "bpnet" / "hitcall"))

report_bpnet = pytest.importorskip("report_bpnet")  # needs finemo (Linux only)


def write_mapping(path, rows):
    header = "experiment\tlocal_motif_name\tcompendium_motif_name\n"
    path.write_text(header + "".join("\t".join(r) + "\n" for r in rows))
    return path


def test_exempt_local_motifs_filters_by_experiment_and_cluster(tmp_path):
    mapping = write_mapping(tmp_path / "map.tsv", [
        ("ENCSRAAA", "pos_patterns.pattern_12", "ProCap_TBP_0"),
        ("ENCSRAAA", "pos_patterns.pattern_0", "ProCap_KLF-SP_0"),
        ("ENCSRAAA", "pos_patterns.pattern_30", "ProCap_CPEB1-TBP_0"),
        ("ENCSRBBB", "pos_patterns.pattern_8", "ProCap_TBP_0"),
    ])
    assert report_bpnet.exempt_local_motifs(mapping, "ENCSRAAA", ["ProCap_TBP_0"]) == {
        "pos_patterns.pattern_12"
    }
    assert report_bpnet.exempt_local_motifs(
        mapping, "ENCSRAAA", ["ProCap_TBP_0", "ProCap_CPEB1-TBP_0"]
    ) == {"pos_patterns.pattern_12", "pos_patterns.pattern_30"}
    assert report_bpnet.exempt_local_motifs(mapping, "ENCSRCCC", ["ProCap_TBP_0"]) == set()


def test_default_mapping_covers_tata_that_fails_the_cutoff():
    path = Path(report_bpnet.EXEMPT_MAPPING_TEMPLATE.format(head="profile"))
    if not path.exists():
        pytest.skip(f"{path} not built (src/bpnet/motifcompendium/build_encode_mapping.py)")
    # TATA motifs whose 0.41 cwm_similarity (0.78-0.80) fell at or below 0.8
    for experiment, motif in [
        ("ENCSR008TSD", "pos_patterns.pattern_8"),
        ("ENCSR074XOP", "pos_patterns.pattern_12"),
        ("ENCSR636RVF", "pos_patterns.pattern_10"),
        ("ENCSR062QYF", "pos_patterns.pattern_9"),
    ]:
        assert motif in report_bpnet.exempt_local_motifs(
            path, experiment, report_bpnet.DEFAULT_EXEMPT_CLUSTERS
        )


def test_default_exemption_covers_core_promoter_clusters():
    assert set(report_bpnet.DEFAULT_EXEMPT_CLUSTERS) == {
        "ProCap_TBP_0", "ProCap_PRDM14_0", "ProCap_NACC2_0", "ProCap_SRY_0", "ProCap_NACC2_2",
    }


def test_default_mapping_covers_ta_inr_that_fails_the_cutoff():
    path = Path(report_bpnet.EXEMPT_MAPPING_TEMPLATE.format(head="profile"))
    if not path.exists():
        pytest.skip(f"{path} not built (src/bpnet/motifcompendium/build_encode_mapping.py)")
    # TA-Inr motifs that the 0.8 cutoff dropped in the new-version pilot runs
    for experiment, motif in [("ENCSR074XOP", "pos_patterns.pattern_30"), ("ENCSR008TSD", "pos_patterns.pattern_23")]:
        assert motif in report_bpnet.exempt_local_motifs(path, experiment, report_bpnet.DEFAULT_EXEMPT_CLUSTERS)
