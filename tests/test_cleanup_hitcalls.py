import gzip
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "bpnet" / "hitcall"))
import cleanup_hitcalls  # noqa: E402


def make_tree(root: Path) -> Path:
    run = root / "hitcalls" / "bpnet" / "ENCSRTEST_profile"
    hits = run / "trimcoords-ENCSRTEST_profile_trim_coords_min6bp"
    (hits / "report" / "motifs").mkdir(parents=True)
    (hits / "comparison" / "pre_filter").mkdir(parents=True)
    (hits / "hits.tsv").write_text("dup\n")
    (hits / "hits_unique.tsv").write_text("chr\tstart\nchr1\t5\n" * 1000)
    (hits / "hits.bed").write_text("chr1\t5\t15\tm\t0\t+\n" * 1000)
    (hits / "hits_filtered.tsv.gz").write_bytes(gzip.compress(b"keep\n"))
    for name in ("motif_report.tsv", "motif_occurrences.tsv", "seqlets.tsv", "report.html"):
        (hits / "report" / name).write_text(name)
    for i in range(5):
        (hits / "report" / "motifs" / f"m{i}.png").write_bytes(os.urandom(64))
        (hits / "comparison" / "pre_filter" / f"c{i}.svg").write_text(f"<svg>{i}</svg>")
    (run / "regions.npz").write_bytes(b"x")
    old = time.time() - 3 * 86400
    for p in [run, *run.rglob("*")]:
        os.utime(p, (old, old))
    return hits


@pytest.mark.skipif(shutil.which("bgzip") is None, reason="bgzip (htslib) not on PATH")
def test_execute_archive(tmp_path, monkeypatch):
    hits = make_tree(tmp_path)
    unique_text = (hits / "hits_unique.tsv").read_text()
    bed_text = (hits / "hits.bed").read_text()
    monkeypatch.setattr(cleanup_hitcalls, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cleanup_hitcalls, "HITCALLS_BPNET_DIR", tmp_path / "hitcalls" / "bpnet")
    monkeypatch.setattr(sys, "argv", ["cleanup_hitcalls.py", "--execute", "--archive-reports"])
    cleanup_hitcalls.main()

    assert not (hits / "hits.tsv").exists()
    assert gzip.decompress((hits / "hits_unique.tsv.gz").read_bytes()).decode() == unique_text
    assert not (hits / "hits_unique.tsv").exists()
    bed_gz = hits / "hits.bed.gz"
    assert gzip.decompress(bed_gz.read_bytes()).decode() == bed_text
    # bgzip, not plain gzip: BGZF blocks carry the 'BC' extra subfield.
    assert bed_gz.read_bytes()[12:14] == b"BC"
    assert (hits / "hits_filtered.tsv.gz").exists()
    assert (tmp_path / "hitcalls/bpnet/ENCSRTEST_profile/regions.npz").exists()

    assert sorted(p.name for p in (hits / "report").iterdir()) == sorted(cleanup_hitcalls.REPORT_KEEP_LOOSE)
    assert not (hits / "comparison").exists()
    listing = subprocess.run(["tar", "-tzf", str(hits / "report.tar.gz")], capture_output=True,
                             text=True, check=True).stdout.split()
    assert "report/motifs/m4.png" in listing and "report/report.html" in listing
    listing = subprocess.run(["tar", "-tzf", str(hits / "comparison.tar.gz")], capture_output=True,
                             text=True, check=True).stdout.split()
    assert "comparison/pre_filter/c0.svg" in listing

    # A second run finds nothing left to do.
    assert cleanup_hitcalls.find_archive_dirs(hits.parent) == []
    cleanup_hitcalls.main()


def test_archive_refuses_on_mismatch(tmp_path, monkeypatch):
    hits = make_tree(tmp_path)
    report = hits / "report"
    real_count = cleanup_hitcalls.count_entries
    monkeypatch.setattr(cleanup_hitcalls, "count_entries", lambda d: real_count(d) + 1)
    with pytest.raises(RuntimeError, match="entries in archive"):
        cleanup_hitcalls.archive_dir(report)
    assert (report / "motifs" / "m0.png").exists()  # nothing removed
