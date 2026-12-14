#!/usr/bin/env python3
"""Find and remove/compress the large, unneeded files that
call_hits_bpnet.py and the post-hoc filtering pipeline
(launch_post_hoc_pipeline.py) leave behind under hitcalls/bpnet/.

Three categories, in increasing order of judgment call:

1. Always-safe deletes -- nothing in this codebase reads these by name:
   - hits.tsv: Fi-NeMo's own "complete hit data with all instances" dump.
     hits_unique.tsv (deduplicated by chr/start/motif_name/strand) is the
     canonical file every downstream script actually reads; hits.tsv is
     pure duplicate bloat, generally larger than hits_unique.tsv itself.
   - hits_flank_filtered.tsv / hits_seqlet_filtered.tsv: output of
     filter_by_flank_consistency.py / filter_by_seqlet_importance.py,
     both rejected as null results while root-causing TATA/TA-Inr
     overcalling and since deleted from the codebase entirely -- nothing
     can write or (via HITS_FILE_STAGES) prefer these anymore, so any
     that still exist are pure leftovers from before that deletion.
   - regions.tmp.npz: call_hits_bpnet.py's atomic-write temp file for
     regions.npz, left behind only if a job died between writing it and
     renaming it into place. Only ever flagged if a valid regions.npz
     already sits next to it (otherwise it could be an in-progress write).

2. Compress in place: hits.bed with bgzip (tabix-indexable), hits_unique.tsv
   with gzip. Every reader resolves either form through
   compressed_io.resolve(), so the .gz files are found by the same logical
   names. Each output is written to a temp file and its decompressed
   sha256 checked against the original before the original is removed.

3. Opt-in only (--include-abandoned-trim-dirs): call-hits output sitting
   directly in hitcalls/bpnet/{exp}_{head}/ (hits*.tsv, hits.bed,
   peaks_qc.tsv, motif_data.tsv, motif_cwms.npy, parameters.json, report/,
   comparison/) when a sibling trim*-prefixed subdirectory also exists for
   the same experiment/head. That sibling means call_hits_bpnet.py was
   rerun with --cwm-trim-coords/--min-trim-len (the min-length floor added
   to fix over-trimming of short core-promoter motifs like Inr), which is
   what every current launcher (launch_post_hoc_pipeline.py, launch_link.py,
   ...) selects via --min-trim-len. The base-level files
   predate that switch. regions.npz/peaks.narrowPeak are NEVER included in
   this category even here -- they're trim-independent and reused by every
   trim configuration for that (experiment, head), including the current
   one (see call_hits_bpnet.py's own comment above its regions_npz cache
   check).

4. Opt-in only (--archive-reports): every report/ and comparison/ directory
   (Fi-NeMo report images, one set per motif: most of the tree's inodes) is
   packed into report.tar.gz / comparison.tar.gz beside it. The archive's
   entry count must match the directory and `tar --diff` must find no
   difference before anything is removed. report/motif_report.tsv,
   motif_occurrences.tsv and seqlets.tsv stay loose (consolidate_motif_reports.py
   and filter_low_confidence_hits.py read motif_report.tsv by path);
   comparison/ is removed (only report_bpnet.py writes it, nothing reads it).
   To look at a report: `tar -xzf report.tar.gz`.

Never touched, under any flag: regions.npz, peaks.narrowPeak,
hits_dedensified.tsv, hits_confidence_filtered.tsv, hits_filtered.tsv,
hits_linked*.tsv, and anything not matched by the categories above.

Defaults to a dry-run report (sizes per category, nothing modified).
Pass --execute to actually delete/compress category 1/2 files, and
additionally --include-abandoned-trim-dirs / --archive-reports for
categories 3 / 4. --min-age-hours (default 24) skips anything modified more
recently than that, as a guard against touching a still-running job's output.
--shard I/N processes every Nth experiment/head directory, for Slurm arrays.

Usage:
    python src/bpnet/hitcall/cleanup_hitcalls.py                     # dry-run report
    python src/bpnet/hitcall/cleanup_hitcalls.py --execute            # delete/compress categories 1-2
    python src/bpnet/hitcall/cleanup_hitcalls.py --execute --archive-reports --shard 0/16
    python src/bpnet/hitcall/cleanup_hitcalls.py --execute --include-abandoned-trim-dirs
    python src/bpnet/hitcall/cleanup_hitcalls.py --min-age-hours 48 --execute
"""

import argparse
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compressed_io  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
HITCALLS_BPNET_DIR = REPO_ROOT / "hitcalls" / "bpnet"

ALWAYS_SAFE_DELETE_NAMES = {
    "hits.tsv",
    "hits_flank_filtered.tsv",
    "hits_seqlet_filtered.tsv",
}
# Plain file name -> codec. Fi-NeMo writes both uncompressed; readers resolve
# either form (compressed_io.resolve).
COMPRESS_CODECS = {"hits.bed": "bgzip", "hits_unique.tsv": "gzip"}
ARCHIVE_DIR_NAMES = {"report", "comparison"}
# Read by path from report/ (consolidate_motif_reports.py,
# filter_low_confidence_hits.py), so kept loose next to report.tar.gz.
REPORT_KEEP_LOOSE = {"motif_report.tsv", "motif_occurrences.tsv", "seqlets.tsv"}
PROTECTED_BASE_DIR_NAMES = {"peaks.narrowPeak", "regions.npz", "regions.tmp.npz"}
NEVER_TOUCH_NAMES = {
    "hits_dedensified.tsv",
    "hits_confidence_filtered.tsv",
    "hits_filtered.tsv",
    "hits_linked.tsv",
} | PROTECTED_BASE_DIR_NAMES
# report/'s own output (finemo report: motif_report.tsv, per-motif CWM logos,
# report.html) and comparison/ never contain any ALWAYS_SAFE_DELETE_NAMES or
# COMPRESS_CODECS filename, so categories 1/2's walk skips them entirely
# rather than stat()-ing every logo file for zero possible matches -- one of
# these can hold 100+ files (one set of logos per motif), and on Sherlock's
# Lustre-backed scratch each stat() is a network round-trip.
SKIP_DIR_NAMES = {"report", "comparison"}


def logical_name(path):
    """`path.name` with any `.gz` stripped.

    The name sets below are keyed on logical names, so a compressed tree must
    still match them -- otherwise hits_unique.tsv.gz is not recognised as
    NEVER_TOUCH and hits.tsv.gz is not recognised as safe to delete, and
    cleanup silently changes behaviour the moment a tree is compressed.
    """
    return path.name[:-3] if path.name.endswith(".gz") else path.name


def human_bytes(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def is_old_enough(mtime, min_age_hours):
    return (time.time() - mtime) / 3600 >= min_age_hours


def walk_stat(root, skip_dir_names=frozenset()):
    """Yield (Path, os.stat_result) for every file under root, pruning any
    directory whose name is in skip_dir_names before descending into it.

    Replaces pathlib's Path.rglob("*"), which has no way to prune a subtree
    -- it always stats every entry, so a report/ directory full of per-motif
    CWM logos got walked in full just to find filenames that can never live
    there. Each file is stat()'d exactly once here and the result is reused
    by every caller, instead of the previous pattern of re-stat()-ing the
    same path once for the age check, once for the size total, and once more
    in the per-file print loop.
    """
    stack = [str(root)]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                if entry.name in skip_dir_names:
                    continue
                stack.append(entry.path)
            elif entry.is_file(follow_symlinks=False):
                yield Path(entry.path), entry.stat(follow_symlinks=False)


def find_stale_regions_tmp(exp_head_dir, min_age_hours):
    tmp_path = exp_head_dir / "regions.tmp.npz"
    regions_path = exp_head_dir / "regions.npz"
    if not tmp_path.exists():
        return None
    if not (regions_path.exists() and zipfile.is_zipfile(regions_path)):
        # No valid regions.npz yet -- this could be an in-progress write,
        # never touch it.
        return None
    st = tmp_path.stat()
    if not is_old_enough(st.st_mtime, min_age_hours):
        return None
    return tmp_path, st.st_size


def find_safe_and_compress(exp_head_dir, min_age_hours):
    """Categories 1 (always-safe deletes) and 2 (compress candidates) in one
    walk instead of two separate rglob("*") passes, skipping report/
    comparison entirely (see SKIP_DIR_NAMES). Returns
    ([(path, size)], [(path, size)]).
    """
    safe, compress = [], []
    for path, st in walk_stat(exp_head_dir, SKIP_DIR_NAMES):
        if not is_old_enough(st.st_mtime, min_age_hours):
            continue
        if logical_name(path) in ALWAYS_SAFE_DELETE_NAMES:
            safe.append((path, st.st_size))
        elif path.name in COMPRESS_CODECS:
            compress.append((path, st.st_size))

    stale_tmp = find_stale_regions_tmp(exp_head_dir, min_age_hours)
    if stale_tmp is not None:
        safe.append(stale_tmp)
    return safe, compress


def find_abandoned_trim_dirs(exp_head_dir, min_age_hours):
    """[(path, size)] sitting directly in exp_head_dir (not in a nested
    trim* subdirectory) when a sibling trim*-prefixed subdirectory exists,
    excluding the trim-independent regions.npz/peaks.narrowPeak cache. See
    module docstring for why the trim-sibling check matters: without it, a
    base-level report/ could be an experiment's *only* current result rather
    than one superseded by a trim-suffixed rerun.
    """
    has_trim_sibling = any(
        child.is_dir() and child.name.startswith("trim") for child in exp_head_dir.iterdir()
    )
    if not has_trim_sibling:
        return []
    found = []
    for path in exp_head_dir.iterdir():
        if path.is_dir() and path.name.startswith("trim"):
            continue
        if logical_name(path) in PROTECTED_BASE_DIR_NAMES:
            continue
        if path.is_file():
            st = path.stat()
            if is_old_enough(st.st_mtime, min_age_hours):
                found.append((path, st.st_size))
        elif path.is_dir():
            # report/, comparison/, or any other base-level directory --
            # age-gate on the directory's own mtime (crude but simple: a
            # directory only gets a newer mtime when a file is added or
            # removed from it directly, not on nested writes, but these
            # are only ever fully written once so that's fine here).
            dir_st = path.stat()
            if is_old_enough(dir_st.st_mtime, min_age_hours):
                found.extend((p, st.st_size) for p, st in walk_stat(path))

    return found


def sha256_stream(handle, chunk=16 << 20):
    h = hashlib.sha256()
    for block in iter(lambda: handle.read(chunk), b""):
        h.update(block)
    return h.hexdigest()


def compress_in_place(path, codec):
    """Compress `path` to `path.gz` (bgzip or gzip), verify, remove `path`.

    Returns the output path, or None (with a message) if `path.gz` already
    exists: then both forms are present and which is current is not ours to
    decide.
    """
    out = path.with_name(path.name + ".gz")
    if out.exists():
        print(f"  SKIP both forms exist: {path.relative_to(REPO_ROOT)}", flush=True)
        return None
    tmp = out.with_name(out.name + ".tmp")
    if codec == "bgzip":
        bgzip = compressed_io.bgzip_path()
        if bgzip is None:
            raise RuntimeError("bgzip not on PATH (htslib in environment.yml); "
                               "not falling back to gzip for a .bed.gz")
        with open(path, "rb") as src, open(tmp, "wb") as dst:
            subprocess.run([bgzip, "-c"], stdin=src, stdout=dst, check=True)
    else:
        with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
    with open(path, "rb") as a, gzip.open(tmp, "rb") as b:
        if sha256_stream(a) != sha256_stream(b):
            tmp.unlink()
            raise RuntimeError(f"decompressed {tmp} differs from {path}")
    st = path.stat()
    os.replace(tmp, out)
    os.utime(out, (st.st_atime, st.st_mtime))  # keep the age guard meaningful
    path.unlink()
    return out


def find_archive_dirs(exp_head_dir):
    """report/ and comparison/ directories under exp_head_dir (not descending
    into them) that still hold more than the files kept loose."""
    found, stack = [], [str(exp_head_dir)]
    while stack:
        current = stack.pop()
        for entry in os.scandir(current):
            if not entry.is_dir(follow_symlinks=False):
                continue
            if entry.name in ARCHIVE_DIR_NAMES:
                d = Path(entry.path)
                keep = REPORT_KEEP_LOOSE if d.name == "report" else set()
                if any(child.name not in keep for child in os.scandir(d)):
                    found.append(d)
            else:
                stack.append(entry.path)
    return sorted(found)


def count_entries(d):
    """Files, links and directories under d, counting d itself (as tar lists them)."""
    n = 1
    for _, dirs, files in os.walk(d):
        n += len(dirs) + len(files)
    return n


def archive_dir(d):
    """Pack d into d.tar.gz, verify, then remove what the archive holds.

    Verification: the archive lists as many entries as the directory has, and
    `tar --diff` (content, size, mode, mtime) reports nothing. A pre-existing
    d.tar.gz from an interrupted run is re-verified the same way before use.
    Returns (archive, entries, bytes).
    """
    out = d.with_name(d.name + ".tar.gz")
    parent, name = str(d.parent), d.name
    if not out.exists():
        tmp = out.with_name(out.name + ".tmp")
        subprocess.run(["tar", "-czf", str(tmp), "-C", parent, name], check=True)
        os.replace(tmp, out)
    n_fs = count_entries(d)
    listing = subprocess.run(["tar", "-tzf", str(out)], check=True,
                             capture_output=True, text=True).stdout.splitlines()
    if len(listing) != n_fs:
        raise RuntimeError(f"{out}: {len(listing)} entries in archive, {n_fs} on disk")
    diff = subprocess.run(["tar", "-dzf", str(out), "-C", parent],
                          capture_output=True, text=True)
    if diff.returncode != 0:
        raise RuntimeError(f"{out}: tar --diff failed: {(diff.stdout + diff.stderr)[:500]}")

    if d.name == "report":
        for child in os.scandir(d):
            if child.name in REPORT_KEEP_LOOSE and child.is_file(follow_symlinks=False):
                continue
            if child.is_dir(follow_symlinks=False):
                shutil.rmtree(child.path)
            else:
                os.unlink(child.path)
    else:
        shutil.rmtree(d)
    return out, n_fs, out.stat().st_size


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--execute", action="store_true",
        help="actually delete/compress category 1/2 files (default: dry-run report only)",
    )
    parser.add_argument(
        "--include-abandoned-trim-dirs", action="store_true",
        help=(
            "also delete category 3: base-level call-hits output superseded "
            "by a sibling trim*-prefixed subdirectory. Requires --execute to "
            "actually delete; without --execute, still reported."
        ),
    )
    parser.add_argument(
        "--min-age-hours", type=float, default=24.0,
        help="skip anything modified more recently than this many hours ago (default: 24)",
    )
    parser.add_argument(
        "--archive-reports", action="store_true",
        help="category 4: pack report/ and comparison/ into .tar.gz (verified) and remove the loose files",
    )
    parser.add_argument(
        "--shard", default="0/1", metavar="I/N",
        help="process only every Nth experiment/head directory starting at I (default 0/1: all)",
    )
    args = parser.parse_args()
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))

    if not HITCALLS_BPNET_DIR.exists():
        print(f"Error: {HITCALLS_BPNET_DIR} not found", file=sys.stderr)
        sys.exit(1)

    exp_head_dirs = sorted(d for d in HITCALLS_BPNET_DIR.iterdir() if d.is_dir())[shard_i::shard_n]

    always_safe, compress, abandoned, archive = [], [], [], []
    for exp_head_dir in exp_head_dirs:
        safe, comp = find_safe_and_compress(exp_head_dir, args.min_age_hours)
        always_safe.extend(safe)
        compress.extend(comp)
        abandoned.extend(find_abandoned_trim_dirs(exp_head_dir, args.min_age_hours))
        if args.archive_reports:
            archive.extend(find_archive_dirs(exp_head_dir))

    print(f"Scanned {len(exp_head_dirs)} experiment/head directories under {HITCALLS_BPNET_DIR}\n")

    print(f"[1] Always-safe deletes: {len(always_safe)} file(s), {human_bytes(sum(s for _, s in always_safe))}")
    for p, size in always_safe:
        print(f"      {p.relative_to(REPO_ROOT)}  ({human_bytes(size)})")

    print(f"\n[2] Compress candidates (hits.bed bgzip, hits_unique.tsv gzip): {len(compress)} file(s), {human_bytes(sum(s for _, s in compress))}")
    for p, size in compress:
        print(f"      {p.relative_to(REPO_ROOT)}  ({human_bytes(size)})")

    label = "included" if args.include_abandoned_trim_dirs else "reported only, use --include-abandoned-trim-dirs to act on these"
    print(f"\n[3] Abandoned no-min-trim-len files ({label}): {len(abandoned)} file(s), {human_bytes(sum(s for _, s in abandoned))}")
    for p, size in abandoned:
        print(f"      {p.relative_to(REPO_ROOT)}  ({human_bytes(size)})")

    if args.archive_reports:
        print(f"\n[4] report/ and comparison/ directories to archive: {len(archive)}")
        for d in archive:
            print(f"      {d.relative_to(REPO_ROOT)}")

    if not args.execute:
        print("\nDry-run only (pass --execute to actually delete/compress). Nothing was modified.")
        return

    for p, _ in always_safe:
        p.unlink()
    print(f"\nDeleted {len(always_safe)} always-safe file(s).", flush=True)

    n_done = 0
    for p, _ in compress:
        if compress_in_place(p, COMPRESS_CODECS[p.name]) is not None:
            n_done += 1
    print(f"Compressed {n_done} of {len(compress)} file(s).", flush=True)

    total_entries = 0
    for d in archive:
        out, entries, size = archive_dir(d)
        total_entries += entries
        print(f"  ARCHIVED\t{out.relative_to(REPO_ROOT)}\tentries={entries}\tbytes={size}", flush=True)
    if args.archive_reports:
        print(f"Archived {len(archive)} directories ({total_entries} entries).")

    if args.include_abandoned_trim_dirs:
        for p, _ in abandoned:
            if p.exists():
                p.unlink()
        # Clean up now-empty directories (report/, comparison/, ...) left
        # behind after their files were removed.
        for exp_head_dir in exp_head_dirs:
            for child in sorted(exp_head_dir.iterdir(), reverse=True):
                if child.is_dir() and not child.name.startswith("trim") and not any(child.rglob("*")):
                    child.rmdir()
        print(f"Deleted {len(abandoned)} abandoned no-min-trim-len file(s).")


if __name__ == "__main__":
    main()
