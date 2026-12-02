"""HGSVC3 GRCh38 build from source, released-array convention (synthetic data only)."""
from __future__ import annotations

import csv
import gzip
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_utils import REPO_ROOT, load_module_from_path

HG = REPO_ROOT / "scripts" / "preprocess" / "hgsvc3"


def _mod(name: str, path: Path):
    return load_module_from_path(path, name)


def stage2():
    return _mod("hg_stage2_ecole", HG / "stage2_label_targets_ecole.py")


# -----------------------------------------------------------------------------
# Independent sparse reference: select raw zero-based positions within each BED
# interval, without constructing or slicing the dense map used by production.
# -----------------------------------------------------------------------------
def released_array_reference(depth_file, gt_file, target_list_path, sample_name):
    targets = pd.read_csv(target_list_path, sep="\t", header=None).values
    depth = pd.read_csv(depth_file, sep="\t").values
    calls = pd.read_csv(gt_file, header=None, dtype={0: str}).values
    rows = []
    for chrom in sorted(set(targets[:, 0])):
        chrom_depth = {int(r[1]): float(r[2]) for r in depth if r[0] == chrom}
        if not chrom_depth:
            continue
        for _, bed_start, bed_end in targets[targets[:, 0] == chrom]:
            positions = sorted(p for p in chrom_depth if bed_start <= p < bed_end)
            start, end = (positions[0], positions[-1]) if positions else (bed_start, bed_end)
            values = np.array([chrom_depth[p] for p in positions], dtype=np.float64)
            label = next((r[3] for r in calls if r[0] == chrom[3:]
                          and int(r[1]) <= end and int(r[2]) >= start), "<NO-CALL>")
            if label == "<INV>":
                continue
            rows.append([sample_name, chrom, start, end, values, "<DUP>" if label == "<INS>" else label])
    out = np.empty((len(rows), 6), dtype=object)
    for i, row in enumerate(rows):
        out[i, :] = row
    return out


# -----------------------------------------------------------------------------
# Synthetic inputs
# -----------------------------------------------------------------------------
TARGETS = [
    ("chr1", 100, 120),   # gaps inside (POS 105, 106 missing); DEL call
    ("chr1", 200, 220),   # no covered base -> empty array
    ("chr1", 300, 340),   # covered only POS 310..329 -> stored [310, 329]; call touching 310 exactly
    ("chr1", 400, 420),   # two identical targets
    ("chr1", 400, 420),
    ("chr2", 50, 80),     # INS -> DUP
    ("chr2", 150, 170),   # INV -> dropped
    ("chr10", 10, 30),    # two calls, first (DUP) wins; DEL+DUP conflict
    ("chr10", 100, 140),  # covered only POS 120..129 -> stored [120, 129]; call only on the untrimmed flank
    ("chr3", 100, 200),   # chromosome with targets but no depth lines -> skipped
]

# ECOLE's call format: chr without 'chr', start, end, label; file order matters (first wins)
CALLS = [
    ("1", 105, 110, "<DEL>"),
    ("1", 290, 310, "<DUP>"),
    ("1", 405, 406, "<DEL>"),
    ("2", 60, 61, "<INS>"),
    ("2", 160, 165, "<INV>"),
    ("10", 12, 14, "<DUP>"),
    ("10", 20, 25, "<DEL>"),
    ("10", 102, 115, "<DEL>"),
]


def covered_positions():
    pos = {"chr1": [], "chr2": [], "chr10": []}
    pos["chr1"] += [p for p in range(100, 120) if p not in (105, 106)]
    pos["chr1"] += list(range(310, 330))
    pos["chr1"] += list(range(400, 420))
    pos["chr2"] += list(range(50, 80)) + list(range(150, 170))
    pos["chr10"] += list(range(10, 30)) + list(range(120, 130))
    return pos


def write_inputs(folder: Path, sample: str = "S1", gz: bool = False):
    folder.mkdir(parents=True, exist_ok=True)
    targets = folder / "targets.bed"
    targets.write_text("\n".join(f"{c}\t{s}\t{e}" for c, s, e in TARGETS))  # no final newline, like hglft

    rng = np.random.default_rng(0)
    lines = ["REF\tPOS\tCOV\tA\tC\tG\tT\tDEL\tREFSKIP\tSAMPLE"]
    for chrom in ("chr1", "chr10", "chr2"):  # sambamba writes in BAM header order; any order works
        for p in covered_positions()[chrom]:
            cov = int(rng.integers(1, 200))
            lines.append(f"{chrom}\t{p}\t{cov}\t{cov}\t0\t0\t0\t0\t0\t{sample}")
    depth_dir = folder / "depth"
    depth_dir.mkdir(exist_ok=True)
    text = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(depth_dir / f"{sample}.exome.bam.txt.gz", "wt") as handle:
            handle.write(text)
    else:
        (depth_dir / f"{sample}.exome.bam.txt").write_text(text)

    ecole_calls = folder / "ecole_calls"
    ecole_calls.mkdir(exist_ok=True)
    (ecole_calls / f"{sample}.csv").write_text("\n".join(f"{c},{s},{e},{l}" for c, s, e, l in CALLS) + "\n")

    stage1_calls = folder / "stage1_calls"
    stage1_calls.mkdir(exist_ok=True)
    (stage1_calls / f"{sample}.csv").write_text(
        "chromosome,exonstart,exonend,projected_cnv\n" + "\n".join(f"chr{c},{s},{e},{l}" for c, s, e, l in CALLS) + "\n"
    )
    (folder / "samples.txt").write_text(f"# test\n{sample}\n")
    return targets, depth_dir, ecole_calls, stage1_calls


def run_stage2(folder: Path, calls_dir: Path, depth_dir: Path, calls_format: str, out_name: str):
    out = folder / out_name
    stage2().main([
        "--depth_dir", str(depth_dir), "--calls_dir", str(calls_dir), "--targets", str(folder / "targets.bed"),
        "--samples", str(folder / "samples.txt"), "--out_dir", str(out), "--expected_samples", "1",
        "--calls_format", calls_format,
    ])
    return out


def assert_same_arrays(a: np.ndarray, b: np.ndarray):
    assert a.shape == b.shape
    for ra, rb in zip(a, b):
        assert ra[0] == rb[0] and ra[1] == rb[1]
        assert int(ra[2]) == int(rb[2]) and int(ra[3]) == int(rb[3])
        assert np.asarray(ra[4]).dtype == np.float64 and np.asarray(rb[4]).dtype == np.float64
        assert np.array_equal(ra[4], rb[4])
        assert ra[5] == rb[5]


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("bed,depth,coordinates,values", [
    ((100, 105), [(99, 9), (100, 81), (101, 78), (102, 79), (103, 80), (104, 82), (105, 90)], (100, 104), [81, 78, 79, 80, 82]),
    ((100, 105), [(100, 81), (102, 79), (104, 82)], (100, 104), [81, 79, 82]),
    ((100, 105), [(101, 78), (103, 80)], (101, 103), [78, 80]),
    ((100, 105), [(104, 82)], (104, 104), [82]),
    ((0, 1), [(0, 7)], (0, 0), [7]),
    ((100, 105), [(99, 9)], (100, 105), []),
    ((100, 105), [(105, 90)], (100, 105), []),
], ids=["both_bed_boundaries", "internal_gaps", "trim_both_ends", "last_position_only",
        "chromosome_position_zero", "empty_before_depth", "exclude_bed_end"])
def test_zero_based_depth_and_inclusive_saved_end(tmp_path, bed, depth, coordinates, values):
    # Explicit expected values: subtracting POS-1 must fail these cases. In
    # particular, a five-base BED interval retains its first and last bases.
    depth_file, calls = tmp_path / "depth.txt", tmp_path / "calls.csv"
    depth_file.write_text("REF\tPOS\tCOV\n" + "".join(f"chr22\t{p}\t{v}\n" for p, v in depth))
    calls.write_text("chromosome,exonstart,exonend,projected_cnv\n")
    built, _, _ = stage2().label_sample("S1", np.array([["chr22", *bed]], dtype=object), depth_file, calls)
    assert built.shape == (1, 6)
    assert tuple(built[0, 2:4]) == coordinates
    np.testing.assert_array_equal(built[0, 4], np.asarray(values, dtype=np.float64))
    assert built[0, 5] == "<NO-CALL>"


def test_inclusive_covered_boundaries_control_call_overlap(tmp_path):
    depth_file, calls = tmp_path / "depth.txt", tmp_path / "calls.csv"
    depth_file.write_text("REF\tPOS\tCOV\nchr22\t101\t7\nchr22\t103\t9\n")
    targets = np.array([["chr22", 100, 105]], dtype=object)
    for start, end, expected in [(100, 100, "<NO-CALL>"), (101, 101, "<DEL>"),
                                 (103, 103, "<DEL>"), (104, 104, "<NO-CALL>")]:
        calls.write_text(f"chromosome,exonstart,exonend,projected_cnv\nchr22,{start},{end},<DEL>\n")
        built, _, _ = stage2().label_sample("S1", targets, depth_file, calls)
        assert tuple(built[0, 2:4]) == (101, 103)
        assert built[0, 5] == expected


def test_1_stage2_equals_sparse_released_array_reference(tmp_path):
    targets, depth_dir, ecole_calls, _ = write_inputs(tmp_path)
    reference = released_array_reference(depth_dir / "S1.exome.bam.txt", ecole_calls / "S1.csv", targets, "S1")
    out = run_stage2(tmp_path, ecole_calls, depth_dir, "ecole", "out_ecole")
    built = np.load(out / "S1_labeled_data.npy", allow_pickle=True)
    assert_same_arrays(built, reference)
    assert all(type(r[2]) is int and type(r[3]) is int for r in built)

    # sanity on the convention itself
    rows = [(r[1], r[2], r[3], len(r[4]), r[5]) for r in built]
    assert [r[0] for r in rows] == ["chr1"] * 5 + ["chr10"] * 2 + ["chr2"]  # np.unique string order, chr3 absent
    assert rows[0] == ("chr1", 100, 119, 18, "<DEL>")      # gaps removed, not trimmed
    assert rows[1] == ("chr1", 200, 220, 0, "<NO-CALL>")   # empty array keeps BED coordinates
    assert rows[2] == ("chr1", 310, 329, 20, "<DUP>")      # trimmed; call end == trimmed start labels
    assert rows[3] == rows[4] == ("chr1", 400, 419, 20, "<DEL>")
    assert rows[5] == ("chr10", 10, 29, 20, "<DUP>")       # first call wins
    assert rows[6] == ("chr10", 120, 129, 10, "<NO-CALL>") # flank-only call does not label
    assert rows[7] == ("chr2", 50, 79, 30, "<DUP>")        # INS -> DUP; INV row dropped


def test_2_stage1_call_format_gives_identical_output(tmp_path):
    _, depth_dir, ecole_calls, stage1_calls = write_inputs(tmp_path)
    a = np.load(run_stage2(tmp_path, ecole_calls, depth_dir, "ecole", "a") / "S1_labeled_data.npy", allow_pickle=True)
    b = np.load(run_stage2(tmp_path, stage1_calls, depth_dir, "stage1", "b") / "S1_labeled_data.npy", allow_pickle=True)
    assert_same_arrays(a, b)


def test_3_audit_outputs(tmp_path):
    _, depth_dir, _, stage1_calls = write_inputs(tmp_path)
    out = run_stage2(tmp_path, stage1_calls, depth_dir, "stage1", "out")
    summary = pd.read_csv(out / "summary.csv", keep_default_na=False).iloc[0].to_dict()
    assert summary == {
        "sample": "S1", "rows": 8, "num_del": 3, "num_dup": 3, "num_nocall": 2, "num_empty": 1,
        "num_trimmed": 2, "num_conflict": 1, "dropped_inv": 1, "chromosomes_skipped": "chr3",
    }
    cases = pd.read_csv(out / "overlap_cases.csv")
    assert list(cases.columns) == stage2().OVERLAP_COLUMNS
    assert len(cases) == 7  # T1, T3, T4, T5, chr10 T8, chr2 T6, dropped INV row
    conflict = cases[(cases.chromosome == "chr10") & (cases.exonstart == 10)].iloc[0]
    assert conflict.assigned_label == "<DUP>" and conflict.overlap_event_count == 2
    assert conflict.overlap_labels == "<DUP>|<DEL>" and conflict.num_overlap_del == 1 and conflict.num_overlap_dup == 1
    assert (conflict.first_event_chromosome, conflict.first_event_start, conflict.first_event_end, conflict.first_event_label) == ("chr10", 12, 14, "<DUP>")
    inv = cases[cases.first_event_label == "<INV>"].iloc[0]
    assert inv.assigned_label == "dropped:<INV>"
    run_summary = (out / "run_summary.txt").read_text()
    assert "total_rows=8" in run_summary and "total_conflict=1" in run_summary and "total_empty=1" in run_summary
    assert f"targets_sha256={hashlib.sha256((tmp_path / 'targets.bed').read_bytes()).hexdigest()}" in run_summary
    assert "git_commit=" in run_summary and "sambamba_version=" in run_summary


def test_4_gzip_depth_gives_identical_output(tmp_path):
    _, depth_txt, _, calls = write_inputs(tmp_path / "plain")
    _, depth_gz, _, calls_gz = write_inputs(tmp_path / "gz", gz=True)
    a = np.load(run_stage2(tmp_path / "plain", calls, depth_txt, "stage1", "o") / "S1_labeled_data.npy", allow_pickle=True)
    b = np.load(run_stage2(tmp_path / "gz", calls_gz, depth_gz, "stage1", "o") / "S1_labeled_data.npy", allow_pickle=True)
    assert_same_arrays(a, b)


def test_5_compare_with_chaisson_arrays(tmp_path):
    cmp_mod = _mod("hg_compare", HG / "compare_with_chaisson_arrays.py")
    _, depth_dir, _, calls = write_inputs(tmp_path)
    built = run_stage2(tmp_path, calls, depth_dir, "stage1", "new")
    chaisson = tmp_path / "chaisson"
    chaisson.mkdir()
    shutil.copy(built / "S1_labeled_data.npy", chaisson / "S1_labeled_data.npy")
    out_csv = tmp_path / "cmp.csv"

    assert cmp_mod.main(["--new_dir", str(built), "--chaisson_dir", str(chaisson), "--samples", "S1", "--out_csv", str(out_csv)]) == 0
    row = pd.read_csv(out_csv).iloc[0]
    assert row.frac_equal == 1.0 and row.coord_matched == 8 and row.depth_equal == 8
    assert row.chaisson_empty == 1 and row.new_empty == 1 and row.new_only == 0 and row.chaisson_only == 0

    # duplicate intervals: the two chr1:400-419 rows must both match (multiset)
    data = np.load(chaisson / "S1_labeled_data.npy", allow_pickle=True)
    assert sum(1 for r in data if (r[1], r[2], r[3]) == ("chr1", 400, 419)) == 2

    # one changed depth value on chr1 -> below threshold
    data[0, 4] = data[0, 4].copy()
    data[0, 4][0] += 1
    np.save(chaisson / "S1_labeled_data.npy", data)
    assert cmp_mod.main(["--new_dir", str(built), "--chaisson_dir", str(chaisson), "--samples", "S1", "--out_csv", str(out_csv)]) == 1
    assert pd.read_csv(out_csv).iloc[0].depth_equal == 7

    # --chromosomes chr2 ignores rows on other chromosomes
    assert cmp_mod.main(["--new_dir", str(built), "--chaisson_dir", str(chaisson), "--samples", "S1",
                         "--out_csv", str(out_csv), "--chromosomes", "chr2"]) == 0
    row = pd.read_csv(out_csv).iloc[0]
    assert row.chaisson_rows == 1 and row.frac_equal == 1.0


def test_6_manifest_builder(tmp_path):
    mod = _mod("hg_manifest", HG / "make_alignment_manifest.py")
    prefix = "ftp:/ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/data"
    rows = [("HG00096", "GBR"), ("NA19239", "YRI"), ("HG00513", "CHS")]
    lines = ["##FileDate=20150826", "##Project=1000 Genomes", "#CRAM\tCRAM_MD5\tCRAI\tCRAI_MD5\tBAS\tBAS_MD5"]
    for s, pop in rows:
        f = f"{s}.alt_bwamem_GRCh38DH.20150826.{pop}.exome.cram"
        lines.append(f"{prefix}/{pop}/{s}/exome_alignment/{f}\tmd5{s}\t{prefix}/{pop}/{s}/exome_alignment/{f}.crai\tcmd5{s}\tx.bas\tbmd5")
    index = tmp_path / "index.txt"
    index.write_text("\n".join(lines) + "\n")
    (tmp_path / "samples.txt").write_text("NA19239\nHG00096\n")
    (tmp_path / "test.txt").write_text("NA19239\n")
    out = tmp_path / "manifest.tsv"
    assert mod.main(["--index", str(index), "--samples", str(tmp_path / "samples.txt"), "--test_samples", str(tmp_path / "test.txt"), "--out", str(out)]) == 0
    assert out.read_text().splitlines() == [
        "sample\tpopulation\tsplit\tcram_file\tsize_GB\tcram_md5\tcrai_md5",
        "NA19239\tYRI\ttest\tNA19239.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram\t\tmd5NA19239\tcmd5NA19239",
        "HG00096\tGBR\tfinetune\tHG00096.alt_bwamem_GRCh38DH.20150826.GBR.exome.cram\t\tmd5HG00096\tcmd5HG00096",
    ]
    # same columns as the shipped manifest
    shipped_header = (REPO_ROOT / "configs" / "hgsvc3_grch38_exome_crams.tsv").read_text().splitlines()[0]
    assert out.read_text().splitlines()[0] == shipped_header
    (tmp_path / "bad.txt").write_text("HG00096\nNOTASAMPLE\n")
    with pytest.raises(SystemExit) as exc:
        mod.main(["--index", str(index), "--samples", str(tmp_path / "bad.txt"), "--out", str(out)])
    assert "NOTASAMPLE" in str(exc.value)


def _tiny_vcf(path: Path):
    header = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3",
    ]
    records = [
        "chr1\t1000\tdel1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;SVLEN=-500\tGT\t0|1\t0|0\t1|1",
        "chr1\t5000\tins1\tN\t<INS>\t.\tPASS\tSVTYPE=INS;SVLEN=300\tGT\t1|0\t1|.\t0|0",
        "chr2\t200\tinv1\tN\t<INV>\t.\tPASS\tSVTYPE=INV;SVLEN=100\tGT\t1|1\t1|1\t1|1",
        "chrX\t300\tdel2\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;SVLEN=-50\tGT\t.|1\t0|0\t0|1",
    ]
    path.write_text("\n".join(header + records) + "\n")


def test_7_stage1_samples_option(tmp_path):
    mod = _mod("hg_stage1", HG / "stage1_vcf_to_per_sample_cnv_csv.py")
    vcf = tmp_path / "calls.vcf"
    _tiny_vcf(vcf)
    (tmp_path / "samples.txt").write_text("# two donors\nS3\nS1\n")
    out = tmp_path / "out"
    mod.convert(mod.build_parser().parse_args(["--vcf", str(vcf), "--samples", str(tmp_path / "samples.txt"), "--out_dir", str(out)]))
    assert (out / "matched_samples.txt").read_text() == "S1\nS3\n"  # VCF column order
    assert not (out / "S2.csv").exists()
    assert (out / "S1.csv").read_text().splitlines() == [
        "chromosome,exonstart,exonend,projected_cnv", "chr1,1000,1500,<DEL>", "chr1,5000,5001,<DUP>", "chrX,300,350,<DEL>",
    ]
    assert (out / "S3.csv").read_text().splitlines() == ["chromosome,exonstart,exonend,projected_cnv", "chr1,1000,1500,<DEL>", "chrX,300,350,<DEL>"]
    assert (out / "summary.csv").read_text().splitlines() == ["sample,num_del,num_dup,total", "S1,2,1,3", "S3,2,0,2"]

    (tmp_path / "bad.txt").write_text("S1\nS9\n")
    with pytest.raises(RuntimeError, match="S9"):
        mod.convert(mod.build_parser().parse_args(["--vcf", str(vcf), "--samples", str(tmp_path / "bad.txt"), "--out_dir", str(tmp_path / "c")]))
    with pytest.raises(SystemExit):  # --samples is required
        mod.build_parser().parse_args(["--vcf", str(vcf)])


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_8_download_script(tmp_path):
    script = HG / "stage0_download_alignments.sh"
    src = tmp_path / "remote"
    src.mkdir()
    rows = [("HG00096", "GBR"), ("NA19239", "YRI")]
    manifest_lines = ["# test manifest", "sample\tpopulation\tsplit\tcram_file\tsize_GB\tcram_md5\tcrai_md5"]
    for s, pop in rows:
        cram = src / f"{s}.alt_bwamem_GRCh38DH.20150826.{pop}.exome.cram"
        cram.write_bytes(os.urandom(256))
        crai = Path(str(cram) + ".crai")
        crai.write_bytes(os.urandom(64))
        manifest_lines.append(f"{s}\t{pop}\tfinetune\t{cram.name}\t0.01\t{_md5(cram)}\t{_md5(crai)}")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("\n".join(manifest_lines) + "\n")

    env = dict(os.environ, MANIFEST=str(manifest), ALIGN_ROOT=str(tmp_path / "align"), DRY_RUN="1",
               BASE_URL="https://example.org/data", REF_URL="https://example.org/ref")
    res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines() == [
        "https://example.org/data/GBR/HG00096/exome_alignment/HG00096.alt_bwamem_GRCh38DH.20150826.GBR.exome.cram",
        "https://example.org/data/GBR/HG00096/exome_alignment/HG00096.alt_bwamem_GRCh38DH.20150826.GBR.exome.cram.crai",
        "https://example.org/data/YRI/NA19239/exome_alignment/NA19239.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram",
        "https://example.org/data/YRI/NA19239/exome_alignment/NA19239.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram.crai",
        "https://example.org/ref/GRCh38_full_analysis_set_plus_decoy_hla.fa",
        "https://example.org/ref/GRCh38_full_analysis_set_plus_decoy_hla.fa.fai",
        "https://example.org/ref/GRCh38_full_analysis_set_plus_decoy_hla.dict",
    ]
    assert not (tmp_path / "align").exists()

    # DOWNLOADER stub: copies the local file named like the URL's basename and counts calls
    stub = tmp_path / "stub.sh"
    counts = tmp_path / "calls.txt"
    stub.write_text(f'#!/usr/bin/env bash\necho "$(basename "$2")" >> "{counts}"\ncp "{src}/$(basename "$2")" "$1"\n')
    env.update(DRY_RUN="0", SKIP_REFERENCE="1", JOBS="1", DOWNLOADER=f"bash {stub}")
    res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    log = pd.read_csv(tmp_path / "align" / "cram" / "download_log.tsv", sep="\t")
    assert list(log.columns) == ["sample", "file", "bytes", "md5_expected", "md5_ok", "date"]
    assert (log.md5_ok == "yes").sum() == 4

    # second run: files present with the right md5 are skipped (no new downloader calls)
    n_calls = len(counts.read_text().splitlines())
    assert subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True).returncode == 0
    assert len(counts.read_text().splitlines()) == n_calls

    # wrong md5 for one CRAM: retried 3 times, then the script fails and names the sample
    bad = manifest.read_text().replace(_md5(src / "NA19239.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram"), "0" * 32)
    manifest.write_text(bad)
    shutil.rmtree(tmp_path / "align")
    counts.write_text("")
    res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert res.returncode == 1
    assert "NA19239" in res.stderr
    calls = counts.read_text().splitlines()
    assert calls.count("NA19239.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram") == 3
    assert not (tmp_path / "align" / "cram" / "NA19239.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram").exists()


def test_9_split_helper(tmp_path):
    mod = _mod("split_helper", REPO_ROOT / "scripts" / "preprocess" / "make_split_folders.py")
    raw = tmp_path / "raw"
    raw.mkdir()
    for s in ("A", "B", "C"):
        np.save(raw / f"{s}_labeled_data.npy", np.array([s]))
    (tmp_path / "list.txt").write_text("# keep two\nA\nC\n")
    for mode in ("symlink", "copy"):
        out = tmp_path / f"out_{mode}"
        assert mod.main(["--raw_dir", str(raw), "--samples", str(tmp_path / "list.txt"), "--out_dir", str(out), "--mode", mode]) == 0
        names = sorted(p.name for p in out.iterdir())
        assert names == ["A_labeled_data.npy", "C_labeled_data.npy", "split_manifest.txt"]
        assert (out / "A_labeled_data.npy").is_symlink() == (mode == "symlink")
        manifest = (out / "split_manifest.txt").read_text()
        assert f"mode={mode}" in manifest and "samples_sha256=" in manifest and "source_dir=" in manifest
    # existing non-empty folder needs --force
    with pytest.raises(SystemExit):
        mod.main(["--raw_dir", str(raw), "--samples", str(tmp_path / "list.txt"), "--out_dir", str(tmp_path / "out_copy")])
    assert mod.main(["--raw_dir", str(raw), "--samples", str(tmp_path / "list.txt"), "--out_dir", str(tmp_path / "out_copy"), "--force"]) == 0
    (tmp_path / "missing.txt").write_text("A\nZ\n")
    with pytest.raises(SystemExit, match="Z"):
        mod.main(["--raw_dir", str(raw), "--samples", str(tmp_path / "missing.txt"), "--out_dir", str(tmp_path / "out3")])


# -----------------------------------------------------------------------------
# Extra (review): run the stage-0 shell scripts end to end with stub tools on PATH
# -----------------------------------------------------------------------------
def _stub(bin_dir: Path, name: str, body: str):
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)


def _stub_env(tmp_path: Path, **extra):
    bin_dir = tmp_path / "bin"
    log = tmp_path / "tool_calls.log"
    _stub(bin_dir, "samtools", f'''echo "samtools $*" >> "{log}"
case "$1" in
  --version) printf 'samtools 1.21\\nUsing htslib 1.21\\nHTSlib compilation details:\\n    Features: build=configure libcurl=yes\\n' ;;
  faidx) printf '>chr1:1000000-1000100\\nACGTACGT\\n' ;;
  view) out=""; while [[ $# -gt 0 ]]; do [[ "$1" == "-o" ]] && out="$2"; shift; done; echo BAM > "$out" ;;
  index) echo BAI > "$2.bai" ;;
  quickcheck) [[ -s "$2" ]] ;;
  idxstats) last="${{@: -1}}"; shift
            if [[ "$last" == *.cram ]]; then
              [[ $# -eq 3 && "$1" == "--input-fmt-option" && "$2" == "reference=$REF" ]] || {{ echo "unsupported idxstats reference arguments" >&2; exit 1; }}
            else
              [[ $# -eq 1 ]] || exit 1
            fi
            printf 'chr1\\t1000\\t40\\t2\\nchr2\\t900\\t30\\t0\\n*\\t0\\t0\\t8\\n' ;;
esac
''')
    _stub(bin_dir, "sambamba", f'''echo "sambamba $*" >> "{log}"
if [[ "$1" == "--version" ]]; then echo "sambamba 0.6.6"; exit 0; fi
if [[ "$1" == "depth" ]]; then printf 'REF\\tPOS\\tCOV\\tA\\tC\\tG\\tT\\tDEL\\tREFSKIP\\tSAMPLE\\n'; for i in $(seq 1 50); do printf 'chr1\\t%d\\t30\\t30\\t0\\t0\\t0\\t0\\t0\\tS\\n' "$i"; done; fi
''')
    return dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", **extra), log


def test_10_download_reference_with_stub_tools(tmp_path):
    script = HG / "stage0_download_alignments.sh"
    remote = tmp_path / "remote"
    remote.mkdir()
    for name in ("GRCh38_full_analysis_set_plus_decoy_hla.fa", "GRCh38_full_analysis_set_plus_decoy_hla.fa.fai",
                 "GRCh38_full_analysis_set_plus_decoy_hla.dict"):
        (remote / name).write_text(f"content of {name}\n")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("sample\tpopulation\tsplit\tcram_file\tsize_GB\tcram_md5\tcrai_md5\n")  # no CRAMs: reference only
    calls = tmp_path / "dl_calls.txt"
    stub = tmp_path / "dl.sh"
    stub.write_text(f'#!/usr/bin/env bash\necho "$(basename "$2")" >> "{calls}"\ncp "{remote}/$(basename "$2")" "$1"\n')
    env, _ = _stub_env(tmp_path, MANIFEST=str(manifest), ALIGN_ROOT=str(tmp_path / "align"), DOWNLOADER=f"bash {stub}", JOBS="1")
    res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    ref = tmp_path / "align" / "reference"
    sha = (ref / "GRCh38_full_analysis_set_plus_decoy_hla.fa.sha256").read_text().split()[0]
    assert sha == hashlib.sha256((remote / "GRCh38_full_analysis_set_plus_decoy_hla.fa").read_bytes()).hexdigest()
    assert len(calls.read_text().splitlines()) == 3
    # second run: verified reference is skipped
    assert subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True).returncode == 0
    assert len(calls.read_text().splitlines()) == 3
    # a damaged .fa (its sha256 differs from the recorded one) is fetched again
    (ref / "GRCh38_full_analysis_set_plus_decoy_hla.fa").write_text("partial")
    assert subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True).returncode == 0
    assert len(calls.read_text().splitlines()) == 6


def test_11_cram_to_bam_and_depth_with_stub_tools(tmp_path):
    align = tmp_path / "align"
    (align / "cram").mkdir(parents=True)
    (align / "reference").mkdir(parents=True)
    (align / "reference" / "ref.fa").write_text(">chr1\nACGT\n")
    manifest = tmp_path / "manifest.tsv"
    lines = ["sample\tpopulation\tsplit\tcram_file\tsize_GB\tcram_md5\tcrai_md5"]
    for s in ("S1", "S2"):
        cram = f"{s}.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram"
        (align / "cram" / cram).write_text("CRAM")
        lines.append(f"{s}\tYRI\tfinetune\t{cram}\t1\tx\ty")
    manifest.write_text("\n".join(lines) + "\n")
    env, log = _stub_env(tmp_path, MANIFEST=str(manifest), ALIGN_ROOT=str(align), REF=str(align / "reference" / "ref.fa"), JOBS="1")
    res = subprocess.run(["bash", str(HG / "stage0_cram_to_bam.sh")], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    check = pd.read_csv(align / "bam" / "bam_check.tsv", sep="\t")
    assert list(check.columns) == ["sample", "cram_reads", "bam_reads", "equal", "bam_GB"]
    assert list(check["sample"]) == ["S1", "S2"] and (check.equal == "yes").all() and (check.cram_reads == 80).all()
    assert (align / "bam" / "S1.exome.bam.bai").is_file()
    assert "view -b -@ 8 -T" in log.read_text()
    # passing BAMs are skipped on a second run
    n_views = log.read_text().count("samtools view")
    assert subprocess.run(["bash", str(HG / "stage0_cram_to_bam.sh")], env=env, capture_output=True, text=True).returncode == 0
    assert log.read_text().count("samtools view") == n_views

    (tmp_path / "samples.txt").write_text("# donors\nS1\nS2\n")
    (tmp_path / "targets.bed").write_text("chr1\t0\t50\n")
    denv = dict(env, SAMPLES=str(tmp_path / "samples.txt"), BAM_DIR=str(align / "bam"), TARGETS=str(tmp_path / "targets.bed"),
                DEPTH_DIR=str(tmp_path / "depth"), MIN_LINES="10")
    res = subprocess.run(["bash", str(HG / "stage0_depth_sambamba.sh")], env=denv, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    log_df = pd.read_csv(tmp_path / "depth" / "depth_log.tsv", sep="\t")
    assert list(log_df.columns) == ["sample", "lines", "sambamba_version", "date"]
    assert set(log_df["sample"]) == {"S1", "S2"} and (log_df.lines == 51).all() and (log_df.sambamba_version == "sambamba 0.6.6").all()
    with gzip.open(tmp_path / "depth" / "S1.exome.bam.txt.gz", "rt") as handle:
        assert handle.readline().startswith("REF\tPOS\tCOV")
    # the default line threshold rejects this tiny file; a wrong sambamba version stops the script
    assert subprocess.run(["bash", str(HG / "stage0_depth_sambamba.sh")], env=dict(denv, DEPTH_DIR=str(tmp_path / "d2"), MIN_LINES="1000000"),
                          capture_output=True, text=True).returncode != 0
    _stub(tmp_path / "bin", "sambamba", 'echo "sambamba 0.8.2"\n')
    res = subprocess.run(["bash", str(HG / "stage0_depth_sambamba.sh")], env=dict(denv, DEPTH_DIR=str(tmp_path / "d3")), capture_output=True, text=True)
    assert res.returncode != 0 and "0.6.6 required" in res.stderr


def test_12_stage1_expected_matched_default(tmp_path):
    """--expected_matched defaults to the number of listed samples (e.g. a one-donor build)."""
    mod = _mod("hg_stage1_b", HG / "stage1_vcf_to_per_sample_cnv_csv.py")
    vcf = tmp_path / "calls.vcf"
    _tiny_vcf(vcf)
    (tmp_path / "one.txt").write_text("S3\n")
    mod.convert(mod.build_parser().parse_args(["--vcf", str(vcf), "--samples", str(tmp_path / "one.txt"), "--out_dir", str(tmp_path / "o")]))
    assert (tmp_path / "o" / "S3.csv").is_file()
    with pytest.raises(RuntimeError, match="Expected 2 matched samples, found 1"):
        mod.convert(mod.build_parser().parse_args(["--vcf", str(vcf), "--samples", str(tmp_path / "one.txt"),
                                                   "--out_dir", str(tmp_path / "p"), "--expected_matched", "2"]))


def test_13_stage0_workers_exit_0_without_sample(tmp_path):
    """GNU xargs runs the worker once even on empty input; a worker without a sample must do nothing."""
    for name in ("stage0_download_alignments.sh", "stage0_cram_to_bam.sh", "stage0_depth_sambamba.sh"):
        res = subprocess.run(["bash", str(HG / name), "__worker"], capture_output=True, text=True, cwd=str(tmp_path))
        assert res.returncode == 0, f"{name}: {res.stderr}"


def test_14_bam_check_collects_all_manifests(tmp_path):
    align = tmp_path / "align"
    (align / "cram").mkdir(parents=True)
    (align / "reference").mkdir(parents=True)
    (align / "reference" / "ref.fa").write_text(">chr1\nACGT\n")
    env, _ = _stub_env(tmp_path, ALIGN_ROOT=str(align), REF=str(align / "reference" / "ref.fa"), JOBS="1")
    # quickcheck fails for S2, so S2 fails in the first manifest
    stub = (tmp_path / "bin" / "samtools").read_text().replace(
        '  quickcheck) [[ -s "$2" ]] ;;', '  quickcheck) [[ -s "$2" && "$2" != *S2.exome.bam ]] ;;')
    (tmp_path / "bin" / "samtools").write_text(stub)

    def manifest(name, samples):
        lines = ["sample\tpopulation\tsplit\tcram_file\tsize_GB\tcram_md5\tcrai_md5"]
        for s in samples:
            cram = f"{s}.alt_bwamem_GRCh38DH.20150826.YRI.exome.cram"
            (align / "cram" / cram).write_text("CRAM")
            lines.append(f"{s}\tYRI\tfinetune\t{cram}\t1\tx\ty")
        path = tmp_path / name
        path.write_text("\n".join(lines) + "\n")
        return path

    first = subprocess.run(["bash", str(HG / "stage0_cram_to_bam.sh")], env=dict(env, MANIFEST=str(manifest("m1.tsv", ["S1", "S2"]))),
                           capture_output=True, text=True)
    assert first.returncode == 1 and "S2" in first.stderr
    second = subprocess.run(["bash", str(HG / "stage0_cram_to_bam.sh")], env=dict(env, MANIFEST=str(manifest("m2.tsv", ["S1", "S3"]))),
                            capture_output=True, text=True)
    assert second.returncode == 0, second.stdout + second.stderr  # S2's failure belongs to the first manifest
    check = pd.read_csv(align / "bam" / "bam_check.tsv", sep="\t")
    assert list(check["sample"]) == ["S1", "S2", "S3"]
    assert list(check["equal"]) == ["yes", "no (quickcheck failed)", "yes"]


def test_15_compare_normalises_chromosome_names(tmp_path):
    cmp_mod = _mod("hg_compare_chr", HG / "compare_with_chaisson_arrays.py")
    _, depth_dir, _, calls = write_inputs(tmp_path)
    built = run_stage2(tmp_path, calls, depth_dir, "stage1", "new")  # chr-prefixed names
    data = np.load(built / "S1_labeled_data.npy", allow_pickle=True)
    bare = data.copy()
    bare[:, 1] = [str(c)[3:] for c in data[:, 1]]
    chaisson = tmp_path / "chaisson_bare"
    chaisson.mkdir()
    np.save(chaisson / "S1_labeled_data.npy", bare)
    out_csv = tmp_path / "cmp.csv"
    assert cmp_mod.main(["--new_dir", str(built), "--chaisson_dir", str(chaisson), "--samples", "S1", "--out_csv", str(out_csv)]) == 0
    row = pd.read_csv(out_csv).iloc[0]
    assert row.frac_equal == 1.0 and row.coord_matched == 8
    assert (row.chaisson_chr_style, row.new_chr_style) == ("bare", "chr")
    # --chromosomes accepts either form
    assert cmp_mod.main(["--new_dir", str(built), "--chaisson_dir", str(chaisson), "--samples", "S1", "--out_csv", str(out_csv),
                         "--chromosomes", "2"]) == 0
    assert pd.read_csv(out_csv).iloc[0].chaisson_rows == 1
    mixed = bare.copy()
    mixed[0, 1] = "chr" + str(mixed[0, 1])
    np.save(chaisson / "S1_labeled_data.npy", mixed)
    assert cmp_mod.main(["--new_dir", str(built), "--chaisson_dir", str(chaisson), "--samples", "S1", "--out_csv", str(out_csv)]) == 0
    assert pd.read_csv(out_csv).iloc[0].chaisson_chr_style == "mixed"


def test_16_chaisson_manifest():
    def rows(path):
        lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
        header = lines[0].split("\t")
        return lines[0], {r.split("\t")[0]: dict(zip(header, r.split("\t"))) for r in lines[1:]}
    c_header, chaisson = rows(REPO_ROOT / "configs" / "chaisson_grch38_exome_crams.tsv")
    h_header, hgsvc3 = rows(REPO_ROOT / "configs" / "hgsvc3_grch38_exome_crams.tsv")
    assert c_header == h_header
    assert len(chaisson) == 8
    assert all(len(r[k]) == 32 and all(ch in "0123456789abcdef" for ch in r[k]) for r in chaisson.values() for k in ("cram_md5", "crai_md5"))
    assert {s for s, r in chaisson.items() if r["split"] == "finetune"} == {"NA19238", "NA19239", "HG00731", "HG00512"}
    assert {s for s, r in chaisson.items() if r["split"] == "test"} == {"HG00513", "HG00732", "HG00733", "NA19240"}
    shared = set(chaisson) & set(hgsvc3)
    assert shared == {"HG00513", "HG00731", "HG00732", "NA19238", "NA19239", "NA19240"}
    for s in shared:
        assert all(chaisson[s][k] == hgsvc3[s][k] for k in ("cram_file", "size_GB", "cram_md5", "crai_md5")), s


def test_17_download_dry_run_chaisson_manifest(tmp_path):
    env = dict(os.environ, ALIGN_ROOT=str(tmp_path / "align"), DRY_RUN="1", SKIP_REFERENCE="1",
               MANIFEST=str(REPO_ROOT / "configs" / "chaisson_grch38_exome_crams.tsv"))
    res = subprocess.run(["bash", str(HG / "stage0_download_alignments.sh")], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    urls = res.stdout.split()
    assert len(urls) == 16 and all(u.startswith("https://ftp.1000genomes.ebi.ac.uk/") for u in urls)



def test_18_idxstats_errors_fail_bam_validation(tmp_path):
    """A failed read-count command cannot make two zero counts look equal."""
    align = tmp_path / "align"
    (align / "cram").mkdir(parents=True)
    (align / "reference").mkdir()
    ref = align / "reference" / "ref.fa"
    ref.write_text(">chr1\nACGT\n")
    (align / "cram" / "S1.exome.cram").write_text("CRAM")
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("sample\tpopulation\tsplit\tcram_file\tsize_GB\tcram_md5\tcrai_md5\n"
                        "S1\tTST\tfinetune\tS1.exome.cram\t1\tx\ty\n")
    env, _ = _stub_env(tmp_path, ALIGN_ROOT=str(align), REF=str(ref), MANIFEST=str(manifest), JOBS="1")
    tool = tmp_path / "bin" / "samtools"
    body = tool.read_text()
    assert "  idxstats) " in body
    tool.write_text(body.replace("  idxstats) ", "  idxstats) exit 42 ;;\n  unused_idxstats) ", 1))
    result = subprocess.run(["bash", str(HG / "stage0_cram_to_bam.sh")], env=env, capture_output=True, text=True)
    assert result.returncode != 0, result.stdout + result.stderr
    table = align / "bam" / "bam_check.tsv"
    if table.exists():
        assert "\tyes\t" not in table.read_text()
