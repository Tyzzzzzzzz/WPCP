# Benchmark Construction

WPCP benchmark data is organized around raw labeled exon arrays and derived postchunk training datasets.

## Chaisson

The Chaisson benchmark is the expert-labelled evaluation set used by ECOLE (Chaisson et al., 2019;
Mandiracioglu et al., 2024). Its arrays were built by ECOLE and are used as distributed.

- **Donors.** 8 donors, split 4/4 as in ECOLE's evaluation: fine-tuning NA19238, NA19239, HG00731 and
  HG00512; test HG00513, HG00732, HG00733 and NA19240.
- **Labels.** Each target row carries `<DEL>`, `<DUP>` or `<NO-CALL>` from the expert calls of Chaisson et
  al. (2019).
- **Targets.** ECOLE's GRCh38 target file `hglft_genome_64dc_dcbaa0.bed`, the same file as the HGSVC3 copy
  (sha256 in the HGSVC3 inputs below).
- **Alignments for the baselines.** `configs/chaisson_grch38_exome_crams.tsv` lists the IGSR GRCh38 exome
  CRAMs of the 8 donors, used only by ExomeDepth and CNVkit ([baseline_callers.md](baseline_callers.md)).
  Six donors are also HGSVC3 donors (HG00513, HG00731, HG00732, NA19238, NA19239, NA19240); HG00512 and
  HG00733 are fetched only for the baselines.

Files:

```text
$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy/<S>_labeled_data.npy   # 4 fine-tuning donors
$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy/<S>_labeled_data.npy       # 4 test donors
$WPCP_DATA_ROOT/reference/chaisson/hglft_genome_64dc_dcbaa0.bed          # target file
$WPCP_DATA_ROOT/reference/chaisson/Groundtruth_<S>.csv                   # ground-truth calls per donor
```

Each array row is:

```text
[sample, chromosome, start, end, read_depth_sequence, label]
```

The fine-tuning split is converted into postchunk class folders for training. The held-out test split remains as raw per-sample arrays for prediction and coordinate-aware metric computation.

## HGSVC3 (GRCh38)

HGSVC3 is built from public sources, entirely on GRCh38, with exactly the convention ECOLE used to build
the Chaisson benchmark: same alignment set, target file, depth tool and labelling code. Both benchmarks
are therefore made the same way.

### Inputs

| Input | Source | Size / rows |
|---|---|---|
| Exome alignments, 32 donors | IGSR 1000 Genomes GRCh38 exome realignment (`*.alt_bwamem_GRCh38DH.20150826.<POP>.exome.cram` + `.crai`); file names, sizes and md5s in `configs/hgsvc3_grch38_exome_crams.tsv` | 142.1 GB of CRAM (BAM about 2×) |
| Reference | `GRCh38_full_analysis_set_plus_decoy_hla.fa` (+ `.fai`, `.dict`) from the IGSR `technical/reference/GRCh38_reference_genome/` folder | 3.26 GB |
| Targets | ECOLE's `hglft_genome_64dc_dcbaa0.bed` (the 1000G exome target list on GRCh38), sha256 `73e643d33cf123a62b8c9d0905b85f583825936656a9afe1ca022e1d8f94c93e` | 193,241 rows; 414 intervals appear more than once (851 rows), kept as in Chaisson |
| Calls | `variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz` (IGSR HGSVC3 release) | 176,231 records, 65 samples |
| Donors | `configs/hgsvc3_samples.txt`: 32 donors = 25 training (also the baseline reference panel) + 7 test | — |

### Convention (released Chaisson arrays)

A9's NA19239 chr22 check exposed a discrepancy between the vendored ECOLE script and the
released arrays. Sambamba 0.6.6 emits zero-based POS; the upstream script's `POS - 1` moves
coverage one base left. Indexing by POS directly, selecting half-open BED targets, and saving
inclusive covered endpoints reproduced all 4,098 released chr22 rows in a diagnostic probe.
The exact historical producer of the released arrays remains unknown. Stage 2 follows the
observed array format; the vendored upstream script remains unchanged. This corrects the
earlier A1 instruction to copy the upstream arithmetic literally. Other donors/chromosomes
still require the planned validation; this chr22 result alone is not a full-build approval.

- Depth: `sambamba depth base -L hglft_genome_64dc_dcbaa0.bed <bam>`, sambamba 0.6.6, default settings.
  Bases with zero coverage are not reported.
- Chromosomes are processed in `np.unique` order of the target file (string sort: chr1, chr10, …, chrX,
  chrY). A chromosome without any depth line is skipped, so its rows are absent.
- Per chromosome, `maps = np.full(max(POS) + 1, inf)` and `maps[POS] = COV`.
- Per target, in file order: `seq = maps[bed_start:bed_end]` (half-open BED selection). Save the
  first and last covered positions as **inclusive** start/end, and remove inf values. A target
  without any covered base keeps its original BED coordinates and gets an empty array.
  `num_trimmed` counts actual covered-boundary clipping, not the conversion of an exclusive
  BED end into an inclusive saved end; internal gaps alone do not count as trimming.
- Label: the first call (file order) on the same chromosome with `call_start <= end` and
  `call_end >= start` (trimmed coordinates, boundaries included); none → `<NO-CALL>`. `<INV>` → row
  dropped; `<INS>` → `<DUP>`.
- Stage 1 rules: DEL end = POS + |SVLEN|; INS → `<DUP>` with end = POS + 1; a donor carries a
  call if any allele is "1".

### Steps

Stage 0 runs in the `hgsvc3_build` environment; every Python step runs in `wpcp`
(see [environments.md](environments.md)). Alignments go under `$WPCP_ALIGN_ROOT` (not released); data
outputs go under `$WPCP_DATA_ROOT/reference/hgsvc3/grch38/`.

1. **Download** — `scripts/preprocess/hgsvc3/stage0_download_alignments.sh`: CRAM + CRAI per donor into
   `$ALIGN_ROOT/cram/` (md5-checked, 3 tries, resumable; `DRY_RUN=1` prints the URLs), and the reference
   into `$ALIGN_ROOT/reference/` (sha256 recorded, `samtools faidx` check). Log: `download_log.tsv`.
   `scripts/preprocess/hgsvc3/make_alignment_manifest.py` writes the manifest from the IGSR index for
   any sample list.
2. **BAM** — `stage0_cram_to_bam.sh`: `samtools view -b -T <ref>` + `samtools index` into
   `$ALIGN_ROOT/bam/<S>.exome.bam` (samtools 1.21); `bam_check.tsv` records `samtools quickcheck` and equal
   `idxstats` read totals for CRAM and BAM. The same BAMs serve the baseline callers.
3. **Depth** — `stage0_depth_sambamba.sh`: ECOLE's command, gzip-compressed, into
   `read_depths/<S>.exome.bam.txt.gz`; stops unless sambamba is 0.6.6. Log: `depth_log.tsv`.
4. **Stage 1** — `stage1_vcf_to_per_sample_cnv_csv.py --samples configs/hgsvc3_samples.txt`: per-donor
   call CSVs.
5. **Stage 2** — `stage2_label_targets_ecole.py`: ECOLE's labelling rules with the released-array coordinate correction, writing
   `Raw_Data/<S>_labeled_data.npy` plus `summary.csv`, `overlap_cases.csv` and `run_summary.txt`.
6. **Chaisson check** — `compare_with_chaisson_arrays.py`: the six donors in both benchmarks (HG00513,
   HG00731, HG00732, NA19238, NA19239, NA19240) must have depth rows equal to ECOLE's Chaisson arrays
   (`frac_equal ≥ 0.999`).
7. **Split** — `scripts/preprocess/make_split_folders.py` builds
   `finetune/hgsvc3_grch38/raw_labeled_npy` (25 donors) and `test/hgsvc3_grch38/raw_labeled_npy` (7 donors).
8. **Training folders** — the WPCP cache (`postchunk_3x30_1000_rawstats`) is built from the finetune split by
   `scripts/preprocess/postchunk/preprocess_raw_data_postchunk.py`. Stage 4
   (`stage4_split_preprocess_hgsvc3.py`) builds the front-padded ECOLE-format class folders
   `Finetune_ecole_frontpad/` and `Test_ecole_frontpad/`, used only for ECOLE fine-tuning.

The exact commands are in `docs/reproduction_commands.md`.
