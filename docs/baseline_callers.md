# Conventional Baseline Callers

This workflow runs ExomeDepth and CNVkit as conventional WES CNV callers and converts their native genomic interval calls into the same exon-level prediction format used by WPCP and ECOLE.

The WPCP data archive includes precomputed ExomeDepth and CNVkit outputs under `$WPCP_DATA_ROOT/baselines/`. Rerunning the native callers from scratch additionally requires indexed 1000 Genomes WES BAMs and a GRCh38 reference FASTA prepared separately. BAMs, CRAMs, reference FASTA files, and heavy caller intermediates are not part of the Git repository or data archive.

## Inputs per benchmark

- **HGSVC3.** The IGSR GRCh38 exome alignments of the 32 donors (`configs/hgsvc3_grch38_exome_crams.tsv`),
  converted to BAM by `scripts/preprocess/hgsvc3/stage0_cram_to_bam.sh` (`BASELINE_BAM_DIR=$WPCP_ALIGN_ROOT/bam`,
  files `<S>.exome.bam`), the reference `GRCh38_full_analysis_set_plus_decoy_hla.fa`, and ECOLE's GRCh38 target
  file `$WPCP_DATA_ROOT/reference/hgsvc3/grch38/hglft_genome_64dc_dcbaa0.bed`. The reference panel is
  `$WPCP_DATA_ROOT/baselines/metadata/hgsvc3/reference_samples.txt` (the 25 training donors); the test
  arrays are `$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy` (7 donors).
- **Chaisson.**
  - The IGSR GRCh38 exome alignments of the 8 Chaisson donors (`configs/chaisson_grch38_exome_crams.tsv`).
    Six of them are also HGSVC3 donors; HG00512 and HG00733 are fetched only for the baselines.
  - Converted to BAM with the same scripts, the same reference and ECOLE's target file.
    `$WPCP_DATA_ROOT/reference/chaisson/hglft_genome_64dc_dcbaa0.bed` is the same file as the HGSVC3 copy
    (sha256 `73e643d3…`).
  - Panel and test lists: `$WPCP_DATA_ROOT/baselines/metadata/chaisson/`; the test arrays are
    `$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy`.

For both benchmarks the panel file is passed as `BASELINE_REFERENCE_SAMPLES`
(`$WPCP_DATA_ROOT/baselines/metadata/<benchmark>/reference_samples.txt`). `TEST_SAMPLES` is
`baselines/metadata/<benchmark>/test_samples.txt`. If it is not set, the wrappers list the donors of the
benchmark's test arrays (`test/chaisson/raw_labeled_npy`, `test/hgsvc3_grch38/raw_labeled_npy`).

## Precomputed Outputs

The Hugging Face data folder includes compact precomputed baseline artifacts:

```text
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/calls/
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/standard_predictions/baseline_1ep/
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/metrics_standard.csv
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/projection_summary.csv
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/{tool}_call_summary.csv
$WPCP_DATA_ROOT/baselines/metadata/{benchmark}/
```

Use these files to inspect the reported conventional-caller predictions and metrics without rerunning ExomeDepth or CNVkit. WPCP and ECOLE predictions are generated from the release scripts and included checkpoints.

Check: scoring `standard_predictions/baseline_1ep` with `evaluate_baseline_calls.sh` (`PREDICTIONS_DIR=…/baseline_1ep RUN_LABEL=1`) reproduces `metrics_standard.csv`.

## Inputs

Required environment variables:

```bash
BENCHMARK=hgsvc3   # or chaisson
export WPCP_REPO=/path/to/WPCP
export WPCP_DATA_ROOT=/path/to/wpcp_data
export WPCP_OUTPUT_ROOT=/path/to/wpcp_outputs
export WPCP_ALIGN_ROOT=/path/to/alignments          # stage-0 alignments (CRAMs, BAMs, reference)
export BASELINE_BAM_DIR=$WPCP_ALIGN_ROOT/bam
export REFERENCE_FASTA=$WPCP_ALIGN_ROOT/reference/GRCh38_full_analysis_set_plus_decoy_hla.fa
export BASELINE_REFERENCE_SAMPLES=$WPCP_DATA_ROOT/baselines/metadata/$BENCHMARK/reference_samples.txt
export TEST_SAMPLES=$WPCP_DATA_ROOT/baselines/metadata/$BENCHMARK/test_samples.txt
cd "$WPCP_REPO"
```

`BASELINE_BAM_DIR` must contain files named `SAMPLE.exome.bam` and `SAMPLE.exome.bam.bai`.

`BASELINE_REFERENCE_SAMPLES` is a newline-delimited list of normal/reference samples used by ExomeDepth and CNVkit. `TEST_SAMPLES` is `baselines/metadata/<benchmark>/test_samples.txt`. If it is not set, the wrappers list the donors of the benchmark's test arrays (`test/chaisson/raw_labeled_npy`, `test/hgsvc3_grch38/raw_labeled_npy`).

Default target BEDs are:

```text
$WPCP_DATA_ROOT/reference/chaisson/hglft_genome_64dc_dcbaa0.bed
$WPCP_DATA_ROOT/reference/hgsvc3/grch38/hglft_genome_64dc_dcbaa0.bed
```

Override with `TARGET_BED=/path/to/targets.bed` if needed.

## Environments

The two callers use their own pinned environments, `cnvkit` and `exomedepth` (see
[environments.md](environments.md)); check each with `scripts/env/check_env.py --env cnvkit` or
`--env exomedepth` before a run.

CNVkit:

```bash
conda env create -f envs/cnvkit_env.yml
conda activate cnvkit
```

ExomeDepth:

```bash
conda env create -f envs/exomedepth_env.yml
conda activate exomedepth
```

If using `conda run` instead of activation, set `CNVKIT`, `SAMTOOLS`, or `RSCRIPT` explicitly.

## ExomeDepth

Run native caller:

```bash
BENCHMARK=$BENCHMARK scripts/baselines/run_exomedepth.sh
```

Project calls to standard exon rows:

```bash
BENCHMARK=$BENCHMARK TOOL=exomedepth   scripts/baselines/project_baseline_calls_to_standard.sh
```

Evaluate projected predictions:

```bash
BENCHMARK=$BENCHMARK TOOL=exomedepth   scripts/baselines/evaluate_baseline_calls.sh
```

For the other benchmark, set `BENCHMARK` and the two lists again (Inputs). If ExomeDepth fails during GC-content extraction because a target BED has out-of-bound intervals relative to the FASTA, disable FASTA covariates for that run:

```bash
REFERENCE_FASTA="" BENCHMARK=$BENCHMARK scripts/baselines/run_exomedepth.sh
```

## CNVkit

Run native caller:

```bash
BENCHMARK=$BENCHMARK PROCESSES=4 scripts/baselines/run_cnvkit.sh
```

Project calls to standard exon rows:

```bash
BENCHMARK=$BENCHMARK TOOL=cnvkit   scripts/baselines/project_baseline_calls_to_standard.sh
```

Evaluate projected predictions:

```bash
BENCHMARK=$BENCHMARK TOOL=cnvkit   scripts/baselines/evaluate_baseline_calls.sh
```

For the other benchmark, set `BENCHMARK` and the two lists again (Inputs).

## Rerun both benchmarks

Block 9 of [reproduction_commands.md](reproduction_commands.md) fetches the Chaisson donors' alignments, then runs
both callers, the projection and the scoring on both benchmarks in one loop.

## Generated Outputs

When rerunning callers from BAMs, generated outputs are written under `$WPCP_OUTPUT_ROOT`.

Native caller outputs:

```text
$WPCP_OUTPUT_ROOT/baselines/{benchmark}/{tool}/calls/
```

Projected prediction CSVs:

```text
$WPCP_OUTPUT_ROOT/baselines/{benchmark}/{tool}/standard_predictions/baseline_1ep/
```

Standard metrics:

```text
$WPCP_OUTPUT_ROOT/baselines/{benchmark}/{tool}/metrics_standard.csv
```

The metric CSV uses the same columns as WPCP and ECOLE evaluation:

```text
ep,precision_del,precision_dup,precision_overall,recall_del,recall_dup,recall_overall,f1_del,f1_dup,f1_overall
```

## Projection Rule

ExomeDepth and CNVkit emit CNV intervals. The projection script assigns each raw exon row as follows:

```text
overlap DEL interval -> DEL
overlap DUP interval -> DUP
no overlapping CNV interval -> NO-CALL
multiple overlapping calls -> first-overlap assignment, with conflicts counted in projection_summary.csv
```

This keeps the comparison on the same exon coordinates and labels used by WPCP and ECOLE.

## Caveat

ExomeDepth and CNVkit results are conventional-caller baselines under this projection workflow, not tuned
caller performance. The wrappers report target-bound warnings (targets outside the reference FASTA) where
possible. Both callers run on the GRCh38 alignments and on ECOLE's GRCh38 target file, the same inputs from which the
labels are built.
