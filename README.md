# WPCP

WPCP is a Window-Partitioned Convolution Performer for exon-level copy-number prediction from whole-exome read-depth signals.

The release is organized so a user needs two things:

1. this Git repository, which contains code, shell wrappers, environment definition, and selected checkpoints;
2. the external data folder, released on Hugging Face as [`tyzzzzzzzz/WPCP_Benchmark_Dataset`](https://huggingface.co/datasets/tyzzzzzzzz/WPCP_Benchmark_Dataset) (version v1.1).

Data and generated outputs are intentionally not mixed with source code. All scripts use environment variables, so the same repository can run on a laptop, workstation, or cluster without editing hardcoded paths.

## 1. Repository And Data Layout

After downloading the repository and data archive, the recommended layout is:

```text
WPCP/                         # this Git repository
  checkpoints/                # included model checkpoints
  scripts/                    # shell wrappers and preprocessing scripts
  src/                        # Python source code
  docs/                       # additional documentation
  environment.yml

wpcp_data/                    # external data folder (Hugging Face: tyzzzzzzzz/WPCP_Benchmark_Dataset)
  finetune/
    chaisson/
      raw_labeled_npy/
        SAMPLE_labeled_data.npy
      postchunk_3x30_1000_rawstats/
        nocall/
        duplication/
        deletion/
    hgsvc3_grch38/            # HGSVC3 on GRCh38 (25 training donors)
      raw_labeled_npy/
        SAMPLE_labeled_data.npy
      postchunk_3x30_1000_rawstats/
        nocall/
        duplication/
        deletion/
    hgsvc3_grch38_train20/    # validation split, training part (20 donors)
      raw_labeled_npy/

  val/
    hgsvc3_grch38_val5/       # validation split (5 donors)
      raw_labeled_npy/

  test/
    chaisson/
      raw_labeled_npy/
        SAMPLE_labeled_data.npy
    hgsvc3_grch38/            # 7 test donors
      raw_labeled_npy/
        SAMPLE_labeled_data.npy

  reference/
    chaisson/
      hglft_genome_64dc_dcbaa0.bed
      Groundtruth_SAMPLE.csv
    hgsvc3/
      variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz
      split_finetune_samples.txt
      split_test_samples.txt
      grch38/                 # GRCh38 build: targets, depth, stage-1/2 outputs, ECOLE folders
        hglft_genome_64dc_dcbaa0.bed
        Raw_Data/
          SAMPLE_labeled_data.npy

  baselines/
    README.md
    metadata/
      chaisson/
      hgsvc3/
    chaisson/
      exomedepth/
      cnvkit/
    hgsvc3/
      exomedepth/
      cnvkit/

  paired_wes_wgs_rds/
    wes_wgs_sample_overlap.json
    wes_phase3_1kg/
    wgs_on_exome_targets/

wpcp_outputs/                 # an empty folder chosen by the user ($WPCP_OUTPUT_ROOT)
  checkpoints/<run_tag>/...   # = $WPCP_MODEL_ROOT
  predictions/<benchmark>/<run_tag>/
  metrics/<benchmark>/<run_tag>.csv, <run_tag>.fill.csv
  baselines/<benchmark>/<tool>/   # ExomeDepth / CNVkit work folders, calls, projected predictions
  analysis/
  tables_figures/
```

The three data groups serve different purposes:

- `chaisson`: expert-labeled WES benchmark data used for finetuning and testing.
- `hgsvc3_grch38`: the HGSVC3 benchmark, built on GRCh38 with ECOLE's Chaisson convention ([docs/benchmark_construction.md](docs/benchmark_construction.md)), used for finetuning and testing.
- `paired_wes_wgs_rds`: 1000 Genomes WES/WGS read-depth pairs used only if rerunning CLIP-style pretraining.

The normal WPCP workflow does not require rerunning pretraining and finetuning because checkpoints are included under `/checkpoints`.

Optional ExomeDepth and CNVkit baseline caller adapters are included for conventional WES CNV comparisons. They require external indexed BAMs and a GRCh38 reference FASTA when rerun from scratch, then project native interval calls onto the same exon-level label space used by WPCP and ECOLE. Precomputed conventional-caller outputs are included under `$WPCP_DATA_ROOT/baselines/`; see `docs/baseline_callers.md`.

## 2. Create The Conda Environment

```bash
cd /path/to/WPCP
conda env create -f environment.yml && conda run -n wpcp pip check
conda activate wpcp
python scripts/env/check_env.py --env wpcp          # add --require_gpu on a GPU server
```

All versions are pinned. torch 2.5.1 from PyPI needs an NVIDIA driver >= 525.60.13; see
[docs/environments.md](docs/environments.md) for older drivers, the three other environments
(`hgsvc3_build`, `cnvkit`, `exomedepth`) and the lock files.

Set runtime paths once per shell session:

```bash
export WPCP_REPO=/path/to/WPCP
export WPCP_DATA_ROOT=/path/to/wpcp_data
export WPCP_OUTPUT_ROOT=/path/to/wpcp_outputs
export WPCP_MODEL_ROOT=$WPCP_OUTPUT_ROOT/checkpoints
export WPCP_CHECKPOINT_ROOT=$WPCP_REPO/checkpoints
export WPCP_ALIGN_ROOT=/path/to/alignments   # CRAMs, BAMs and reference; only for the HGSVC3 build and the baselines
mkdir -p "$WPCP_OUTPUT_ROOT" "$WPCP_MODEL_ROOT"
cd "$WPCP_REPO"
```

`WPCP_CHECKPOINT_ROOT` points to checkpoints shipped with the repository. `WPCP_MODEL_ROOT` is where newly finetuned checkpoints are written.

## 3. Prepare Data

### 3.1 Raw Labeled Arrays

WPCP starts from per-sample raw labeled arrays named:

```text
SAMPLE_labeled_data.npy
```

Each row contains:

```text
[sample, chromosome, start, end, read_depth_sequence, label]
```

Accepted labels are:

```text
<NO-CALL>, <DUP>, <DEL>
```

Prediction and metric computation use these raw arrays directly because chromosome/start/end coordinates must be preserved.

### 3.2 Chaisson Expert Data

For Chaisson expert data, place the raw labeled arrays into:

```text
$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy/
$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy/
```

Then build the WPCP training dataset from the finetune raw arrays:

```bash
INPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
```

This produces:

```text
$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats/
  nocall/
  duplication/
  deletion/
```

Do not postchunk the test folder for WPCP prediction. The prediction script reads the raw test arrays so every output row keeps its genomic coordinate.

### 3.3 HGSVC3 Data

HGSVC3 is built from public sources on GRCh38 with ECOLE's Chaisson convention: the IGSR GRCh38 exome
CRAMs of 32 donors (142 GB; the BAMs made from them take about 2× that), ECOLE's target file
`hglft_genome_64dc_dcbaa0.bed`, sambamba 0.6.6 depth, and a port of ECOLE's labelling script. The full
procedure and its convention are in [docs/benchmark_construction.md](docs/benchmark_construction.md); the
commands are in [docs/reproduction_commands.md](docs/reproduction_commands.md). In short:

```bash
A=$WPCP_ALIGN_ROOT; H=$WPCP_DATA_ROOT/reference/hgsvc3; G=$H/grch38
conda activate hgsvc3_build
ALIGN_ROOT=$A scripts/preprocess/hgsvc3/stage0_download_alignments.sh
ALIGN_ROOT=$A REF=$A/reference/GRCh38_full_analysis_set_plus_decoy_hla.fa scripts/preprocess/hgsvc3/stage0_cram_to_bam.sh
SAMPLES=configs/hgsvc3_samples.txt BAM_DIR=$A/bam TARGETS=$G/hglft_genome_64dc_dcbaa0.bed DEPTH_DIR=$G/read_depths \
  scripts/preprocess/hgsvc3/stage0_depth_sambamba.sh
conda activate wpcp
python scripts/preprocess/hgsvc3/stage1_vcf_to_per_sample_cnv_csv.py --vcf $H/variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz \
  --samples configs/hgsvc3_samples.txt --out_dir $G/stage1_sample_cnv_csv --expected_matched 32
python scripts/preprocess/hgsvc3/stage2_label_targets_ecole.py --depth_dir $G/read_depths --calls_dir $G/stage1_sample_cnv_csv \
  --targets $G/hglft_genome_64dc_dcbaa0.bed --samples configs/hgsvc3_samples.txt --out_dir $G/Raw_Data --expected_samples 32
```

Then split `Raw_Data/` into `$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy/` (25 donors) and
`$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy/` (7 donors) with
`scripts/preprocess/make_split_folders.py`, and build the training cache from the finetune split:

```bash
INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
```

## 4. Finetune WPCP

WPCP finetuning uses `chunk_size=3`, `y_bins=30`, `max_tokens=1000`, 20 epochs by default.

Random-initialized WPCP on Chaisson (WPCP-EXPERT):

```bash
SEED=1 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT RUN_TAG=wpcp-expert-s1 scripts/train/train_wpcp.sh
```

CLIP-initialized WPCP on Chaisson:

```bash
SEED=1 CLIP_EPOCH=3 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT RUN_TAG=clip-wpcp-expert-s1 scripts/train/train_wpcp_clip_init.sh
```

For HGSVC3, use `finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats` with the run tags `wpcp-hgsvc3-s1` /
`clip-wpcp-hgsvc3-s1`. The CLIP wrapper starts from `checkpoints/clip_pretrain/epoch${CLIP_EPOCH}.pt`; set
`INIT_FROM=<file>` to start from another checkpoint. The run tags and output folders of every model in the paper
are listed in [docs/reproduction_commands.md](docs/reproduction_commands.md).

Every training and prediction wrapper takes `SEED=...` (`--seed`); runs write `run_config.json` and timing JSON
files, and prediction uses the trained Performer projection matrix (no redraw), so it is deterministic. The
ablation switches (`TOKENIZER`, `INPUT_REPR`, `INCLUDE_EXTREME`, `YB=none`) are described in
[docs/reproduction.md](docs/reproduction.md).

### ECOLE-FT-HGSVC3 training data

ECOLE fine-tuning reads ECOLE-format class folders. Stage 4 builds them from the GRCh38 HGSVC3 arrays,
front-padded with -1 exactly as ECOLE's prediction input (`[-1 … | depth | 0, 0, end, start, chr]`,
layout `ecole_frontpad_v2`); `EcoleFolderDataset` rejects end-padded files. WPCP does not use these
folders (its cache comes from `preprocess_raw_data_postchunk.py`).

```bash
G=$WPCP_DATA_ROOT/reference/hgsvc3/grch38
RAW_DIR=$G/Raw_Data \
FINETUNE_OUTPUT=$G/Finetune_ecole_frontpad TEST_OUTPUT=$G/Test_ecole_frontpad \
SUMMARY=$G/split_preprocess_summary.csv \
scripts/preprocess/hgsvc3/stage4_split_preprocess_hgsvc3.sh

SEED=1 ECOLE_BASE_MODEL=$WPCP_CHECKPOINT_ROOT/ecole/ecole_base/ecole_model.pt \
TRAIN_DATASET=$G/Finetune_ecole_frontpad \
OUTPUT_DIR=$WPCP_MODEL_ROOT RUN_TAG=ecoleft-hgsvc3-s1 \
scripts/train/train_ecole_ft.sh
```

The Chaisson ECOLE folders are built the same way by `scripts/preprocess/chaisson/preprocess_raw_data.sh`
(default output `finetune/chaisson/class_dataset_frontpad`).

## 5. Predict On Test Data

Prediction reads raw test arrays and writes one CSV per sample.

Example using the included CLIP-initialized Chaisson checkpoint:

```bash
MODEL_PATH=$WPCP_CHECKPOINT_ROOT/wpcp/clip_pretrained/chaisson/clipped_postchunk1000_3x30y20ep.pt \
TEST_DATASET=$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy \
PREDICTION_DIR=$WPCP_OUTPUT_ROOT/predictions/chaisson/clip-wpcp-expert-s1 \
scripts/test/predict_wpcp.sh
```

Example using the included CLIP-initialized HGSVC3 checkpoint:

```bash
MODEL_PATH=$WPCP_CHECKPOINT_ROOT/wpcp/clip_pretrained/hgsvc3/clipped_postchunk1000_3x30y20ep.pt \
TEST_DATASET=$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy \
PREDICTION_DIR=$WPCP_OUTPUT_ROOT/predictions/hgsvc3/clip-wpcp-hgsvc3-s1 \
scripts/test/predict_wpcp.sh
```

CLIP-initialized checkpoints are ordinary `CNVcaller` models after fine-tuning, so the wrapper uses
`MODEL_VARIANT=cnvcaller` for every WPCP checkpoint (override with `MODEL_VARIANT=...`).

The included checkpoints are the models reported in the paper (section 8).

## 6. Compute Metrics

Metric computation matches prediction rows back to raw exon coordinates, fills missing model predictions with the WPCP rule, and writes one metric row per scored prediction folder.

Score the prediction folder written in section 5 (`RUN_LABEL` is written to the `ep` column):

```bash
RAW_DATA_DIR=$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy \
PREDICTIONS_DIR=$WPCP_OUTPUT_ROOT/predictions/chaisson/clip-wpcp-expert-s1 \
RUN_LABEL=20 \
OUTPUT_CSV=$WPCP_OUTPUT_ROOT/metrics/chaisson/clip-wpcp-expert-s1.csv \
scripts/evaluate/evaluate_wpcp.sh
```

If a folder holds one subfolder per checkpoint epoch (`1ep/`, `2ep/`, …), set `OUTPUTS_ROOT=<folder>` instead of
`PREDICTIONS_DIR` to get one metric row per epoch. `FILL_SUMMARY_CSV=<file>` also writes how many targets were
predicted directly and how many were filled, per donor.

Metric CSV columns are:

```text
ep, precision_del, precision_dup, precision_overall,
recall_del, recall_dup, recall_overall,
f1_del, f1_dup, f1_overall
```

## 7. Plot Metric Bars

The plotting workflow compares selected checkpoints with grouped metric bars.

Single model:

```bash
INPUTS=$WPCP_OUTPUT_ROOT/metrics/chaisson/clip-wpcp-expert-s1.csv \
LABELS=clip-wpcp-expert-s1 \
EPOCH=20 \
OUTPUT=$WPCP_OUTPUT_ROOT/tables_figures/clip-wpcp-expert-s1_metric_bars.png \
scripts/figures/plot_metric_bars.sh
```

Multiple models:

```bash
INPUTS=$WPCP_OUTPUT_ROOT/metrics/chaisson/model_a.csv,$WPCP_OUTPUT_ROOT/metrics/chaisson/model_b.csv \
LABELS=model-a,model-b \
EPOCH=20 \
OUTPUT=$WPCP_OUTPUT_ROOT/tables_figures/comparison_metric_bars.png \
scripts/figures/plot_metric_bars.sh
```

## 8. Included Checkpoints

```text
checkpoints/clip_pretrain/epoch1.pt
checkpoints/clip_pretrain/epoch2.pt
checkpoints/clip_pretrain/epoch3.pt
checkpoints/wpcp/nopretrained/chaisson/no-pretrain_postchunk1000_3x30y20ep.pt
checkpoints/wpcp/nopretrained/hgsvc3/no-pretrain_postchunk1000_3x30y20ep.pt
checkpoints/wpcp/clip_pretrained/chaisson/clipped_postchunk1000_3x30y20ep.pt
checkpoints/wpcp/clip_pretrained/hgsvc3/clipped_postchunk1000_3x30y20ep.pt
checkpoints/ecole/ecole_base/ecole_model.pt
checkpoints/ecole/ecole_ft/ecole_ft_expert/ecole_ft_expert_model.pt
checkpoints/ecole/ecole_ft/ecole_ft_hgsvc3/ecole_ft_train-hgsvc3_20ep.pt
```

| File (under `checkpoints/`) | Model in the paper | Run tag | Training data |
|---|---|---|---|
| `wpcp/nopretrained/chaisson/no-pretrain_postchunk1000_3x30y20ep.pt` | WPCP-EXPERT | `wpcp-expert-s1` | `finetune/chaisson/postchunk_3x30_1000_rawstats` |
| `wpcp/nopretrained/hgsvc3/no-pretrain_postchunk1000_3x30y20ep.pt` | WPCP-HGSVC3 (seed 1) | `wpcp-hgsvc3-s1` | `finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats` |
| `wpcp/clip_pretrained/chaisson/clipped_postchunk1000_3x30y20ep.pt` | CLIP-pretrained WPCP-EXPERT | `clip-wpcp-expert-s1` | as WPCP-EXPERT, initialised from `clip_pretrain/epoch3.pt` |
| `wpcp/clip_pretrained/hgsvc3/clipped_postchunk1000_3x30y20ep.pt` | CLIP-pretrained WPCP-HGSVC3 | `clip-wpcp-hgsvc3-s1` | as WPCP-HGSVC3, initialised from `clip_pretrain/epoch3.pt` |
| `ecole/ecole_base/ecole_model.pt` | ECOLE | `ecole-base` | the checkpoint released with ECOLE |
| `ecole/ecole_ft/ecole_ft_expert/ecole_ft_expert_model.pt` | ECOLE-FT-EXPERT | `ecoleft-expert` | the checkpoint released with ECOLE |
| `ecole/ecole_ft/ecole_ft_hgsvc3/ecole_ft_train-hgsvc3_20ep.pt` | ECOLE-FT-HGSVC3 (seed 1) | `ecoleft-hgsvc3-s1` | fine-tuned from ECOLE on `reference/hgsvc3/grch38/Finetune_ecole_frontpad` |

All trained models of the paper, each with its `run_config.json`, are in the data release (`outputs/checkpoints/<run_tag>/`).

## 9. Supplementary: Rerun CLIP-Style Pretraining

Pretraining is not required for the main finetune-test workflow because pretrained checkpoints are included. If you want to rerun it, prepare 1000 Genomes paired WES/WGS read-depth data as:

```text
$WPCP_DATA_ROOT/paired_wes_wgs_rds/
  wes_wgs_sample_overlap.json
  wes_phase3_1kg/
  wgs_on_exome_targets/
```

Then run:

```bash
WPCP_OUTPUT_ROOT=$WPCP_OUTPUT_ROOT \
WPCP_DATA_ROOT=$WPCP_DATA_ROOT \
EXP_NAME=paired_omics_clip \
EPOCHS=3 \
scripts/train/train_clip_pretrain.sh
```

The pretraining wrapper uses paired WES/WGS read-depth arrays, `y_bins=64`, no x-axis chunking, learning rate 5e-5 (the setting of the included CLIP checkpoints), and saves logs/checkpoints under `$WPCP_OUTPUT_ROOT/clip_pretrain/`.

## More Detail

- `docs/environments.md`: the four pinned environments, `check_env.py` and the lock files.
- `docs/data_format.md`: raw labeled arrays, the training cache layout and prediction CSVs.
- `docs/benchmark_construction.md`: Chaisson and the GRCh38 HGSVC3 build (ECOLE's convention).
- `docs/reproduction.md`: command recipes for data preparation, finetuning, model switches, seeds and timing, prediction, metrics, plotting, baselines and optional pretraining.
- `docs/reproduction_commands.md`: the command lines of every experiment in the paper, in order.
- `docs/baseline_callers.md`: ExomeDepth and CNVkit.
- `CHANGELOG.md`: release history.

## License

Project code is released under the Apache License 2.0. Third-party notices are included in the relevant source directories.
