# Reproduction Workflow

This file gives command-level instructions for reproducing the WPCP workflow from a Git checkout plus the external data folder.

## 1. Start From Two Roots

```bash
cd /path/to/WPCP
conda env create -f environment.yml
conda activate wpcp

export WPCP_REPO=/path/to/WPCP
export WPCP_DATA_ROOT=/path/to/wpcp_data
export WPCP_OUTPUT_ROOT=/path/to/wpcp_outputs
export WPCP_MODEL_ROOT=$WPCP_OUTPUT_ROOT/checkpoints
export WPCP_CHECKPOINT_ROOT=$WPCP_REPO/checkpoints
mkdir -p "$WPCP_OUTPUT_ROOT" "$WPCP_MODEL_ROOT"
cd "$WPCP_REPO"
```

Use `$WPCP_DATA_ROOT` for downloaded data and `$WPCP_OUTPUT_ROOT` for generated checkpoints, predictions, metrics, and figures.

## 2. Check Data Layout

The finetune/test data should contain raw labeled arrays:

```text
$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy/*_labeled_data.npy
$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy/*_labeled_data.npy
$WPCP_DATA_ROOT/finetune/hgsvc3/raw_labeled_npy/*_labeled_data.npy
$WPCP_DATA_ROOT/test/hgsvc3/raw_labeled_npy/*_labeled_data.npy
```

Training uses postchunk class folders generated from the finetune raw arrays:

```text
$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats/{nocall,duplication,deletion}/
$WPCP_DATA_ROOT/finetune/hgsvc3/postchunk_3x30_1000_rawstats/{nocall,duplication,deletion}/
```

Prediction uses the test raw arrays directly. This difference matters because training needs class-balanced example folders, while testing and metric computation need chromosome/start/end coordinates.

## 3. Prepare Chaisson Expert Data

If `postchunk_3x30_1000_rawstats/` is already present in the data archive, this step can be skipped.

```bash
INPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
```

The output folders should be:

```text
nocall/
duplication/
deletion/
```

Keep `$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy/` unchanged for prediction.

## 4. Prepare HGSVC3 Data

If the data archive already provides split HGSVC3 raw arrays, build only the finetune postchunk dataset:

```bash
INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3/postchunk_3x30_1000_rawstats \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
```

If rebuilding from the HGSVC3 VCF and WES read-depth arrays, run:

```text
$WPCP_DATA_ROOT/reference/hgsvc3/
  variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz
  20130108.exome.targets.1kg.bed
  wes_npy/
  split_finetune_samples.txt
  split_test_samples.txt
```

```bash
python scripts/preprocess/hgsvc3/stage1_vcf_to_per_sample_cnv_csv.py \
  --vcf $WPCP_DATA_ROOT/reference/hgsvc3/variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz \
  --npy_dir $WPCP_DATA_ROOT/reference/hgsvc3/wes_npy \
  --out_dir $WPCP_DATA_ROOT/reference/hgsvc3/stage1_sample_cnv_csv

python scripts/preprocess/hgsvc3/stage2_project_to_exome_targets.py \
  --bed $WPCP_DATA_ROOT/reference/hgsvc3/20130108.exome.targets.1kg.bed \
  --stage1_dir $WPCP_DATA_ROOT/reference/hgsvc3/stage1_sample_cnv_csv \
  --out_dir $WPCP_DATA_ROOT/reference/hgsvc3/stage2_target_labels

python scripts/preprocess/hgsvc3/stage3_make_raw_labeled_npy.py \
  --wes_npy_dir $WPCP_DATA_ROOT/reference/hgsvc3/wes_npy \
  --stage2_dir $WPCP_DATA_ROOT/reference/hgsvc3/stage2_target_labels \
  --out_dir $WPCP_DATA_ROOT/reference/hgsvc3/Raw_Data
```

Then split `Raw_Data/` into finetune and test raw folders using the sample lists:

```bash
mkdir -p \
  $WPCP_DATA_ROOT/finetune/hgsvc3/raw_labeled_npy \
  $WPCP_DATA_ROOT/test/hgsvc3/raw_labeled_npy

while read sample; do
  cp "$WPCP_DATA_ROOT/reference/hgsvc3/Raw_Data/${sample}_labeled_data.npy" \
     "$WPCP_DATA_ROOT/finetune/hgsvc3/raw_labeled_npy/"
done < "$WPCP_DATA_ROOT/reference/hgsvc3/split_finetune_samples.txt"

while read sample; do
  cp "$WPCP_DATA_ROOT/reference/hgsvc3/Raw_Data/${sample}_labeled_data.npy" \
     "$WPCP_DATA_ROOT/test/hgsvc3/raw_labeled_npy/"
done < "$WPCP_DATA_ROOT/reference/hgsvc3/split_test_samples.txt"
```

Finally build the HGSVC3 postchunk finetune dataset with the command at the start of this section.

## 5. Finetune WPCP

Random-initialized Chaisson run:

```bash
TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT/wpcp \
RUN_TAG=wpcp-chaisson \
scripts/train/train_wpcp.sh
```

CLIP-initialized Chaisson run:

```bash
TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT/wpcp_clip_init \
RUN_TAG=wpcp-clip-chaisson \
INIT_FROM=$WPCP_CHECKPOINT_ROOT/clip_pretrain/epoch3.pt \
scripts/train/train_wpcp_clip_init.sh
```

CLIP-initialized HGSVC3 run:

```bash
TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/hgsvc3/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT/wpcp_clip_init \
RUN_TAG=wpcp-clip-hgsvc3 \
INIT_FROM=$WPCP_CHECKPOINT_ROOT/clip_pretrain/epoch3.pt \
scripts/train/train_wpcp_clip_init.sh
```

Each run saves checkpoints per epoch under:

```text
$WPCP_MODEL_ROOT/<model_group>/<run_tag>/postchunk1000_3x30y/
```

### ECOLE-FT-HGSVC3 training data

ECOLE fine-tuning reads ECOLE-format class folders. Stage 4 builds them from the GRCh38 HGSVC3 arrays,
front-padded with -1 exactly as ECOLE's prediction input (`[-1 … | depth | 0, 0, end, start, chr]`,
layout `ecole_frontpad_v2`); `EcoleFolderDataset` rejects old end-padded files. WPCP does not use these
folders (its cache comes from `preprocess_raw_data_postchunk.py`).

```bash
G=$WPCP_DATA_ROOT/reference/hgsvc3/grch38
RAW_DIR=$G/Raw_Data \
FINETUNE_OUTPUT=$G/Finetune_ecole_frontpad TEST_OUTPUT=$G/Test_ecole_frontpad \
SUMMARY=$G/split_preprocess_summary.csv \
scripts/preprocess/hgsvc3/stage4_split_preprocess_hgsvc3.sh

ECOLE_BASE_MODEL=$WPCP_CHECKPOINT_ROOT/ecole/ecole_base/ecole_model.pt \
TRAIN_DATASET=$G/Finetune_ecole_frontpad \
OUTPUT_DIR=$WPCP_MODEL_ROOT/revision RUN_TAG=ecoleft-hgsvc3-s1 \
scripts/train/train_ecole_ft.sh
```

The Chaisson ECOLE folders are built the same way by `scripts/preprocess/chaisson/preprocess_raw_data.sh`
(default output `finetune/chaisson/class_dataset_frontpad`).

## Seeds and timing

Every training and prediction script (WPCP and ECOLE) takes `--seed` (wrappers: `SEED=...`).

- **Training** (`src/wpcp/train.py`, `src/baselines/ecole/train_ecole_ft.py`): `--seed` seeds Python,
  numpy, torch and CUDA, enables deterministic algorithms, and seeds the DataLoader shuffle and its
  workers (ECOLE's training noise). Without `--seed`, a seed is drawn, printed in the first log lines and
  saved, so any run can be repeated. The output folder gets:
  - `run_config.json`: all arguments, the seed, the config tag and class weights, and `run_info`
    (git commit, host, conda env, Python/torch/numpy/pandas, CUDA/cuDNN, GPU, driver, CPU);
  - `timing_train.json`: `epoch_seconds`, `total_seconds`, `samples_per_epoch`, `gpu`.
- **Prediction** (`src/wpcp/predict.py`, `src/baselines/ecole/predict.py`, default `--seed 0`): after the
  checkpoint is loaded, the Performer's random-feature redraw is switched off
  (`feature_redraw_interval = None` on every `FastAttention` module), so inference uses the projection
  matrix saved with the trained model and gives identical predictions on every run. (The Performer
  otherwise draws a new matrix every 1000 forward calls, also in eval mode.) The prediction folder gets
  `run_config.json` and `timing_predict.json` (`per_sample` seconds per exome from loading the array to
  writing its CSV, `total_seconds`, `batch_size`, `num_workers`, `gpu`, model path).

Example:

```bash
SEED=1 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT/revision RUN_TAG=wpcp-hgsvc3-s1 scripts/train/train_wpcp.sh
SEED=0 MODEL_PATH=... TEST_DATASET=... PREDICTION_DIR=... scripts/test/predict_wpcp.sh
```

## Stability experiment (validation split)

The x_chunk / y_bins stability experiment is scored on a fixed validation split of the 25 HGSVC3 training
donors, never on the test donors.

- `configs/hgsvc3_val5_samples.txt`: **HG00268 (FIN), NA18534 (CHB), HG02554 (ACB), HG03452 (MSL),
  NA19347 (LWK)**; `configs/hgsvc3_train20_samples.txt`: the other 20.
- Rule: 5 validation donors proportional to the 25 by super-population (1 EUR, 1 EAS, 3 AFR, 0 AMR); related
  donors stay together and both families (HG00731 + HG00732; NA19238 + NA19239 + NA19240) stay in training;
  no validation donor has a first- or second-degree relative among the training donors, checked against
  the 1000 Genomes pedigree `configs/20130606_g1k.ped` (source URL and sha256 in
  `configs/20130606_g1k.ped.source.txt`).

Build the two folders from the GRCh38 training arrays (checks the lists, symlinks the arrays, writes
`val/hgsvc3_grch38_val5/split_label_counts.csv`):

```bash
scripts/preprocess/hgsvc3/make_validation_split.sh
```

Outputs: `$WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20/raw_labeled_npy` and
`$WPCP_DATA_ROOT/val/hgsvc3_grch38_val5/raw_labeled_npy`.

## 6. Predict

Use a newly finetuned checkpoint or one of the included checkpoints.

Chaisson example:

```bash
MODEL_PATH=$WPCP_CHECKPOINT_ROOT/wpcp/clip_pretrained/chaisson/clipped_postchunk1000_3x30y20ep.pt \
TEST_DATASET=$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy \
PREDICTION_DIR=$WPCP_OUTPUT_ROOT/predictions/wpcp-clip-chaisson \
scripts/test/predict_wpcp.sh
```

HGSVC3 example:

```bash
MODEL_PATH=$WPCP_CHECKPOINT_ROOT/wpcp/clip_pretrained/hgsvc3/clipped_postchunk1000_3x30y20ep.pt \
TEST_DATASET=$WPCP_DATA_ROOT/test/hgsvc3/raw_labeled_npy \
PREDICTION_DIR=$WPCP_OUTPUT_ROOT/predictions/wpcp-clip-hgsvc3 \
scripts/test/predict_wpcp.sh
```

Prediction output layout:

```text
$WPCP_OUTPUT_ROOT/predictions/<run_name>/
  SAMPLE_labeled_data.csv
```

If the prediction folder contains epoch subfolders, the evaluator will discover them and write one metric row per epoch.

## 7. Evaluate

Chaisson example:

```bash
RAW_DATA_DIR=$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy \
OUTPUTS_ROOT=$WPCP_OUTPUT_ROOT/predictions/wpcp-clip-chaisson \
OUTPUT_CSV=$WPCP_OUTPUT_ROOT/metrics/wpcp-clip-chaisson.csv \
scripts/evaluate/evaluate_wpcp.sh
```

HGSVC3 example:

```bash
RAW_DATA_DIR=$WPCP_DATA_ROOT/test/hgsvc3/raw_labeled_npy \
OUTPUTS_ROOT=$WPCP_OUTPUT_ROOT/predictions/wpcp-clip-hgsvc3 \
OUTPUT_CSV=$WPCP_OUTPUT_ROOT/metrics/wpcp-clip-hgsvc3.csv \
scripts/evaluate/evaluate_wpcp.sh
```

The output CSV contains:

```text
ep,precision_del,precision_dup,precision_overall,recall_del,recall_dup,recall_overall,f1_del,f1_dup,f1_overall
```

## 8. Plot

Single-model bar plot:

```bash
INPUTS=$WPCP_OUTPUT_ROOT/metrics/wpcp-clip-chaisson.csv \
LABELS=wpcp-clip-chaisson \
EPOCH=20 \
OUTPUT=$WPCP_OUTPUT_ROOT/figures/wpcp-clip-chaisson_metric_bars.png \
scripts/figures/plot_metric_bars.sh
```

Multi-model bar plot:

```bash
INPUTS=$WPCP_OUTPUT_ROOT/metrics/model_a.csv,$WPCP_OUTPUT_ROOT/metrics/model_b.csv \
LABELS=model-a,model-b \
EPOCH=20 \
OUTPUT=$WPCP_OUTPUT_ROOT/figures/comparison_metric_bars.png \
scripts/figures/plot_metric_bars.sh
```

## 9. Conventional Baseline Callers

ExomeDepth and CNVkit are optional conventional WES CNV baselines. Precomputed conventional-caller outputs are distributed under `$WPCP_DATA_ROOT/baselines/`. Rerunning the native callers from scratch requires external indexed BAMs and a GRCh38 reference FASTA that are not distributed in this Git repository.

To inspect the precomputed outputs, use:

```text
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/metrics_standard.csv
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/standard_predictions/baseline_1ep/
$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/calls/
```

To rerun the callers from BAMs, the command pattern is the same for both benchmarks and both tools:

```bash
export BASELINE_BAM_DIR=/path/to/1000g_grch38_exome/bam
export REFERENCE_FASTA=/path/to/GRCh38_full_analysis_set_plus_decoy_hla.fa
export BASELINE_REFERENCE_SAMPLES=/path/to/reference_samples.txt

BENCHMARK=chaisson scripts/baselines/run_exomedepth.sh
BENCHMARK=chaisson TOOL=exomedepth scripts/baselines/project_baseline_calls_to_standard.sh
BENCHMARK=chaisson TOOL=exomedepth scripts/baselines/evaluate_baseline_calls.sh

BENCHMARK=chaisson PROCESSES=4 scripts/baselines/run_cnvkit.sh
BENCHMARK=chaisson TOOL=cnvkit scripts/baselines/project_baseline_calls_to_standard.sh
BENCHMARK=chaisson TOOL=cnvkit scripts/baselines/evaluate_baseline_calls.sh
```

Use `BENCHMARK=hgsvc3` for HGSVC3. Full details, environment files, and output paths are documented in `docs/baseline_callers.md`.

## 10. Supplementary Pretraining

The main workflow starts from included CLIP checkpoints. To rerun pretraining, prepare paired 1000 Genomes WES/WGS read-depth data:

```text
$WPCP_DATA_ROOT/paired_wes_wgs_rds/
  wes_wgs_sample_overlap.json
  wes_phase3_1kg/
  wgs_on_exome_targets/
```

Run:

```bash
EXP_NAME=paired_omics_clip \
EPOCHS=3 \
scripts/train/train_clip_pretrain.sh
```

The wrapper uses paired WES/WGS read-depth arrays, `y_bins=64`, no x-axis chunking, and writes results under `$WPCP_OUTPUT_ROOT/clip_pretrain/`.
