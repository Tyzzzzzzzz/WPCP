# Reproduction Workflow

Command-level instructions for reproducing the WPCP workflow from a Git checkout plus the external data
folder. The exact command lines of every revision experiment, in order, are in
[reproduction_commands.md](reproduction_commands.md).

## 1. Environments and roots

Four pinned conda environments are used (details, GPU-driver note and lock files:
[environments.md](environments.md)):

| Environment | Used for |
|---|---|
| `wpcp` | all Python work: preprocessing, WPCP and ECOLE training/prediction, evaluation, analysis, plots, tests |
| `hgsvc3_build` | HGSVC3 build stage 0: download, CRAM → BAM, sambamba depth (Linux) |
| `cnvkit`, `exomedepth` | the two conventional baseline callers |

```bash
cd /path/to/WPCP
conda env create -f environment.yml && conda run -n wpcp pip check
conda activate wpcp
python scripts/env/check_env.py --env wpcp          # add --require_gpu on the GPU server

export WPCP_REPO=/path/to/WPCP
export WPCP_DATA_ROOT=/path/to/wpcp_data
export WPCP_OUTPUT_ROOT=/path/to/wpcp_outputs
export WPCP_MODEL_ROOT=$WPCP_OUTPUT_ROOT/checkpoints
export WPCP_CHECKPOINT_ROOT=$WPCP_REPO/checkpoints
export WPCP_ALIGN_ROOT=/path/to/alignments        # HGSVC3 build only: CRAMs, BAMs, reference (not released)
mkdir -p "$WPCP_OUTPUT_ROOT" "$WPCP_MODEL_ROOT"
cd "$WPCP_REPO"
```

Use `$WPCP_DATA_ROOT` for downloaded data and `$WPCP_OUTPUT_ROOT` for generated checkpoints, predictions,
metrics and figures.

## 2. Data layout

Raw labeled arrays (`[sample, chr, start, end, read_depth, label]`, see [data_format.md](data_format.md)):

```text
$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy/*_labeled_data.npy        # 4 donors
$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy/*_labeled_data.npy            # 4 donors
$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy/*_labeled_data.npy   # 25 donors (GRCh38 rebuild)
$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy/*_labeled_data.npy       # 7 donors
$WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20/raw_labeled_npy/             # validation split: 20 donors
$WPCP_DATA_ROOT/val/hgsvc3_grch38_val5/raw_labeled_npy/                     # validation split: 5 donors
```

The arrays of the submitted HGSVC3 version (`finetune/hgsvc3/`, `test/hgsvc3/`) are kept unchanged for
the record; they mixed GRCh37 targets and depth with GRCh38 calls and are not used by the revision.

Training reads cached class folders built from the finetune arrays (`cache_format = postchunk_rawstats_v2`:
tokens, raw-depth stats token, metadata):

```text
$WPCP_DATA_ROOT/finetune/<benchmark>/postchunk_{x}x{y}_1000_rawstats/{nocall,duplication,deletion}/
$WPCP_DATA_ROOT/finetune/<benchmark>/ecolepos_1000_rawstats/{nocall,duplication,deletion}/   # ECOLE input (ablation)
```

Caches written before the raw-stats fix (`postchunk_3x30_1000`, width `max_tokens + 5`) are rejected and must
be rebuilt. Prediction reads the test raw arrays directly, so every output row keeps its coordinates.

## 3. Training caches

Chaisson (default WPCP setting, chunk 3, 30 bins, 1000 tokens):

```bash
INPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
```

HGSVC3 (after the GRCh38 build, section 4):

```bash
INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
```

Other settings use the generic wrapper; without `OUTPUT_DIR` the folder is created next to `INPUT_DIR` with
the standard name (`postchunk_{x}x{y}_1000_rawstats`, or `ecolepos_1000_rawstats` with `INPUT_REPR=ecole`):

```bash
INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20/raw_labeled_npy CHUNK_SIZE=1 Y_BINS=30 \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk.sh
INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy INPUT_REPR=ecole \
scripts/preprocess/postchunk/preprocess_raw_data_postchunk.sh
```

`Y_BINS=none` gives continuous scaling (no rounding to bins).

## 4. HGSVC3 benchmark (GRCh38 rebuild)

HGSVC3 is rebuilt from the IGSR GRCh38 exome alignments with ECOLE's Chaisson convention (download → BAM →
sambamba depth → stage 1 → stage 2 → Chaisson comparison → split). The procedure, the convention and the
inputs are described in [benchmark_construction.md](benchmark_construction.md); the commands are block 2 of
[reproduction_commands.md](reproduction_commands.md). The resulting split folders are
`finetune/hgsvc3_grch38/raw_labeled_npy` (25 donors) and `test/hgsvc3_grch38/raw_labeled_npy` (7 donors).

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

SEED=1 ECOLE_BASE_MODEL=$WPCP_CHECKPOINT_ROOT/ecole/ecole_base/ecole_model.pt \
TRAIN_DATASET=$G/Finetune_ecole_frontpad \
OUTPUT_DIR=$WPCP_MODEL_ROOT/revision RUN_TAG=ecoleft-hgsvc3-s1 \
scripts/train/train_ecole_ft.sh
```

The Chaisson ECOLE folders are built the same way by `scripts/preprocess/chaisson/preprocess_raw_data.sh`
(default output `finetune/chaisson/class_dataset_frontpad`).

### Stability experiment (validation split)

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

## 5. Finetune WPCP

Defaults: chunk 3, 30 bins, 1000 tokens, stats token on, 20 epochs, batch 32, lr 5e-5.

```bash
SEED=1 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT/revision RUN_TAG=wpcp-expert-s1 \
scripts/train/train_wpcp.sh

SEED=1 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT/revision RUN_TAG=wpcp-hgsvc3-s1 \
scripts/train/train_wpcp.sh
```

CLIP-initialized runs (the pretrained checkpoint defaults to `checkpoints/clip_pretrain/epoch${CLIP_EPOCH}.pt`):

```bash
SEED=1 CLIP_EPOCH=3 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
OUTPUT_DIR=$WPCP_MODEL_ROOT/revision RUN_TAG=clip-wpcp-hgsvc3-s1 \
scripts/train/train_wpcp_clip_init.sh
```

Checkpoints are saved per epoch under `$OUTPUT_DIR/<run_tag>/<config_tag>/`, e.g.
`$WPCP_MODEL_ROOT/revision/wpcp-hgsvc3-s1/postchunk1000_3x30y/no-pretrain_postchunk1000_3x30y20ep.pt`.

### Model switches (ablation and grid)

`train_wpcp.sh` and `predict_wpcp.sh` take the same variables (direct flags in brackets):

| Variable | Values | Effect |
|---|---|---|
| `CS`, `YB` (`-cs`, `-yb`) | integers; `YB=none` | window size and number of bins (`none`: continuous scaling) |
| `TOKENIZER` (`--tokenizer`) | `cnn` (default), `linear` | CNN tokenizer or one linear layer per token |
| `INPUT_REPR` (`--input_repr`) | `window` (default), `ecole` | binned tokens, or ECOLE's input (raw per-position depth, z-scored in the model with ECOLE's global statistics; use an `ecolepos_1000_rawstats` cache) |
| `INCLUDE_EXTREME` (`--include_extreme`) | `1` (default), `0` | stats token on/off |

The config tag gets `_lin`, `_ecoleinput`, `_nostats` (and `3xnoney` for `YB=none`). `predict.py` compares
these settings with the `run_config.json` next to the checkpoint and stops on a mismatch.

### Seeds and timing

Every training and prediction script (WPCP and ECOLE) takes `--seed` (wrappers: `SEED=...`).

- **Training** (`src/wpcp/train.py`, `src/baselines/ecole/train_ecole_ft.py`): `--seed` seeds Python,
  numpy, torch and CUDA, enables deterministic algorithms, and seeds the DataLoader shuffle and its
  workers (ECOLE's training noise). Without `--seed`, a seed is drawn, printed in the first log lines and
  saved, so any run can be repeated. The output folder gets:
  - `run_config.json`: all arguments, the seed, the model settings, the config tag and class weights, and
    `run_info` (git commit, host, conda env, Python/torch/numpy/pandas, CUDA/cuDNN, GPU, driver, CPU);
  - `timing_train.json`: `epoch_seconds`, `total_seconds`, `samples_per_epoch`, `gpu`.
- **Prediction** (`src/wpcp/predict.py`, `src/baselines/ecole/predict.py`, default `--seed 0`): after the
  checkpoint is loaded, the Performer's random-feature redraw is switched off
  (`feature_redraw_interval = None` on every `FastAttention` module), so inference uses the projection
  matrix saved with the trained model and gives identical predictions on every run. (The Performer
  otherwise draws a new matrix every 1000 forward calls, also in eval mode.) The prediction folder gets
  `run_config.json` and `timing_predict.json` (`per_sample` seconds per exome from loading the array to
  writing its CSV, `total_seconds`, `batch_size`, `num_workers`, `gpu`, model path).

## 6. Predict

```bash
SEED=0 MODEL_PATH=$(ls $WPCP_MODEL_ROOT/revision/wpcp-hgsvc3-s1/*/*20ep.pt) \
TEST_DATASET=$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy \
PREDICTION_DIR=$WPCP_OUTPUT_ROOT/revision/predictions/hgsvc3/wpcp-hgsvc3-s1 \
scripts/test/predict_wpcp.sh

SEED=0 MODEL_PATH=$WPCP_MODEL_ROOT/revision/ecoleft-hgsvc3-s1/ecole_finetuned_20ep.pt \
TEST_DATASET=$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy \
PREDICTION_DIR=$WPCP_OUTPUT_ROOT/revision/predictions/hgsvc3/ecoleft-hgsvc3-s1 \
scripts/test/predict_ecole.sh
```

CLIP-initialized checkpoints are ordinary `CNVcaller` models after fine-tuning; the wrapper uses
`MODEL_VARIANT=cnvcaller` for them (override with `MODEL_VARIANT=...`).

Prediction output: one `SAMPLE_labeled_data.csv` per donor (`chr,start,end,predicted_label,semi_ground_truth_label`)
plus `run_config.json` and `timing_predict.json`.

**Included WPCP checkpoints.** The four WPCP checkpoints under `checkpoints/wpcp/` are those of the submitted
version: they were trained with the stats token computed from the binned tokens (before the raw-depth fix),
and the HGSVC3 ones on the submitted HGSVC3 arrays. The current code feeds the stats token from the raw read
depth, so these checkpoints still load but are not matched to the current inputs; use the checkpoints
retrained in the revision for predictions and metrics.

## 7. Evaluate

Score one prediction folder (`RUN_LABEL` is written to the `ep` column, default `0`):

```bash
RAW_DATA_DIR=$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy \
PREDICTIONS_DIR=$WPCP_OUTPUT_ROOT/revision/predictions/hgsvc3/wpcp-hgsvc3-s1 RUN_LABEL=20 \
OUTPUT_CSV=$WPCP_OUTPUT_ROOT/revision/metrics/hgsvc3/wpcp-hgsvc3-s1.csv \
scripts/evaluate/evaluate_wpcp.sh
```

`scripts/evaluate/evaluate_ecole.sh` (ECOLE models, ECOLE's own fill rule) and
`scripts/baselines/evaluate_baseline_calls.sh` take the same variables. Without `PREDICTIONS_DIR`, the
evaluators score every `<N>ep` folder under `OUTPUTS_ROOT` (one metric row per epoch), as before.

The metric CSV contains:

```text
ep,precision_del,precision_dup,precision_overall,recall_del,recall_dup,recall_overall,f1_del,f1_dup,f1_overall
```

Metrics: exact (chr, start, end) matching, pooled over all targets of all donors; "overall" is the mean of
DEL and DUP. Targets a model does not predict (empty, or too long) are filled: WPCP and the baselines with the
symmetric neighbour rule, ECOLE models with ECOLE's rule (1 left + 2 right neighbours, weights 1/rank²).

## 8. Plot

```bash
INPUTS=$WPCP_OUTPUT_ROOT/revision/metrics/hgsvc3/wpcp-hgsvc3-s1.csv \
LABELS=wpcp-hgsvc3-s1 \
EPOCH=20 \
OUTPUT=$WPCP_OUTPUT_ROOT/figures/wpcp-hgsvc3-s1_metric_bars.png \
scripts/figures/plot_metric_bars.sh
```

The revision tables and figures are made by the analysis scripts (see reproduction_commands.md).

## 9. Conventional Baseline Callers

ExomeDepth and CNVkit are conventional WES CNV baselines, run in their own environments (`cnvkit`,
`exomedepth`). Precomputed outputs are distributed under `$WPCP_DATA_ROOT/baselines/`. Rerunning them needs
the BAMs and reference made by the HGSVC3 build (`$WPCP_ALIGN_ROOT/bam`, `$WPCP_ALIGN_ROOT/reference`):

```bash
export BASELINE_BAM_DIR=$WPCP_ALIGN_ROOT/bam
export REFERENCE_FASTA=$WPCP_ALIGN_ROOT/reference/GRCh38_full_analysis_set_plus_decoy_hla.fa
export BASELINE_REFERENCE_SAMPLES=$WPCP_DATA_ROOT/baselines/metadata/hgsvc3/reference_samples.txt

conda activate exomedepth
BENCHMARK=hgsvc3 scripts/baselines/run_exomedepth.sh
conda activate cnvkit
BENCHMARK=hgsvc3 PROCESSES=4 scripts/baselines/run_cnvkit.sh
conda activate wpcp
BENCHMARK=hgsvc3 TOOL=exomedepth scripts/baselines/project_baseline_calls_to_standard.sh
BENCHMARK=hgsvc3 TOOL=exomedepth scripts/baselines/evaluate_baseline_calls.sh
```

Use `BENCHMARK=chaisson` (and the Chaisson reference panel) for Chaisson. Details are in
[baseline_callers.md](baseline_callers.md).

## 10. Supplementary Pretraining

The main workflow starts from the included CLIP checkpoints. To rerun pretraining, prepare paired 1000
Genomes WES/WGS read-depth data:

```text
$WPCP_DATA_ROOT/paired_wes_wgs_rds/
  wes_wgs_sample_overlap.json
  wes_phase3_1kg/
  wgs_on_exome_targets/
```

```bash
EXP_NAME=paired_omics_clip \
EPOCHS=3 \
scripts/train/train_clip_pretrain.sh
```

The wrapper uses paired WES/WGS read-depth arrays, `y_bins=64`, no x-axis chunking, learning rate 5e-5
(the reported run), and writes results under `$WPCP_OUTPUT_ROOT/clip_pretrain/`.
