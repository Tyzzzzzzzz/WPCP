# Reproduction commands (revision)

Draft, finalised with the revision. One copy-paste block per experiment, in the order they are run. Each
block starts with the environment it needs. Set the roots once per shell:

```bash
export WPCP_REPO=/path/to/WPCP            # this repository
export WPCP_DATA_ROOT=/path/to/wpcp_data   # external data folder
export WPCP_OUTPUT_ROOT=/path/to/wpcp_outputs
export WPCP_MODEL_ROOT=$WPCP_OUTPUT_ROOT/checkpoints
export WPCP_CHECKPOINT_ROOT=$WPCP_REPO/checkpoints
export WPCP_ALIGN_ROOT=/path/to/alignments # CRAMs, BAMs and reference of the HGSVC3 build (not released)
cd "$WPCP_REPO"
M=$WPCP_MODEL_ROOT/revision                    # models:      $M/<tag>/
P=$WPCP_OUTPUT_ROOT/revision/predictions       # predictions: $P/<benchmark>/<tag>/
S=$WPCP_OUTPUT_ROOT/revision/metrics           # metrics:     $S/<benchmark>/<tag>.csv
```

## Run tags

| Run | Tag | Training data |
|---|---|---|
| Stability | `stab-x{1..5}-y30`, `stab-x3-y{10,20,64,none}` | `finetune/hgsvc3_grch38_train20/postchunk_{x}x{y}_1000_rawstats` |
| Seeds | `wpcp-hgsvc3-s{1..5}`, `ecoleft-hgsvc3-s{1..5}` | `finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats`; `reference/hgsvc3/grch38/Finetune_ecole_frontpad` |
| WPCP-EXPERT | `wpcp-expert-s1` | `finetune/chaisson/postchunk_3x30_1000_rawstats` |
| CLIP | `clip-wpcp-expert-s1`, `clip-wpcp-hgsvc3-s1` | as WPCP-EXPERT / seeds |
| Ablation | `abl-nowindow-s1`, `abl-linear-s1`, `abl-nostats-s1`, `abl-ecolebase-s1` | `finetune/hgsvc3_grch38/ecolepos_1000_rawstats` (no-window and ECOLE-like base), otherwise the (3,30) cache |

- WPCP training adds a config sub-folder, so checkpoints sit at `$M/<tag>/postchunk1000_<cs>x<yb>y[_suffix]/*<N>ep.pt`
  and are found with `ls $M/<tag>/*/*20ep.pt`. ECOLE fine-tuning writes `$M/<tag>/ecole_finetuned_<N>ep.pt`.
- Benchmarks: `hgsvc3` (7 test donors), `chaisson` (4 test donors), `hgsvc3_val5` (5 validation donors).

## 1. Environments

```bash
conda env create -f environment.yml                 && conda run -n wpcp pip check
conda env create -f envs/hgsvc3_build_env.yml
conda env create -f envs/cnvkit_env.yml
conda env create -f envs/exomedepth_env.yml
conda run -n wpcp python scripts/env/check_env.py --env wpcp --require_gpu
conda run -n hgsvc3_build python3 scripts/env/check_env.py --env hgsvc3_build
conda run -n cnvkit python scripts/env/check_env.py --env cnvkit
conda run -n exomedepth python3 scripts/env/check_env.py --env exomedepth
# lock files (exact environments used)
conda env export -n wpcp > envs/locks/wpcp.server.yml
conda list -n hgsvc3_build --explicit > envs/locks/hgsvc3_build.server.txt
conda list -n cnvkit --explicit > envs/locks/cnvkit.server.txt
conda list -n exomedepth --explicit > envs/locks/exomedepth.server.txt
```

## 2. HGSVC3 build from source (GRCh38, ECOLE convention)

```bash
conda activate hgsvc3_build
A=$WPCP_ALIGN_ROOT; H=$WPCP_DATA_ROOT/reference/hgsvc3; G=$H/grch38
mkdir -p $G && cp $WPCP_DATA_ROOT/reference/chaisson/hglft_genome_64dc_dcbaa0.bed $G/
ALIGN_ROOT=$A scripts/preprocess/hgsvc3/stage0_download_alignments.sh
ALIGN_ROOT=$A REF=$A/reference/GRCh38_full_analysis_set_plus_decoy_hla.fa scripts/preprocess/hgsvc3/stage0_cram_to_bam.sh
SAMPLES=configs/hgsvc3_samples.txt BAM_DIR=$A/bam TARGETS=$G/hglft_genome_64dc_dcbaa0.bed DEPTH_DIR=$G/read_depths \
  scripts/preprocess/hgsvc3/stage0_depth_sambamba.sh
conda activate wpcp
python scripts/preprocess/hgsvc3/stage1_vcf_to_per_sample_cnv_csv.py --vcf $H/variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz \
  --samples configs/hgsvc3_samples.txt --out_dir $G/stage1_sample_cnv_csv --expected_matched 32
python scripts/preprocess/hgsvc3/stage2_label_targets_ecole.py --depth_dir $G/read_depths --calls_dir $G/stage1_sample_cnv_csv \
  --targets $G/hglft_genome_64dc_dcbaa0.bed --samples configs/hgsvc3_samples.txt --out_dir $G/Raw_Data --expected_samples 32
python scripts/preprocess/hgsvc3/compare_with_chaisson_arrays.py --new_dir $G/Raw_Data \
  --chaisson_dir $WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy --chaisson_dir $WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy \
  --out_csv $WPCP_OUTPUT_ROOT/revision/analysis/hgsvc3_vs_chaisson_arrays.csv
python scripts/preprocess/make_split_folders.py --raw_dir $G/Raw_Data --samples $H/split_finetune_samples.txt \
  --out_dir $WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy
python scripts/preprocess/make_split_folders.py --raw_dir $G/Raw_Data --samples $H/split_test_samples.txt \
  --out_dir $WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy
```

## 3. Inputs (caches, validation split, ECOLE folders)

```bash
conda activate wpcp
G=$WPCP_DATA_ROOT/reference/hgsvc3/grch38
# default WPCP caches (raw-depth stats token)
INPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
  scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy \
OUTPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
  scripts/preprocess/postchunk/preprocess_raw_data_postchunk_3x30_1000.sh
# ECOLE input for the ablation
INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/raw_labeled_npy INPUT_REPR=ecole \
  scripts/preprocess/postchunk/preprocess_raw_data_postchunk.sh          # -> ecolepos_1000_rawstats
# validation split and the stability caches
scripts/preprocess/hgsvc3/make_validation_split.sh
for x in 1 2 3 4 5; do
  INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20/raw_labeled_npy CHUNK_SIZE=$x Y_BINS=30 \
    scripts/preprocess/postchunk/preprocess_raw_data_postchunk.sh        # -> postchunk_${x}x30_1000_rawstats
done
for y in 10 20 64 none; do
  INPUT_DIR=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20/raw_labeled_npy CHUNK_SIZE=3 Y_BINS=$y \
    scripts/preprocess/postchunk/preprocess_raw_data_postchunk.sh        # -> postchunk_3x${y}_1000_rawstats
done
# ECOLE fine-tuning folders (front padding)
RAW_DIR=$G/Raw_Data FINETUNE_OUTPUT=$G/Finetune_ecole_frontpad TEST_OUTPUT=$G/Test_ecole_frontpad \
SUMMARY=$G/split_preprocess_summary.csv scripts/preprocess/hgsvc3/stage4_split_preprocess_hgsvc3.sh
```

## 4. Stability (9 runs; validation split)

```bash
conda activate wpcp
T=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38_train20
for x in 1 2 3 4 5; do
  SEED=1 CS=$x YB=30 TRAIN_DATASET=$T/postchunk_${x}x30_1000_rawstats OUTPUT_DIR=$M RUN_TAG=stab-x${x}-y30 \
    scripts/train/train_wpcp.sh
done
for y in 10 20 64 none; do
  SEED=1 CS=3 YB=$y TRAIN_DATASET=$T/postchunk_3x${y}_1000_rawstats OUTPUT_DIR=$M RUN_TAG=stab-x3-y${y} \
    scripts/train/train_wpcp.sh
done
```

## 5. Seeds (10 runs)

```bash
conda activate wpcp
for s in 1 2 3 4 5; do
  SEED=$s TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
    OUTPUT_DIR=$M RUN_TAG=wpcp-hgsvc3-s$s scripts/train/train_wpcp.sh
  SEED=$s ECOLE_BASE_MODEL=$WPCP_CHECKPOINT_ROOT/ecole/ecole_base/ecole_model.pt \
    TRAIN_DATASET=$WPCP_DATA_ROOT/reference/hgsvc3/grch38/Finetune_ecole_frontpad \
    OUTPUT_DIR=$M RUN_TAG=ecoleft-hgsvc3-s$s scripts/train/train_ecole_ft.sh
done
```

## 6. WPCP-EXPERT

```bash
conda activate wpcp
SEED=1 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
  OUTPUT_DIR=$M RUN_TAG=wpcp-expert-s1 scripts/train/train_wpcp.sh
```

## 7. CLIP re-fine-tuning (2 runs)

```bash
conda activate wpcp
SEED=1 CLIP_EPOCH=3 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats \
  OUTPUT_DIR=$M RUN_TAG=clip-wpcp-expert-s1 scripts/train/train_wpcp_clip_init.sh
SEED=1 CLIP_EPOCH=3 TRAIN_DATASET=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats \
  OUTPUT_DIR=$M RUN_TAG=clip-wpcp-hgsvc3-s1 scripts/train/train_wpcp_clip_init.sh
```

## 8. Ablation (4 runs)

```bash
conda activate wpcp
F=$WPCP_DATA_ROOT/finetune/hgsvc3_grch38
SEED=1 INPUT_REPR=ecole TRAIN_DATASET=$F/ecolepos_1000_rawstats OUTPUT_DIR=$M RUN_TAG=abl-nowindow-s1 scripts/train/train_wpcp.sh
SEED=1 TOKENIZER=linear TRAIN_DATASET=$F/postchunk_3x30_1000_rawstats OUTPUT_DIR=$M RUN_TAG=abl-linear-s1 scripts/train/train_wpcp.sh
SEED=1 INCLUDE_EXTREME=0 TRAIN_DATASET=$F/postchunk_3x30_1000_rawstats OUTPUT_DIR=$M RUN_TAG=abl-nostats-s1 scripts/train/train_wpcp.sh
SEED=1 INPUT_REPR=ecole TOKENIZER=linear INCLUDE_EXTREME=0 TRAIN_DATASET=$F/ecolepos_1000_rawstats \
  OUTPUT_DIR=$M RUN_TAG=abl-ecolebase-s1 scripts/train/train_wpcp.sh
```

## 9. Prediction and scoring

```bash
conda activate wpcp
declare -A TEST=( [hgsvc3]=$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy
                  [chaisson]=$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy
                  [hgsvc3_val5]=$WPCP_DATA_ROOT/val/hgsvc3_grch38_val5/raw_labeled_npy )

wpcp_run() {  # benchmark tag [switch variables...]
  local b=$1 t=$2; shift 2
  env SEED=0 "$@" MODEL_PATH="$(ls $M/$t/*/*20ep.pt)" TEST_DATASET="${TEST[$b]}" PREDICTION_DIR=$P/$b/$t \
    scripts/test/predict_wpcp.sh
  env RAW_DATA_DIR="${TEST[$b]}" PREDICTIONS_DIR=$P/$b/$t RUN_LABEL=20 OUTPUT_CSV=$S/$b/$t.csv \
    FILL_SUMMARY_CSV=$S/$b/$t.fill.csv scripts/evaluate/evaluate_wpcp.sh
}
ecole_run() {  # benchmark tag checkpoint
  local b=$1 t=$2 ckpt=$3
  SEED=0 MODEL_PATH=$ckpt TEST_DATASET="${TEST[$b]}" PREDICTION_DIR=$P/$b/$t scripts/test/predict_ecole.sh
  RAW_DATA_DIR="${TEST[$b]}" PREDICTIONS_DIR=$P/$b/$t RUN_LABEL=20 OUTPUT_CSV=$S/$b/$t.csv \
    FILL_SUMMARY_CSV=$S/$b/$t.fill.csv scripts/evaluate/evaluate_ecole.sh
}

# stability: scored on the validation donors
for x in 1 2 3 4 5; do wpcp_run hgsvc3_val5 stab-x${x}-y30 CS=$x YB=30; done
for y in 10 20 64 none; do wpcp_run hgsvc3_val5 stab-x3-y${y} CS=3 YB=$y; done
# seeds
for s in 1 2 3 4 5; do
  wpcp_run hgsvc3 wpcp-hgsvc3-s$s
  ecole_run hgsvc3 ecoleft-hgsvc3-s$s $M/ecoleft-hgsvc3-s$s/ecole_finetuned_20ep.pt
done
# Chaisson models and CLIP
wpcp_run chaisson wpcp-expert-s1
wpcp_run chaisson clip-wpcp-expert-s1
wpcp_run hgsvc3 clip-wpcp-hgsvc3-s1
# ablation
wpcp_run hgsvc3 abl-nowindow-s1 INPUT_REPR=ecole
wpcp_run hgsvc3 abl-linear-s1 TOKENIZER=linear
wpcp_run hgsvc3 abl-nostats-s1 INCLUDE_EXTREME=0
wpcp_run hgsvc3 abl-ecolebase-s1 INPUT_REPR=ecole TOKENIZER=linear INCLUDE_EXTREME=0
# published ECOLE checkpoints on both test sets
for b in hgsvc3 chaisson; do
  ecole_run $b ecole-base $WPCP_CHECKPOINT_ROOT/ecole/ecole_base/ecole_model.pt
  ecole_run $b ecoleft-expert $WPCP_CHECKPOINT_ROOT/ecole/ecole_ft/ecole_ft_expert/ecole_ft_expert_model.pt
done
```

Conventional baselines (rerun on the GRCh38 BAMs; see [baseline_callers.md](baseline_callers.md)):

```bash
export BASELINE_BAM_DIR=$WPCP_ALIGN_ROOT/bam
export REFERENCE_FASTA=$WPCP_ALIGN_ROOT/reference/GRCh38_full_analysis_set_plus_decoy_hla.fa
for b in hgsvc3 chaisson; do
  export BASELINE_REFERENCE_SAMPLES=$WPCP_DATA_ROOT/baselines/metadata/$b/reference_samples.txt
  conda activate exomedepth; BENCHMARK=$b scripts/baselines/run_exomedepth.sh
  conda activate cnvkit;     BENCHMARK=$b PROCESSES=8 scripts/baselines/run_cnvkit.sh
  conda activate wpcp
  for tool in exomedepth cnvkit; do
    BENCHMARK=$b TOOL=$tool scripts/baselines/project_baseline_calls_to_standard.sh
    BENCHMARK=$b TOOL=$tool OUTPUT_CSV=$S/$b/$tool.csv FILL_SUMMARY_CSV=$S/$b/$tool.fill.csv \
      scripts/baselines/evaluate_baseline_calls.sh
  done
done
```

## 10. Analyses

```bash
conda activate wpcp
D=$WPCP_DATA_ROOT; G=$D/reference/hgsvc3/grch38; A=$WPCP_OUTPUT_ROOT/revision/analysis; mkdir -p $A
# (a) label counts per donor and per set (Table S1, construction table, old vs new HGSVC3 arrays)
python scripts/analysis/label_counts.py \
  --set hgsvc3_train=$D/finetune/hgsvc3_grch38/raw_labeled_npy --set hgsvc3_test=$D/test/hgsvc3_grch38/raw_labeled_npy \
  --set hgsvc3_train20=$D/finetune/hgsvc3_grch38_train20/raw_labeled_npy --set hgsvc3_val5=$D/val/hgsvc3_grch38_val5/raw_labeled_npy \
  --set chaisson_train=$D/finetune/chaisson/raw_labeled_npy --set chaisson_test=$D/test/chaisson/raw_labeled_npy \
  --set hgsvc3_submitted_train=$D/finetune/hgsvc3/raw_labeled_npy --set hgsvc3_submitted_test=$D/test/hgsvc3/raw_labeled_npy \
  --out $A/label_counts.csv
# (b) Table 1 on the new arrays; acceptance check: the submitted arrays reproduce the paper's Table 1
python scripts/analysis/length_distribution.py \
  --dataset HGSVC3=$D/finetune/hgsvc3_grch38/raw_labeled_npy,$D/test/hgsvc3_grch38/raw_labeled_npy \
  --dataset Chaisson=$D/finetune/chaisson/raw_labeled_npy,$D/test/chaisson/raw_labeled_npy \
  --out $A/table1_lengths.csv --latex $A/table1_lengths.tex
python scripts/analysis/length_distribution.py \
  --dataset HGSVC3_submitted=$D/finetune/hgsvc3/raw_labeled_npy,$D/test/hgsvc3/raw_labeled_npy \
  --dataset Chaisson=$D/finetune/chaisson/raw_labeled_npy,$D/test/chaisson/raw_labeled_npy \
  --out $A/table1_lengths_submitted.csv
# (d) ECOLE-FT-EXPERT reconciliation with the ECOLE paper (predictions before filling)
python scripts/analysis/ecole_protocol_rescore.py --predictions_dir $P/chaisson/ecoleft-expert \
  --raw_data_dir $D/test/chaisson/raw_labeled_npy --out $A/chaisson
# (e) HGSVC3 VCF and construction counts
python scripts/analysis/hgsvc3_vcf_counts.py --vcf $D/reference/hgsvc3/variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz \
  --samples $D/reference/hgsvc3/split_finetune_samples.txt $D/reference/hgsvc3/split_test_samples.txt \
  --overlap_cases $G/Raw_Data/overlap_cases.csv --build_summary $G/Raw_Data/summary.csv \
  --chaisson_check $A/hgsvc3_vs_chaisson_arrays.csv --targets $G/hglft_genome_64dc_dcbaa0.bed --out $A/hgsvc3
```

The fill counts of every scored run are written by the evaluators (`FILL_SUMMARY_CSV`, block 9).

## 11. Tables and figures

```bash
conda activate wpcp
T=$WPCP_OUTPUT_ROOT/revision/tables; F=$WPCP_OUTPUT_ROOT/revision/figures
python scripts/analysis/make_runs_manifest.py --models $M --predictions $P --metrics $S --out $T/runs_manifest.csv --require_all
python scripts/analysis/aggregate_results.py --manifest $T/runs_manifest.csv --out_dir $T
python scripts/figures/plot_benchmarks.py --chaisson $T/table_chaisson.csv --hgsvc3 $T/table_hgsvc3.csv --out $F/fig3_benchmarks
python scripts/figures/plot_stability.py --table $T/table_stability.csv --out $F/fig_stability
python scripts/figures/plot_clip.py --table $T/table_clip.csv --out $F/fig_clip      # fig_clip_chaisson.*, fig_clip_hgsvc3.*
```

Outputs: `table_{chaisson,hgsvc3,per_seed,ablation,stability,fill,timing,clip}.{csv,tex}`, `environment_check.csv`
(the script stops if runs used different torch / CUDA / GPU / driver, unless `--allow_mixed_env`), and the
figures `fig3_benchmarks`, `fig_stability`, `fig_clip_chaisson`, `fig_clip_hgsvc3` (`.pdf` and `.png`).
