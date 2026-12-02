# Changelog

## v1.1 — unreleased
Code and data of the revised manuscript.

### Benchmarks
- The A9 NA19239 chr22 mini-build exposed a coordinate discrepancy between the copied ECOLE loop
  and the released Chaisson arrays. Sambamba 0.6.6 emits zero-based POS; stage 2 now uses
  `maps[POS]` with `max(POS)+1` allocation, half-open BED selection, and inclusive saved covered
  endpoints. This corrects A1's instruction to copy `POS-1` literally. A read-only reconstruction
  reproduced all 4,098 released chr22 rows, including 50 without matching coordinates in the
  failed build. The official comparison must still pass after the correction; other donors and
  chromosomes require the planned validation. The historical producer of the released arrays
  remains unknown, and the vendored ECOLE script is preserved. Tests now use an independent
  sparse reference and explicit boundary cases. `num_trimmed` counts actual coverage clipping,
  excluding the conversion from an exclusive BED end to an inclusive saved end.
- HGSVC3 is built from source on GRCh38 (`scripts/preprocess/hgsvc3/`, `docs/benchmark_construction.md`): IGSR GRCh38
  exome alignments of the 32 donors, ECOLE's GRCh38 target file, sambamba 0.6.6 read depth and ECOLE's labelling
  convention, the same procedure as the Chaisson benchmark. In v1.0 the HGSVC3 targets and read depth were on GRCh37
  while the calls were on GRCh38, so labels were placed on the wrong targets. New folders: `finetune/hgsvc3_grch38`,
  `test/hgsvc3_grch38`, `reference/hgsvc3/grch38`. The v1.0 folders (`finetune/hgsvc3`, `test/hgsvc3`) and the scripts
  that made them (`stage2_project_to_exome_targets.py`, `stage3_make_raw_labeled_npy.py`) are not part of v1.1; they
  remain in v1.0.
- Stage 1 of the HGSVC3 build (`stage1_vcf_to_per_sample_cnv_csv.py`) takes the donor list with `--samples`
  (required); the v1.0 `--npy_dir` mode, which matched VCF samples against the pretraining WES folder, is removed.
- A fixed 20/5 validation split of the HGSVC3 training donors for the x_chunk / y_bins stability experiment.
- ExomeDepth and CNVkit are run on both benchmarks from the GRCh38 alignments (`configs/*_grch38_exome_crams.tsv`);
  the precomputed baseline outputs are replaced.

### Model, training and prediction
- The statistics token is computed from the raw read depth of each target (v1.0: from the binned tokens). Cache layout
  `postchunk_rawstats_v2` in `*_rawstats` folders; caches without the statistics token are rejected.
- ECOLE fine-tuning examples are front-padded like ECOLE's prediction input (v1.0: end-padded); `*_frontpad` folders.
  ECOLE's unused `create_dataset.py` is removed.
- Model switches for the ablation and the grid (`TOKENIZER`, `INPUT_REPR`, `INCLUDE_EXTREME`, `YB=none`). The model
  classes are defined once, in `src/wpcp/model.py` (v1.0: in `train.py`, with a copy in `predict.py`). Defaults give
  the v1.0 architecture.
- `--seed` for every WPCP and ECOLE training and prediction script. Prediction keeps the trained Performer projection
  (v1.0 redrew it every 1000 forward calls, also at inference), so predictions are deterministic. `run_config.json`,
  `timing_train.json`, `timing_predict.json`.
- One input path for WPCP training and prediction: the postchunk cache (`--input_format postchunk_cached`) and the
  postchunk transform of the raw test arrays (`--preprocess_mode postchunk`). The v1.0 defaults `legacy_cached` /
  `legacy` (length filter before chunking) and `--original_seq_len` are removed.
- CLIP pretraining wrapper (`train_clip_pretrain.sh`): learning-rate default 5e-5, the setting of the included CLIP
  checkpoints (v1.0: 5e-4). CLIP-initialised fine-tuning reads `checkpoints/clip_pretrain/` by default (v1.0:
  `$WPCP_MODEL_ROOT/clip_pretrain/`). `predict_wpcp.sh` loads CLIP-initialised checkpoints as `cnvcaller` models
  (v1.0 selected the `clip` variant for them).
- Every `torch.load` passes `weights_only=False`, so the checkpoints also load on torch ≥ 2.6.
- All WPCP checkpoints and ECOLE-FT-HGSVC3 retrained.

### Evaluation, analysis and documentation
- Evaluators score one prediction folder (`PREDICTIONS_DIR`) and write fill counts (`FILL_SUMMARY_CSV`).
- Scripts for every table and figure of the paper (`scripts/analysis`, `scripts/figures`); `docs/reproduction_commands.md`.
- Documentation names and links the Hugging Face data release (`tyzzzzzzzz/WPCP_Benchmark_Dataset`).

### Environments
- Four pinned conda environments with lock files (`docs/environments.md`) and `scripts/env/check_env.py`.

## v1.0 — 2026-07-21
Code and data of the submitted manuscript (commit `a5f1179`).
