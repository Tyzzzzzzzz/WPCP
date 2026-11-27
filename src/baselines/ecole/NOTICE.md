# ECOLE Baseline Notice

Files in this directory are adapted from the ECOLE codebase and local reproduction workflow for benchmark comparison with WPCP.

The adapted release code keeps the ECOLE model, fine-tuning, prediction, and benchmark evaluation paths needed for the paper benchmark. ECOLE is used as the closest published neural WES CNV baseline and should be credited when using this baseline code.

## Differences from the ECOLE code

- Fine-tuning examples are built by `build_ecole_input` (`ecole_inputs.py`), which is used by
  `scripts/preprocess/hgsvc3/stage4_split_preprocess_hgsvc3.py` (stage 4) and
  `scripts/preprocess/chaisson/preprocess_raw_data.py`. It front-pads with −1 exactly like ECOLE's prediction
  input (`[-1 … | depth | 0, 0, end, start, chr]`).
- `EcoleFolderDataset` (`ecole_epoch_common.py`) accepts only front-padded files.
- ECOLE's `create_dataset.py` is not included.
- `ecole_inputs.py` (numpy only) holds `convert_chr_to_integer`, `pad_one_pre` and `build_ecole_input`.
- Training (`train_ecole_ft.py`) and prediction (`predict.py`) take `--seed`. Prediction keeps the trained
  Performer projection (no redraw), so it is deterministic.
- `local_attention.py` is a minimal stub: ECOLE configures the Performer with `local_heads=0`, so local
  attention is never built.
