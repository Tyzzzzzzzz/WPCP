# ECOLE Baseline Notice

Files in this directory are adapted from the ECOLE codebase and local reproduction workflow for benchmark comparison with WPCP.

The adapted release code keeps the ECOLE model, fine-tuning, prediction, and benchmark evaluation paths needed for the paper benchmark. ECOLE is used as the closest published neural WES CNV baseline and should be credited when using this baseline code.

## Changes in the revision

- `create_dataset.py` was removed. It was not used by any script, and it padded the input after the
  metadata (the model would have read -1 as chromosome, start and end). ECOLE fine-tuning data are built
  by `scripts/preprocess/hgsvc3/stage4_split_preprocess_hgsvc3.py` (HGSVC3) and
  `scripts/preprocess/chaisson/preprocess_raw_data.py` (Chaisson), both through `build_ecole_input` in
  `ecole_inputs.py`, which front-pads exactly as ECOLE's own training and prediction code.
- `ecole_inputs.py` (numpy only) holds `convert_chr_to_integer`, `pad_one_pre` and `build_ecole_input`;
  `ecole_epoch_common.py` imports them from there. `EcoleFolderDataset` rejects end-padded training files.
