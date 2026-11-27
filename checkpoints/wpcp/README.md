# WPCP Checkpoints

The four WPCP models reported in the paper (20 epochs, x_chunk 3, y_bins 30, 1000 tokens, statistics token from the
raw read depth). Each folder also holds the run's `run_config.json` (all settings, the seed and the environment) and
`timing_train.json`.

| File | Model in the paper | Run tag | Training data |
|---|---|---|---|
| `nopretrained/chaisson/no-pretrain_postchunk1000_3x30y20ep.pt` | WPCP-EXPERT | `wpcp-expert-s1` | `finetune/chaisson/postchunk_3x30_1000_rawstats` |
| `nopretrained/hgsvc3/no-pretrain_postchunk1000_3x30y20ep.pt` | WPCP-HGSVC3 (seed 1) | `wpcp-hgsvc3-s1` | `finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats` |
| `clip_pretrained/chaisson/clipped_postchunk1000_3x30y20ep.pt` | CLIP-pretrained WPCP-EXPERT | `clip-wpcp-expert-s1` | as WPCP-EXPERT, initialised from `clip_pretrain/epoch3.pt` |
| `clip_pretrained/hgsvc3/clipped_postchunk1000_3x30y20ep.pt` | CLIP-pretrained WPCP-HGSVC3 | `clip-wpcp-hgsvc3-s1` | as WPCP-HGSVC3, initialised from `clip_pretrain/epoch3.pt` |

Commands: `docs/reproduction_commands.md`, blocks 5–7.
