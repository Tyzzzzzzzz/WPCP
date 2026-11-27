# ECOLE Checkpoints

| File | Model in the paper | Source |
|---|---|---|
| `ecole_base/ecole_model.pt` | ECOLE | the checkpoint released with ECOLE |
| `ecole_ft/ecole_ft_expert/ecole_ft_expert_model.pt` | ECOLE-FT-EXPERT | the checkpoint released with ECOLE |
| `ecole_ft/ecole_ft_hgsvc3/ecole_ft_train-hgsvc3_20ep.pt` | ECOLE-FT-HGSVC3 (seed 1) | fine-tuned from ECOLE with `scripts/train/train_ecole_ft.sh`, run tag `ecoleft-hgsvc3-s1`, on `reference/hgsvc3/grch38/Finetune_ecole_frontpad` (front-padded like ECOLE's prediction input) |

Commands: `docs/reproduction_commands.md`, blocks 3 and 5.
