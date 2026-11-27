# ECOLE Checkpoints

ECOLE model checkpoints. `ecole_base/ecole_model.pt` (ECOLE) and `ecole_ft/ecole_ft_expert/ecole_ft_expert_model.pt`
(ECOLE-FT-EXPERT) are the published checkpoints. `ecole_ft/ecole_ft_hgsvc3/` is the ECOLE-FT-HGSVC3 model of the
submitted version: it was fine-tuned on end-padded inputs from the submitted HGSVC3 arrays and is retrained in
the revision (front padding, GRCh38 HGSVC3; see the README, section 8).

```text
ecole_base/ecole_model.pt
ecole_ft/ecole_ft_expert/ecole_ft_expert_model.pt
ecole_ft/ecole_ft_hgsvc3/ecole_ft_train-hgsvc3_20ep.pt
```
