# CLIP Pretraining Checkpoints

This directory contains the optional paired WES/WGS pretraining checkpoints used by `scripts/train/train_wpcp_clip_init.sh`.

Expected filenames:

```text
epoch1.pt
epoch2.pt
epoch3.pt
```

Select one checkpoint during fine-tuning with:

```bash
CLIP_EPOCH=3 scripts/train/train_wpcp_clip_init.sh
```

The wrapper reads `checkpoints/clip_pretrain/epoch${CLIP_EPOCH}.pt` by default; set `INIT_FROM=...` to use another file.
