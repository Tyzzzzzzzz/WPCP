# Benchmark Construction

WPCP benchmark data is organized around raw labeled exon arrays and derived postchunk training datasets.

## Chaisson

Chaisson benchmark inputs are raw labeled exon arrays in WPCP format:

```text
[sample, chromosome, start, end, read_depth_sequence, label]
```

The fine-tuning split is converted into postchunk class folders for training. The held-out test split remains as raw per-sample arrays for prediction and coordinate-aware metric computation.

## HGSVC3

HGSVC3 construction follows four stages:

1. Convert the multi-sample HGSVC3 SV VCF into per-sample structural-variant interval CSVs.
2. Project per-sample intervals onto the 1KG exome target BED.
3. Join projected labels with matching WES read-depth arrays to create raw labeled `.npy` files.
4. Split samples into fine-tuning and test sets, then create postchunk class folders for the fine-tuning split.

HGSVC3 label projection uses:

```text
DEL -> <DEL>
INS -> <DUP>
no overlap -> <NO-CALL>
```

The HGSVC3 preprocessing scripts are under:

```text
scripts/preprocess/hgsvc3/
```
