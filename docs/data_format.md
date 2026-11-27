# Data Format

WPCP uses two data layouts because training and prediction need different access patterns.

## Raw Labeled Arrays

Raw labeled arrays are sample-level `.npy` files named:

```text
SAMPLE_labeled_data.npy
```

Each row has six fields:

```text
[sample, chromosome, start, end, read_depth_sequence, label]
```

Accepted labels are:

```text
<NO-CALL>
<DUP>
<DEL>
```

This layout is used for prediction and metric evaluation because it preserves sample identity and genomic coordinates.

Both benchmarks (Chaisson, built by ECOLE, and the GRCh38 HGSVC3 rebuild) follow ECOLE's convention
(see [benchmark_construction.md](benchmark_construction.md)):

- `start`/`end` are the target coordinates trimmed to the first and last covered base;
- bases with zero coverage are absent from `read_depth_sequence` (it can have gaps);
- a target without any covered base has an empty array;
- rows are ordered by chromosome string sort (chr1, chr10, …, chrX, chrY), then target-file order;
- the number of rows per donor can differ (a chromosome without depth, typically chrY, is absent).

## Postchunk Training Dataset

Training uses class-folder datasets:

```text
postchunk_3x30_1000/
  nocall/
  duplication/
  deletion/
```

Each saved `.npy` example is a preprocessed model input. The read-depth sequence has already been target-wise quantized, chunked, filtered by postchunk length, and padded to `max_tokens=1000`.

The default operating point is:

```text
chunk_size = 3
y_bins = 30
max_tokens = 1000
```

## Why Training And Test Layouts Differ

Training reads many independent examples and benefits from class-folder organization.

Prediction reads complete sample-level raw arrays so output rows can be matched back to chromosome, start, and end coordinates. This allows skipped or missing model predictions to be handled during metric computation without losing target identity.


## Projected Baseline Prediction CSVs

Conventional callers such as ExomeDepth and CNVkit emit genomic CNV intervals rather than one prediction per raw exon row. For benchmark comparison, their native calls are projected onto the raw labeled array coordinates and written as CSV files with this schema:

```text
chr,start,end,predicted_label,ground_truth_label
```

Accepted prediction labels are:

```text
NO-CALL
DUP
DEL
```

These CSVs are evaluated with the same coordinate-matching metric code used for WPCP and ECOLE predictions. Precomputed ExomeDepth and CNVkit projected CSVs are available under `$WPCP_DATA_ROOT/baselines/{benchmark}/{tool}/standard_predictions/baseline_1ep/`.
