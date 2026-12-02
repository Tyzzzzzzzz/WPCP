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

Both benchmarks (released Chaisson and HGSVC3 built on GRCh38 by this repository) use the released-array convention
(see [benchmark_construction.md](benchmark_construction.md)):

- input targets are zero-based, half-open BED intervals; for nonempty arrays, saved `start`/`end`
  are zero-based **inclusive** first/last covered positions;
- bases with zero coverage are absent from `read_depth_sequence` (it can have gaps);
- a target without any covered base has an empty array and retains its original half-open BED
  coordinates (check emptiness before interpreting the saved end);
- rows are ordered by chromosome string sort (chr1, chr10, …, chrX, chrY), then target-file order;
- the number of rows per donor can differ (a chromosome without depth, typically chrY, is absent).

## Postchunk Training Dataset

Training uses class-folder datasets:

```text
postchunk_3x30_1000_rawstats/
  nocall/
  duplication/
  deletion/
```

Each saved `.npy` example is one target, stored as a single float32 row of width `max_tokens + 9`
(`cache_format = postchunk_rawstats_v2`, written by `scripts/preprocess/postchunk/preprocess_raw_data_postchunk.py`
with the functions in `src/wpcp/features.py`):

```text
[ tokens padded with -1 to max_tokens | raw_min, raw_max, raw_mean, raw_var | 0, 0, end, start, chr_int ]
```

- **Tokens**: the read-depth sequence quantised per target into `y_bins` levels (min-max), averaged over
  `chunk_size` points, filtered by postchunk length (more than `max_tokens` tokens → skipped) and padded with −1.
- **Stats token**: `[min, max, mean, var]` (population variance) of the target's **raw** read depth, with no
  other transformation; the model embeds it with `extreme_to_embedding` (`--include_extreme`). Prediction
  computes the same four numbers from the raw test arrays.
- **Metadata**: the last five values; `chr_int` uses 1–22, 23 = chrY, 24 = chrX.

A cache of another layout (width `max_tokens + 5`, without the stats token) is rejected with an error; rebuild it.

Other settings use the same layout in folders named `postchunk_{chunk_size}x{y_bins}_{max_tokens}_rawstats`
(`y_bins` may be `none`: continuous scaling) and, for ECOLE's input (raw per-position depth, at most 1000
positions; ablation only), `ecolepos_1000_rawstats`.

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
