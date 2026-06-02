# ExomeDepth Baseline Adapter

`run_exomedepth.R` runs ExomeDepth on benchmark target BEDs and indexed BAMs, then writes per-sample native CNV calls. It includes sex-aware autosome, chrX, and chrY handling for `CHROMOSOMES=all`.

Use `scripts/baselines/run_exomedepth.sh` from the repository root instead of calling this R script directly.
