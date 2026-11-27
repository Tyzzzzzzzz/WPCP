# Environments

All work uses four pinned conda environments. Every version is fixed in the environment files, so
the environments solve the same way today and later, and `scripts/env/check_env.py` verifies an
environment against its file before any run.

| Name | File | Used by | Where |
|---|---|---|---|
| `wpcp` | `environment.yml` | all Python work: preprocessing, WPCP and ECOLE training and prediction, evaluation, analysis, plots, tests | server (GPU); Mac (CPU, optional, for tests) |
| `hgsvc3_build` | `envs/hgsvc3_build_env.yml` | stage 0: download, CRAM → BAM, sambamba depth (HGSVC3 build; also the BAMs of the Chaisson baselines) | server only (Linux) |
| `cnvkit` | `envs/cnvkit_env.yml` | CNVkit baseline | server |
| `exomedepth` | `envs/exomedepth_env.yml` | ExomeDepth baseline | server |

Pinned versions in `wpcp`: Python 3.10, torch 2.5.1, torchvision 0.20.1, numpy 1.26.4, pandas 2.2.3,
scipy 1.14.1, scikit-learn 1.5.2, matplotlib 3.9.4, einops 0.8.0, tqdm 4.67.1, PyYAML 6.0.2,
tensorboard 2.18.0, pytest 8.3.4, plus the packages used only by the CLIP pretraining code
(`src/pretraining/clip`). `hgsvc3_build` pins sambamba 0.6.6 (bioconda build 2, the version and build
ECOLE used), samtools 1.21 and htslib 1.21. `cnvkit` uses CNVkit 0.9.8 with samtools 1.21 and bedtools
2.31.1; `exomedepth` uses ExomeDepth 1.1.18 on R 4.4.

The optional package `local-attention` is not installed: the WPCP Performer never uses local
attention heads, and its import is optional.

`scripts/baselines/run_cnvkit.sh` (`mapfile`) and block 9 of `docs/reproduction_commands.md` (an associative
array) need bash ≥ 4. macOS's `/bin/bash` is 3.2, so run those on Linux or with a newer bash. The other
scripts also run on bash 3.2.

## Create the environments

```bash
conda env create -f environment.yml                 && conda run -n wpcp pip check
conda env create -f envs/hgsvc3_build_env.yml
conda env create -f envs/cnvkit_env.yml
conda env create -f envs/exomedepth_env.yml
```

`mamba env create` is equivalent and faster. `pip check` must report no broken requirements.

### GPU driver

torch 2.5.1 from PyPI bundles CUDA 12.4 and needs an NVIDIA driver ≥ 525.60.13 (`nvidia-smi` shows the
driver version). With an older driver, after creating `wpcp`:

```bash
conda activate wpcp
pip install --force-reinstall torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
```

On macOS the same `environment.yml` installs the CPU build (enough for the unit tests).

## Check an environment

```bash
conda run -n wpcp         python  scripts/env/check_env.py --env wpcp --require_gpu
conda run -n hgsvc3_build python3 scripts/env/check_env.py --env hgsvc3_build   # uses the system python3
conda run -n cnvkit       python  scripts/env/check_env.py --env cnvkit
conda run -n exomedepth   python3 scripts/env/check_env.py --env exomedepth
```

The script reads the expected versions from the environment file itself and checks:

- every pip `==` pin against the installed version, and every conda pin (`name=version`,
  `name=version=build`, or a range such as `numpy<2`) against `$CONDA_PREFIX/conda-meta`;
- `wpcp`: Python 3.10.x, numpy < 2, the CUDA and cuDNN versions, GPU name, compute capability and driver
  (`--require_gpu` makes a missing GPU a failure), a forward pass of the WPCP and ECOLE models on a random
  batch, and that every file under `checkpoints/` loads with the repo's own loaders (WPCP and ECOLE
  checkpoints with `strict=True`; the CLIP checkpoints through `initialize_from_clip`);
- `hgsvc3_build`: sambamba 0.6.6, samtools 1.21 with htslib 1.21 and `libcurl=yes`, and that `wget`,
  `md5sum` and `sha256sum` run;
- `cnvkit`: CNVkit 0.9.8, Python 3.9, numpy < 2, pandas < 2, and R `library(DNAcopy)`;
- `exomedepth`: ExomeDepth 1.1.18 and R `library(Rsamtools)`.

It prints a table, writes `env_report_<env>.json` (or `--out PATH`), and exits with code 1 if any check
fails. Outside the `wpcp` checks it uses only the Python standard library.

## Lock files

The exact environments used for the paper's results are saved in `envs/locks/` after the environments
are created and checked on the server:

```bash
conda env export -n wpcp > envs/locks/wpcp.server.yml        # includes the pip section
conda list -n hgsvc3_build --explicit > envs/locks/hgsvc3_build.server.txt
conda list -n cnvkit --explicit > envs/locks/cnvkit.server.txt
conda list -n exomedepth --explicit > envs/locks/exomedepth.server.txt
```

An explicit list can recreate the same conda environment with
`conda create -n <name> --file envs/locks/<name>.server.txt`.

## Checkpoint loading

Every `torch.load` in `src/` and `scripts/` passes `weights_only=False` explicitly. torch 2.6 changed
the default to `weights_only=True`, which cannot load the CLIP checkpoints (they contain numpy objects).
All loaded files are the repo's own checkpoints or outputs of our own training runs.
