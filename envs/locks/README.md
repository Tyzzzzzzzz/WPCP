# Lock files

These files record the exact environments used to produce the paper's results. They are made on
the server after the four environments are created and pass `scripts/env/check_env.py`
(see `docs/environments.md`):

| File | Made with |
|---|---|
| `wpcp.server.yml` | `conda env export -n wpcp` (includes the pip section) |
| `hgsvc3_build.server.txt` | `conda list -n hgsvc3_build --explicit` |
| `cnvkit.server.txt` | `conda list -n cnvkit --explicit` |
| `exomedepth.server.txt` | `conda list -n exomedepth --explicit` |

The pinned environment files (`environment.yml`, `envs/*.yml`) are the source of truth for creating
an environment; these lock files show what was actually installed.

## Linux package records

The server locks target Linux x86_64. Explicit package lists include SHA256 archive hashes.
The WPCP YAML preserves the Conda metadata pins alongside its pip section. The Conda `tzdata`
database and Python `tzdata` distribution contain separate files, so both entries are recorded.
`setuptools=81.0.0` supplies `pkg_resources`, required by TensorBoard 2.18.0 startup.

## Bioconductor data payload

`exomedepth.supplementary_data.json` records the source URL, size, MD5, and SHA256 of the
GenomeInfoDbData 1.2.13 archive. This data payload is required in addition to the Conda packages;
make the verified archive available to the Bioconductor data-package post-link hook when
creating the environment.
