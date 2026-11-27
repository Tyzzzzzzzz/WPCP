# Lock files

These files record the exact environments used to produce the revision results. They are made on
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
