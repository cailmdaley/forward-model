# Development

## Set up the environment

`narcissus` needs Python 3.11 or later. On a machine with internet access:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core plus the reference codes: GLASS, CAMB, healpy, pytest, matplotlib
pip install -e ".[theory]"         # cloelib power spectra
pip install -e ".[pixel,measure]"  # GalSim, astropy, fitsio for rendering, injection and measurement
pip install -e ".[jax-galsim]"     # the optional differentiable renderer
```

`ducc0` must be 0.42.0 or later.
Every test and validation script turns on `jax_enable_x64`; do the same in your own scripts, and keep large data arrays in `float32` where precision allows.

**On Alliance clusters** (Narval, Nibi), compute nodes have no internet, so install everything from the login node:

```bash
module load python/3.12.4 arrow
virtualenv --no-download .venv && source .venv/bin/activate
pip install --no-index --upgrade pip
pip install --no-index -e ".[dev,pixel,measure]"    # from the Alliance wheelhouse
```

Packages the wheelhouse lacks come from PyPI, still installed on the login node.

Three things need care there.

- **`cloelib`.** Its package metadata lists development tools that do not build on the cluster, so install it without dependencies: `hatchling` and `hatch-vcs` from the wheelhouse (`--no-index`), then `interpax`, `cosmopower-jax` and `jaxkd` from PyPI, then `pip install --no-deps --no-build-isolation git+https://github.com/cailmdaley/cloelib.git@cmbx`. Its emulator weights (`.npz` files) download on first use: run one `theory` call on the login node, or copy them into `cloelib/cosmology/emulator-data-jax/`, before computing offline.
- **HEALPix pixel weights.** The HEALPix transforms use the pixel-weight files healpy distributes. Put them in a directory and point `HEALPY_DATAPATH` at it (the Slurm launchers default to `.healpy_data` in the repository root); the astropy download cache is also searched.
- **JAX-GalSim** needs GalSim 2.8.5 or later (the Alliance wheelhouse's 2.6.1 lacks `GalSimFFTSizeWarning`) and `equinox` 0.13.8 or later, both from PyPI. GPU JAX uses the wheelhouse's `jax` 0.10.2 with `jax_cuda12_plugin` 0.10.2 and `module load cuda/12.6`, in a separate virtual environment.

## Run tests and scripts through Slurm

JAX compilation does not run on the login nodes. Submit everything from the repository root with your own account:

```bash
sbatch --account=<account> slurm/run_tests.sh                       # the whole suite: 8 CPUs, 32G, 30 min
sbatch --account=<account> slurm/run_tests.sh tests/test_sht.py     # or a subset
sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=00:45:00 \
       slurm/run.sh python scripts/validate_theory.py               # any command
```

Both launchers load `python/3.12.4 arrow`, activate `VENV` (default `.venv`), put `src/` on `PYTHONPATH`, match the thread counts to the allocation, and log to `logs/`.
Override with `--export=ALL,VENV=<path>,HEALPY_DATAPATH=<path>`; for a GPU, add `--gpus=a100_1g.5gb:1` and `MODULES="python/3.12.4 cuda/12.6"` with a GPU virtual environment.
Tests that need real UNIONS data or SWarp skip where those are absent.
[`scripts/README.md`](https://github.com/cailmdaley/narcissus/blob/main/scripts/README.md) lists every validation and benchmark script and the page it feeds; each page gives the `sbatch` command and resources that produced its numbers.

## Add a tool

A tool is a plain function with explicit inputs (including random keys or latent arrays) and outputs; skip configuration layers and defensive code.
It lives in a module of the subpackage for its stage of the forward model ([package layout](design.md#package-layout)); add the module to that subpackage's `__init__.py`, which loads it on first use so its dependencies stay optional.
Before anyone relies on it, check it against something real (an established code, an analytic result or data), put the script that does so in `scripts/` as `validate_<tool>.py`, and write its page in `docs/tools/` with the four parts every tool page has: what it does, use it, checked against, limits.
Then add it to its stage in the tool tables of `README.md`, the list in [`docs/index.md`](index.md) and the navigation in `mkdocs.yml`; the API reference picks it up from its docstrings.
Tests are welcome but never block a push.

## Build the documentation

```bash
pip install -e ".[docs]"
mkdocs build --strict    # or: mkdocs serve
```

The API reference is read from the docstrings without importing the package, so the build needs none of its dependencies.

## Figures

Every figure uses the repository style:

```python
import matplotlib.pyplot as plt
plt.style.use("docs/assets/narcissus.mplstyle")
```

Let series take the style's colour order (`C0` to `C5`: teal, orange, indigo, saffron, plum, green) rather than choosing colours, and set no fonts or sizes in the script.
Figures go in `docs/figures/`; the numbers behind them go in `results/`, so a figure can be re-plotted without rerunning the computation.
