# Upstream candidates found while benchmarking intrinsic alignments and baryons

Problems in other codes met while installing and running them for the intrinsic-alignment and baryon comparisons. None has been reported upstream.

- **GLASS 2026.5: the NLA model cannot run with GLASS's own CAMB cosmology.** `glass.galaxies._kappa_ia_nla` (now private) calls `cosmo.growth_factor(z)`, which `cosmology.compat.camb.Cosmology` (0.2.0, the adapter GLASS's own CAMB helpers use) does not define, so the call raises `AttributeError` with that cosmology (read from the source; the benchmark never called it unpatched). The benchmarks subclass the adapter and supply CCL's growth factor.
- **BornRaytrace (main): imports removed SciPy aliases.** `bornraytrace/lensing.py` imports `scipy.integrate.trapz` and `scipy.integrate.simps`, removed in SciPy 1.14 and 1.15, so `import bornraytrace.lensing` fails on current SciPy (1.18 here). Aliasing them to `trapezoid` and `simpson` before the import works.
- **Alliance wheelhouse `fast_pt 3.1.0`: imports `scipy.integrate.trapz`.** Fails on SciPy 1.18; FAST-PT 4.1.1 from PyPI works. (A wheelhouse request rather than an upstream bug.)
- **PyPI `pyccl 3.3.0` ships a mislabelled wheel.** `pyccl-3.3.0-py3-none-any.whl` contains `_ccllib.so` linked against `libpython3.10` and glibc 2.38, so it installs on any Python and fails at import. Building `pyccl 3.3.6` from the sdist (with `gsl/2.7`, `fftw/3.3.10`, `swig/4.2.1`, `cmake/3.31.0`) works.
- **BCemu 2.0.6: heavy imports at package import.** `import BCemu` imports `wget` (via `download.py`), `pandas` and `matplotlib` (via `datasets.py`) even to evaluate the emulator.
- **BCemu's FLAMINGO suppression tables** reach $S(k) \approx -3000$ near $k = 277\,h\,{\rm Mpc}^{-1}$ (the ratio of two noise-dominated spectra beyond the simulations' resolution); cut at $k \lesssim 10\,h\,{\rm Mpc}^{-1}$ before use.
- **BaryonForge 1.0.0 pins `pyccl==2.8` and `numpy==1.*`**, so it cannot be installed beside CCL 3 and NumPy 2.
