# Gradients

Every differentiable function in `narcissus` is checked in `float64` by one parametrised test, `tests/test_gradients.py`: 96 cases across `sht`, `lognormal`, `lensing`, `condition`, `cmb`, `catalog`, `theory`, `transfer` and `images.rendering(backend="jax")`.
Each case passes three checks:

1. **Forward against reverse mode.** $\langle J\,dx, u \rangle = \langle dx, J^{\sf T} u \rangle$ for random $dx$ and $u$, to $10^{-12}$.
2. **Reverse mode against central finite differences** of a scalar contraction, to $10^{-10}$.
3. **Forward mode against finite differences on each output separately**, to $10^{-9}$ in relative L2 norm.

| Module | Cases | Forward vs reverse | Reverse vs finite differences | Per output, worst |
|---|---:|---:|---:|---:|
| `sht` (HEALPix, rings, GL, off-grid, filters) | 25 | 5.8e-15 | 3.6e-11 | 4.6e-11 |
| `lognormal` | 16 | 1.7e-14 | 2.4e-11 | 7.7e-11 |
| `lensing` (including `stream_born_lensing` and `from_key`) | 25 | 2.7e-14 | 4.2e-11 | 9.5e-11 |
| `condition` | 10 | 8.5e-15 | 5.3e-11 | 8.1e-11 |
| `cmb` | 5 | 1.0e-14 | 4.6e-11 | 9.0e-11 |
| `catalog` (`paint_sources`, `inject_systematics`) | 4 | 7.6e-15 | 8.6e-12 | 8.1e-11 |
| `theory` (analytic, `PowerSpectrumCorrection`, `cloelib`) | 7 | 4.6e-15 | 7.5e-11 | 1.8e-10 |
| `transfer` (`apply`, expected-weight mode, all four layers) | 1 | 8.7e-16 | 7.4e-11 | 4.3e-10 |
| `images.rendering` (`backend="jax"`, Gaussian & interpolated PSFs) | 3 | 2.2e-15 | 2.8e-11 | 5.8e-11 |

Numbers are the maximum relative error in each module; the medians over all cases are 4.5e-16, 3.1e-12 and 2.2e-11.

```bash
sbatch --account=<account> slurm/run_tests.sh tests/test_gradients.py
```

It takes about six minutes on 8 cores, two thirds of it compiling the two `theory` cases.

## What the test found

- **`condition.min_norm_cross_cov` returned NaN derivatives** whenever the matrix it pseudo-inverts had zero or repeated eigenvalues, which happens at $\ell = 0, 1$. The pseudo-inverse now carries its own derivative rule (the constant-rank Moore–Penrose formula) and passes at 2.2e-11 for the zero-eigenvalue case and 1.7e-11 for a rank-1-of-2 case.

## Reading finite-difference failures

Three things made correct derivatives look wrong, and the test avoids them:

- **Perturb a steep spectrum in proportion to itself.** A flat perturbation of a falling $C_\ell$ is an order-ten relative change at high $\ell$, and the truncation error swamps the comparison.
- **A random contraction of a large output can cancel** by three orders of magnitude and amplify round-off; the finite-difference check uses a well-conditioned contraction, and the per-output check covers what that could hide.
- **Differentiate $P/P_{\rm ref}$, not $\log P$**: the constant offset of the logarithm costs a digit.

## Not covered

- `images.rendering` with `Moffat` PSFs: `jax_galsim`'s `Moffat` uses a `custom_vjp`, so it supports reverse mode only (not `jax.jvp`) and has a known upstream `beta`-gradient bug; `Gaussian` and `InterpolatedImage` PSFs are covered in `tests/test_gradients.py`.
- Sign convention when comparing with `jax-fli`: `narcissus` uses $E_{\ell m} = -\sqrt{(\ell+2)(\ell-1)/(\ell(\ell+1))}\,\kappa_{\ell m}$, as GLASS and HEALPix do; `jax-fli` uses the opposite sign.
