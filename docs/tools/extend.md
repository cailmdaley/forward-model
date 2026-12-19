# `extend`: conditional high-redshift shell extension

`extend` continues a finite lightcone of simulated matter shells out to last scattering, for example shells from [`nbody`](nbody.md) that end around $z \approx 1.5$–$2$.
It draws lognormal shells conditionally on the shells before them (Fusari, Jeffrey & Joachimi 2026, arXiv:2612.18793; reference code [`glass.ext.extend`](https://github.com/glass-dev/glass.ext.extend)).
The uncorrelated residual tail in [`cmb`](cmb.md) matches only the power of the CMB lensing convergence.
`extend` also keeps the correlation between the last simulated shells and the high-redshift matter that lenses the CMB, including the large-scale anticorrelation between adjacent shells.
For each extension shell, `extend` draws a conditional Gaussian in harmonic space given the Gaussianized preceding shells, then exponentiates it as [`lognormal`](lognormal.md) does.
Every function is pure JAX, takes explicit white-noise `latents`, and is differentiable with respect to the base shells, target spectra, shifts, and latents.

## Usage

```python
from narcissus.fields import extend, lognormal

z_ext_edges = extend.scale_factor_grid(2.0, 1090.0, 12)   # extension edges, z = 2 to 1090

# cls: (B + E, B + E, lmax + 1) for B conditioning base shells then E extension shells
latents = lognormal.white_noise_latents(key, lmax, shape=(n_ext,))
ext_shells = extend.extend_shells(base_shells[-n_base:], cls, latents, nside=nside,
                                  shifts=1.0, lmax=lmax, ncorr=4,
                                  ncorr_full_below_ell=50, nthreads=2)
```

To set the conditioning window from a comoving correlation length, as `glass.ext.extend` does, pass `chi` and `delta_chi`.
`ridge` adds a diagonal stabilizer to the conditional solve.
It defaults to `0.0`, the exact conditional Gaussian, because the `glass.ext.extend` value of `1e-2` shifts the conditional mean by 2.1% on shells with adjacent correlation $\rho = 0.65$.
To solve the spectra once and draw many realizations, use the building blocks `gaussianize_shells`, `extend_gaussian_alms`, and `conditional_shell_weights`; see the [API reference](../api/fields.md).

## Validation

- A single conditional draw with identical inputs matches `glass.ext.extend` to $6.51 \times 10^{-16}$ relative RMS (`nside` 64, `lmax` 128).
- Reverse-mode gradients agree with central finite differences to between $1.28 \times 10^{-9}$ and $6.02 \times 10^{-9}$ for every input (`nside` 16, `lmax` 24).
- Over 24 realizations at `nside = 256`, `lmax = 512` (10 base shells to $z = 2$, 12 extension shells to $z = 1090$), the CMB lensing convergence auto-spectrum for $\ell \in [20, 500]$ is $1.0007 \pm 0.0007$ of discrete Born theory, against $0.3835 \pm 0.0003$ from the base shells alone.
- Its cross-spectrum with the last base shell ($z = 1.83$) for $\ell \in [20, 500]$ is $1.0013 \pm 0.0021$ of theory, against $0.9897 \pm 0.0020$ with the uncorrelated tail.
- The extension's own contribution to that cross-spectrum ($\ell \in [20, 150]$) is $1.096 \pm 0.126$ of theory, against $0.056 \pm 0.136$ from the uncorrelated tail.
- With 8 extension shells on 2 CPU threads, `extend` is 7.8× faster than `glass.ext.extend` at `nside = 256` (0.546 s against 4.279 s) and 7.1× faster at `nside = 512`.

Numbers from `validation/validate_extend.py`.

![CMB lensing auto- and cross-spectra for conditional extension versus uncorrelated tail](../figures/extend_validation.png)

*Both methods recover the CMB lensing auto-spectrum, but only the conditional extension recovers the cross-correlation with the last simulated shell.*

## Limitations

- Extension shells are lognormal, so non-Gaussianity beyond the simulated lightcone is only lognormal.
- `gaussianize_shells` clamps $\delta / \lambda + 1$ at `1e-12` before the logarithm; for sparse N-body shells with empty pixels, choose a shift $\lambda > 1$.
- We validated `extend` at `nside = 256`–`512` on 2 CPU cores only, and haven't measured `nside = 2048` runs or streaming memory.
- `extend` keeps all output shells in memory together: peak memory is 695 MB against 223 MB for `glass.ext.extend` at `nside = 256`, and 1433 MB against 570 MB at `nside = 512`.
