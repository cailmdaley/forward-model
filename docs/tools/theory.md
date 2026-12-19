# `theory`: shell power spectra

`theory` computes the angular power spectra $C_\ell^{ij}$ of thin matter or galaxy shells, every auto- and cross-spectrum, as a JAX function of the cosmological parameters ($\Omega_m$, $\Omega_b$, $h$, $n_s$, $\sigma_8$ or $A_s$, $w_0$, $\sum m_\nu$, the baryonic-feedback strength $\log_{10} T_{\rm AGN}$) and a linear galaxy bias.
At low $\ell$, thin shells need the full spherical-Bessel projection rather than the Limber approximation.
`theory` computes it exactly with an FFTLog expansion below $\ell = 400$ and switches to an extended Limber integral above.
You choose the source of the 3D power spectrum $P(k, z)$.
We recommend the `cloelib@cmbx` emulator, so the mocks and the Euclid CLOE likelihood share one theory code.
[`lognormal`](lognormal.md) takes the output, so gradients run from cosmological parameters to maps.

## Usage

```python
from narcissus.cosmology import theory

cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649,
                         sigma_8=0.811, A_s=None, w0=-1.0, m_nu=0.06)
zb = theory.distance_grid(cosmo, 0.0, 3.0, dx=150.0)        # shell edges every 150 Mpc (or num=)
shells = theory.linear_windows(zb)                           # triangular windows, as glass.linear_windows

pk = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", matter_type="total")
cls = theory.shell_cls_from_pk(cosmo, shells, lmax, pk)      # (S, S, lmax + 1), recommended
cls = theory.shell_cls(cosmo, shells, lmax)                  # built-in P(k): no extra dependency, few-% accuracy
```

`Cosmology` is a JAX pytree, so `jax.grad` and `jax.jacfwd` differentiate with respect to its fields.
Set either `sigma_8` or `A_s`.
In `make_cloelib_pk`, choose the nonlinear model (`"mead2020_feedback"`, `"mead2020"`, `"halofit"`, or `"linear"`) and the matter:

- `"total"` includes neutrinos, for lensing.
- `"cb"` is cold dark matter plus baryons, for galaxy clustering.

The [neutrinos study](../studies/neutrinos.md) shows why the difference matters at the 1% level.
Pass `bias=` to turn matter shells into galaxy shells, and `ell_limber=` to move the switch to the Limber integral.

## Validation

We compared against CAMB `mead2020` (`AccuracyBoost = 1.5`) for 43 shells 150 Mpc thick to $z = 3$, $\ell \in [10, 1500]$:

| What | Agreement |
|---|---|
| 3D $P(k, z)$ from `cloelib` `mead2020_feedback`, $k \in [10^{-4}, 5]$ Mpc⁻¹, $z \le 3$, total matter | 0.17% to 0.21% maximum over four cosmologies |
| Shell auto-spectra, `cloelib` `mead2020`, fiducial | 1.19% median, 2.34% maximum |
| Same, perturbed cosmology ($\Delta\Omega_m = +0.02$, $\Delta\sigma_8 = +0.03$, $\Delta w_0 = +0.15$) | 1.22% median, 2.21% maximum |
| Derivatives with respect to 8 parameters (CAMB finite differences) | 0.08% ($\sigma_8$) to 1.26% ($h$) normalized RMS |
| Built-in `shell_cls`, fiducial | 3.8% median, 6.2% maximum |
| Pure Limber projection, for comparison | 32% median, 57% maximum |

After compilation, all 43 shells at `lmax = 1500` take 1.36 s with `cloelib` `mead2020` on 8 cores, against 90 s for CAMB.
`validation/validate_theory_cloelib.py` produces these numbers.

![cloelib shell spectra against CAMB, fiducial and perturbed, and parameter derivatives](../figures/cloelib_vs_hybrid.png)

*Shell spectra from `cloelib` (solid) track CAMB at fiducial and perturbed cosmologies, where a CAMB-calibrated built-in spectrum (dashed) drifts by up to 8%; bottom right, derivative errors per parameter.*

## Limitations

- On thin shells, `theory` agrees with CAMB to about 1% at best:
  - Switching to Limber at $\ell = 400$ leaves a step of about 1.2% for $z \approx 2.4$; if that matters, raise `ell_limber` to 600.
  - Below $\ell \approx 20$ at $z \gtrsim 1$, CAMB includes a gauge term that `theory` doesn't.
- The built-in `shell_cls` is a fallback, with few-percent errors; a fiducial CAMB calibration (`calibrate_pk_to_oracle`) corrects it at that cosmology only.
- `cloelib`'s `mead2020` without feedback assumes ΛCDM growth, which costs up to 0.80% in $P(k)$ at $w_0 = -0.85$.
- `theory` supports flat cosmologies only, with one massive neutrino species by default.
- `cloelib@cmbx` is an optional dependency with its own install steps; see [development](../development.md).
