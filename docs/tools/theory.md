# `theory`: shell power spectra

## What it does

`theory` computes the angular power spectra $C_\ell^{ij}$ of thin matter or galaxy shells, every auto- and cross-spectrum, as a JAX function of the cosmological parameters: $\Omega_m$, $\Omega_b$, $h$, $n_s$, $\sigma_8$ or $A_s$, $w_0$, $\sum m_\nu$, the baryonic-feedback strength $\log_{10} T_{\rm AGN}$, and a linear galaxy bias.
Thin shells need the full spherical-Bessel projection rather than the Limber approximation at low $\ell$, so the projector does it exactly with an FFTLog expansion below $\ell = 400$ and switches to an extended Limber integral above.
The 3D power spectrum $P(k, z)$ is a pluggable input; the recommended source is the `cloelib@cmbx` emulator, which gives mocks and the CLOE likelihood one theory code.
The output feeds [`lognormal`](lognormal.md), so gradients run from cosmological parameters to maps.

## Use it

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

`Cosmology` is a JAX pytree, so `jax.grad` and `jax.jacfwd` differentiate with respect to its fields; set either `sigma_8` or `A_s`.
`make_cloelib_pk` takes `nonlinear_model` (`"mead2020_feedback"`, `"mead2020"`, `"halofit"`, `"linear"`), `model` (`"wcdm"` traces $w_0$ and $m_\nu$; `"lcdm"`), and `log10_T_AGN`, which `cosmo.log10_T_AGN` overrides when set.
`bias=` (a number, per-shell array or function of $z$) turns matter shells into galaxy shells; `ell_limber=` moves the switch to the Limber integral.

**Which matter.** `matter_type="total"` (default) is total matter including neutrinos, which lensing needs; `matter_type="cb"` is CDM plus baryons, for galaxy clustering.
The [neutrinos page](../validation/neutrinos.md) explains why the difference matters at the 1% level.

**Built-in $P(k)$.** `shell_cls` uses Eisenstein-Hu linear power and Takahashi halofit with a neutrino correction, all in JAX; `calibrate_pk_to_oracle` builds a fixed correction to CAMB (or any tabulated spectrum) at a fiducial cosmology, which `shell_cls(..., pk_correction=...)` applies.

## Checked against

43 shells 150 Mpc thick to $z = 3$, $\ell \in [10, 1500]$, against CAMB `mead2020` with `AccuracyBoost = 1.5`, unless noted:

| What | Reference | Agreement | Source |
|---|---|---|---|
| 3D $P(k, z)$, `cloelib` `mead2020_feedback`, $k \in [10^{-4}, 5]$ Mpc⁻¹, $z \le 3$ | CAMB, total matter | 0.17% to 0.21% maximum over four cosmologies with CAMB's PPF dark energy (`mead2020`: up to 0.80%); with CAMB's fluid dark energy, 3.05% at $k = 10^{-4}$ Mpc⁻¹ and 0.17% above $10^{-3}$ | `results/cloelib_validation.json` |
| Shell auto-spectra, `cloelib` `mead2020`, fiducial | CAMB counts shells | 1.19% median, 2.34% maximum | same |
| Same, perturbed cosmology ($\Delta\Omega_m = +0.02$, $\Delta\sigma_8 = +0.03$, $\Delta w_0 = +0.15$) | CAMB counts shells | 1.22% median, 2.21% maximum | same |
| Adjacent and lag-2 cross-spectra, fiducial | CAMB, in units of $\sqrt{C^{ii} C^{jj}}$ | 1.33% and 0.76% maximum | same |
| Derivatives with respect to 8 parameters, 6 shells near $z = 0.33$ | CAMB finite differences | 0.08% ($\sigma_8$) to 1.26% ($h$) normalised RMS | same |
| Built-in `shell_cls`, fiducial | CAMB `mead2020` | 3.8% median, 6.2% maximum | `results/theory_validation.json` |
| Pure Limber projection, for comparison | CAMB `mead2020` | 32% median, 57% maximum | same |
| FFTLog projection at $z = 2.4$, $\ell \le 40$ | brute-force spherical-Bessel integral | below 0.05% | `tests/test_theory.py` |

These comparisons used `matter_type="cb"` against CAMB's counts shells, which are CDM alone ([neutrinos](../validation/neutrinos.md)); that mismatch accounts for 0.18% to 0.37% of the residual between $z = 0.2$ and $z = 2$.

Cost on 8 cores for all 43 shells at `lmax = 1500`, after compilation: 1.36 s with `cloelib` `mead2020` and 2.20 s with `mead2020_feedback`, against 90 s for CAMB; the emulator table itself takes 2.6 ms to 7.3 ms, so the projection dominates.
`jax.value_and_grad` of the summed `mead2020_feedback` spectra with respect to the cosmology takes 1.69 s (mean of 5, blocking on value and gradient), less than the forward call that returns the full `(43, 43, 1501)` array (2.23 s in the same run).
Reproduce the timings alone with `sbatch --account=<account> --cpus-per-task=8 --mem=16G --time=0:15:00 slurm/run.sh python scripts/validate_theory_cloelib.py --timing-only`.

![cloelib shell spectra against CAMB, fiducial and perturbed, and parameter derivatives](../figures/cloelib_vs_hybrid.png)

*Shell auto-spectra over CAMB for four shells at fiducial (top left) and perturbed (top right) cosmology, and with baryonic feedback (bottom left); solid `cloelib`, dashed a CAMB-calibrated built-in spectrum, which drifts by up to 8% once the cosmology moves. The vertical line is the switch to Limber at $\ell = 400$. Bottom right: derivative error against CAMB for each parameter, `cloelib` (blue) under the 1% line for all but $h$ and $w_0$.*

## Limits

- **About 1% at best against CAMB on thin shells.** The emulator is good to 0.2% in $P(k)$, but shell spectra carry 1% to 2% residuals, largest at high redshift: the Limber switch leaves a step of about 1.2% at $\ell = 400$ for $z \approx 2.4$ (raise `ell_limber` to 600 if that matters), and below $\ell \approx 20$ at $z \gtrsim 1$ CAMB's counts source includes a gauge term that this projector, which uses the Poisson source, does not.
- **Built-in `shell_cls` is a fallback.** Its few-percent error comes from Eisenstein-Hu and Takahashi halofit against HMCode2020; a fiducial CAMB calibration fixes it at that cosmology only.
- **`mead2020` without feedback assumes ΛCDM growth** in `cloelib`'s feedback-removal step, which costs up to 0.80% in $P(k)$ at $w_0 = -0.85$.
- **Flat cosmologies only**, with one massive neutrino species by default (`n_mnu`).
- **`cloelib@cmbx` is an optional dependency** with its own install steps and emulator files to fetch before running offline; see [development](../development.md).
