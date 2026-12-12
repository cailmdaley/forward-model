# Against GLASS

Fed the same Gaussian harmonic coefficients, `narcissus` and GLASS produce the same matter shells, Born convergence and shear to float64 precision ($10^{-14}$ to $10^{-11}$ relative RMS), and every larger difference has a named cause.
Over independent ensembles, the two codes agree on shell, convergence and shear spectra and on one-point skewness within sample variance, and `narcissus` also gives exact gradients of a masked shear statistic with respect to all 1.3 million latent modes.

For wall time and memory against GLASS, see [speed](speed.md).

## Setup

- **Codes.** `glass 2026.5`, `healpy 1.19.0`, `camb 2.0.5`; `narcissus` on `jax 0.11.1` and `ducc0 0.41.0` (Alliance wheelhouse). 4 cores on a Narval CPU node, `jax_enable_x64=True`.
- **Cosmology.** Flat ΛCDM: $H_0 = 67.36$ km s⁻¹ Mpc⁻¹, $\Omega_b h^2 = 0.02237$, $\Omega_c h^2 = 0.1200$, $\sum m_\nu = 0.06$ eV, $n_s = 0.9649$, $A_s = 2.1 \times 10^{-9}$, `mead2020` nonlinear power.
- **Shells.** Five triangular windows on $z \in [0, 1.5]$ from `glass.distance_grid(cosmo, 0.0, 1.5, num=6)` and `glass.linear_windows`; $z_{\rm eff} = 0.175, 0.369, 0.588, 0.841, 1.140$.
- **Spectra.** `glass.ext.camb.matter_cls(..., limber=True)`, the same input for both codes, at `lmax = 2 nside`; correlations up to lag `ncorr = 3`; lognormal shift 1.0.
- **Resolutions.** `nside = 256` (`lmax = 512`) and `nside = 1024` (`lmax = 2048`).

Both codes receive identical spectra, so this page tests the lightcone machinery, not the spectra; for what CAMB's shell spectra contain, see [neutrinos](neutrinos.md).

## Map for map

Both codes receive the same correlated Gaussian $a_{\ell m}$; the table compares their output pixel by pixel after each stage (worst shell where there are several).

| Stage | `nside = 256` rel RMS | `nside = 1024` rel RMS | Cause of the difference |
|---|---:|---:|---|
| Gaussian spectra $G_{ij}(\ell)$ from the lognormal solve | 1.21e-6 | 2.22e-6 | GLASS solves to `cltol = 1e-5`, `narcissus` to `1e-10` |
| Gaussian shells | 3.57e-14 | 1.45e-13 | float64 rounding |
| Lognormal shells, same shell variance | 3.78e-14 | 1.54e-13 | float64 rounding |
| Lognormal shells, each code's own variance | 5.20e-8 | 1.00e-7 | the solver tolerance above, through the variance $\sigma_g^2$ |
| Born convergence, last shell | 5.84e-12 | 5.67e-12 | CAMB's `angular_diameter_distance2` spline against flat $\chi_2 - \chi_1$ |
| Shear, same pixel weights, one pass | 5.85e-12 | 5.68e-12 | the convergence difference, carried through |
| Shear, `narcissus` uniform weights `niter = 3` against GLASS default | 2.36e-4 | 5.74e-5 | GLASS's polar quadrature error (below) |

The Gaussian-spectrum entry is the largest Cauchy-Schwarz-normalised difference, $|\Delta G_{ij}| / \sqrt{G_{ii} G_{jj}}$.
With both solvers at `cltol = 1e-10` they agree to better than $10^{-8}$ (`tests/test_lognormal.py`).

**The shear difference is GLASS's.**
`glass.from_convergence` calls `healpy.map2alm(..., use_pixel_weights=True)`, and with pixel weights `healpy 1.19.0` runs a single quadrature pass whatever `iter` says (`iter = 0, 1, 3` return bit-identical arrays at `nside = 32`).
One pass leaves quadrature error concentrated at the poles.
Against a high-accuracy reference (pixel weights, `niter = 5`), `narcissus` with uniform weights and `niter = 3` has relative RMS error $1.78 \times 10^{-5}$ at `nside = 256` and $1.07 \times 10^{-5}$ at `nside = 1024`; GLASS has $2.34 \times 10^{-4}$ and $5.61 \times 10^{-5}$, 13× and 5.3× larger.
The current `narcissus` default (pixel weights, `niter = 1`) and the exact Gauss-Legendre path are compared on the [speed page](speed.md#accuracy-of-the-fast-modes).

![Shell, convergence and shear residuals between narcissus and GLASS at nside 256](../figures/residual_maps_nside256.png)

*Left: GLASS's last matter shell and its Born convergence. Right and bottom: differences between the codes. The matter, convergence and matched-weight shear residuals are noise at $10^{-14}$ to $10^{-13}$; the bottom-right panel, `narcissus` (uniform, `niter = 3`) against GLASS's default shear, shows the polar quadrature error, $10^{-6}$ in absolute shear. The `nside = 1024` version is [`residual_maps_nside1024.png`](../figures/residual_maps_nside1024.png).*

## In ensembles

Independent ensembles from each code: $N = 40$ at `nside = 256` and $N = 16$ at `nside = 1024`, analysed identically (uniform weights, `niter = 3`).
Ratios are `narcissus` over GLASS, averaged over $\ell \ge 20$; the $z$-score is the RMS over bands of the ratio's deviation from 1 in units of its error.

| | `nside = 256` | `nside = 1024` |
|---|---:|---:|
| Born $C_\ell^{\kappa\kappa}$ ratio (RMS $z$) | 1.0006 (0.99) | 1.0006 (1.05) |
| Shear $C_\ell^{EE}$ ratio (RMS $z$) | 1.0006 (0.99) | 1.0007 (1.05) |
| $C_\ell^{BB} / C_\ell^{EE}$, `narcissus` / GLASS | 7.4e-14 / 8.8e-14 | 2.5e-15 / 2.8e-15 |
| Largest skewness difference over five shells, $|\Delta / \sigma|$ | 0.96 | 0.89 |
| Convergence skewness, `narcissus` / GLASS | 0.3448 ± 0.0010 / 0.3437 ± 0.0010 | 0.6188 ± 0.0006 / 0.6193 ± 0.0006 |

Shell skewness from both codes also tracks the analytic lognormal value, $(e^{\sigma_g^2} + 2)\sqrt{e^{\sigma_g^2} - 1}$: on the nearest shell at `nside = 1024`, 1.5389 ± 0.0016 (`narcissus`), 1.5403 ± 0.0015 (GLASS), 1.5396 (analytic).

![Ensemble spectrum ratios at nside 1024](../figures/cl_ratios_nside1024.png)

*Ratios of ensemble-mean spectra, `narcissus` over GLASS and each over theory: matter auto- and adjacent cross-spectra (top), last-shell Born convergence and shear E modes (bottom). Above $\ell \approx 100$ every ratio sits within the ±1% band; below it the scatter is sample variance, the same for both codes. The `nside = 256` version is [`cl_ratios_nside256.png`](../figures/cl_ratios_nside256.png); skewness per shell is in [`skewness_comparison.png`](../figures/skewness_comparison.png).*

## Gradients

GLASS cannot differentiate its output; `narcissus` can.
The test statistic is the mean shear E-mode bandpower of the last source plane, $\ell \in [100, 300]$, inside a northern cap ($\theta < 60°$, $f_{\rm sky} = 0.249$) at `nside = 256`, with 1,315,845 real latent parameters.
One `jax.value_and_grad` call goes through the Gaussian-spectrum solve (by implicit differentiation), latent correlation, five syntheses, the lognormal transform, Born lensing, shear, the mask and the masked spin-2 analysis, in 1.39 s.

| Derivative | Agreement with central finite differences |
|---|---:|
| With respect to an overall spectrum amplitude (steps $10^{-5}$, $10^{-6}$) | 1.0e-11, 8.9e-12 |
| Along five random latent directions | 1.7e-8 to 3.1e-7 |
| With respect to three single latent modes | 8.0e-9 to 2.0e-6 |

The worst single-mode figure is the finite-difference floor: that derivative moves the statistic by $10^{-10}$ of its value.
The gradient with respect to the last shell's latents is exactly zero, as it should be: a source plane does not lens itself, and the shell correlation is lower triangular, so those latents never reach the statistic.

![Gradient of the masked bandpower with respect to the latents, by shell and multipole](../figures/gradient_diagnostic.png)

*Left: power spectrum of the gradient with respect to each foreground shell's latents; it peaks in the target band (yellow), and the sensitivity outside it comes from the lognormal transform coupling long and short modes and from the mask coupling neighbouring multipoles. Right: relative error of each finite-difference check in the table.*

## Reproduce

From the repository root; writes `results/glass_validation.json` and the figures above:

```bash
sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=0:45:00 \
    --export=ALL,HEALPY_DATAPATH=<healpy data> slurm/run.sh python scripts/validate_glass.py
```

`HEALPY_DATAPATH` must hold the HEALPix pixel-weight files; see [development](../development.md).
