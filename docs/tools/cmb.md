# `cmb`: CMB-lensing convergence and its observation model

## What it does

In a lightcone mock, a CMB-lensing convergence map $\kappa_{\rm CMB}$ has two parts: the matter shells you simulated, lensed to the last-scattering surface at $z_* \approx 1090$, and everything beyond the last shell.
[`lensing`](lensing.md) builds the first part with the same Born recurrence it uses for galaxy sources, evaluated at the comoving distance $\chi_{\rm CMB}$.
`cmb` supplies the second part, the "tail": an uncorrelated Gaussian map whose spectrum is the power the shells miss, $C_\ell^{\rm tail} = \max(0,\, C_\ell^{\kappa\kappa,\rm full} - \mathbf w_{\rm CMB}^{\sf T} \mathbf C_\ell^{\delta\delta} \mathbf w_{\rm CMB})$.
The tail is large: with shells out to $z = 6$ it still holds 12.9% of the power at $\ell = 100$ and 24.7% at $\ell = 1000$.

`observe_cmb` turns the true map into what an experiment reports: a harmonic response $R_\ell$, an analysis filter $F_\ell$, a mask $M$, and reconstruction noise drawn from $N_\ell$,
$\hat\kappa_{\rm obs} = M\,\mathcal Y[F_\ell(R_\ell \kappa_{\ell m} + n_{\ell m})]$, where $\mathcal Y$ is harmonic synthesis.
A separate noise envelope $M_n$ (an SPT- or ACT-like noise map, say) can be applied to the noise term alone.
Every random draw takes explicit latents or a key, and everything is differentiable, including with respect to the latents.
No pixel window is applied implicitly; put any harmonic transfer in `response_ell`.

## Use it

```python
from narcissus import cmb, lensing

w_cmb = lensing.born_cmb_weights(z_eff, w_lens, chi, h_over_h0, chi_cmb, cosmo.omega_m)  # (S,)
cl_tail = cmb.tail_power_spectrum(cl_kk_full, cls_shells, w_cmb)        # full kappa_CMB spectrum minus shells

res = lensing.born_lensing(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                           nz_weights=nz, chi_cmb=chi_cmb,
                           cl_tail=cl_tail, tail_latents=z_tail)         # or tail_key=
kappa_obs = cmb.observe_cmb(res.kappa_cmb, nside=nside, lmax=lmax,
                            response_ell=R_ell, filter_ell=F_ell, mask=mask,
                            noise_cl=N_ell, noise_latents=z_noise)       # optional noise_mask=
```

`chi_cmb` is $D_M(z_*)$ in units of $c/H_0$, like `chi`.
`lensing.flat_lcdm_background(z, omega_m0, omega_r0=...)` computes it, integrating in $u = (1+z)^{-1/2}$ so 32 quadrature points stay accurate up to recombination.
`lensing.born_cmb_convergence` gives the CMB plane alone.
`cmb.white_noise_latents(key, lmax)`, `cmb.gaussian_alm(cl, latents=...)` and `cmb.gaussian_map(cl, nside, latents=...)` are the Gaussian draws behind the tail and the noise; derivatives are zero where $C_\ell \le 0$.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| CMB Born weights, 56 shells of 150 Mpc to $z = 6$ | `glass.MultiPlaneConvergence.add_plane(zeros, 1090)` | 2.78e-10 (`nside` 512) and 2.77e-10 (`nside` 1024) relative RMS; the difference is CAMB's distance spline |
| Limber $\kappa_{\rm CMB}$ integral behind $C_\ell^{\rm tail}$, $\ell$ 50 to 2048 | CAMB `PxP` | median 2.3e-4, max 1.1e-3 relative |
| $\kappa_{\rm CMB}$ auto-spectrum, shells plus tail | CAMB `PxP` | 0.9992 (`nside` 512, 24 realisations), 1.0002 (`nside` 1024, 12 realisations) |
| Observed auto-spectrum $\hat\kappa_{\rm obs}$ | $F_\ell^2(R_\ell^2 C_\ell + N_\ell)$ | 0.9994, 1.0006 |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$, three source bins | discrete Born theory | 0.9997 to 1.0014 |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$, three source bins | CAMB `PxW` | 1.0008 to 1.0089: the shells were CAMB counts shells, which are CDM alone and carry +1.11% to +1.66% too much power ([neutrinos](../validation/neutrinos.md)) |
| Tail against shells, galaxies and sources | zero correlation | mean correlation coefficient $\le 0.0019$ |
| Gradient of a masked $\hat\kappa_{\rm obs} \times \delta_g$ bandpower, $\ell$ 100 to 300, `nside` 256 | central finite differences | 5.6e-12 (spectrum amplitude), 6.0e-12 (response amplitude), 4.0e-9 to 5.0e-7 (matter and tail latents), up to 5.2e-6 (noise latents) |

Ratios are band averages over $\ell \ge 50$ or $\ell \ge 100$; their scatter is consistent with sample variance (z-score RMS 0.56 to 1.67) in every row except CAMB `PxW` (up to 9).
Conditions: Planck-like cosmology with $\sum m_\nu = 0.06$ eV, CAMB `mead2020`, 56 shells (`ncorr = 3`), `float64`; numbers in `results/cmb_validation.json`, from

```bash
sbatch --account=<account> --cpus-per-task=4 --mem=24G --time=0:45:00 slurm/run.sh python scripts/validate_cmb.py
```

![kappa_CMB auto- and cross-spectra over theory in a 12-realisation ensemble at nside 1024](../figures/ensemble_cmb_spectra_nside1024.png)

*Twelve realisations at `nside = 1024`. Top left: the $\kappa_{\rm CMB}$ auto-spectrum, with and without the tail and after observation, scatters around one. Bottom left: crosses with source convergence sit on Born theory (dashed) and about 1% above CAMB (solid), the counts-shell excess. Bottom right: the tail is uncorrelated with the simulated fields.*

![Fraction of kappa_CMB power beyond z_max, and closure of the 56-shell setup](../figures/tail_fraction_vs_zmax.png)

*Left: fraction of $\kappa_{\rm CMB}$ power beyond $z_{\max}$, for $z_{\max}$ from 1 to 20. Right: ways of closing the 56-shell lightcone; cutting the tail kernel sharply at the last shell edge drops half a shell (−0.5%), which CDM-only shells happen to cancel.*

## Limits

- **The tail is Gaussian and uncorrelated** with everything simulated: its power is matched, its correlation with the last shells is dropped.
- **`ncorr` truncation shows at low $\ell$.** With `ncorr = 3` the shells overshoot full theory by +1.4% at $\ell = 30$ and +4.8% at $\ell = 15$, and below $\ell \approx 18$ the shells alone exceed the full spectrum, so $C_\ell^{\rm tail}$ clips to zero.
- **Shell spectra must be total matter** for unbiased lensing: use `lensing.camb_matter_shell_cls(target="delta_tot")`, not `glass.ext.camb.matter_cls`.
- **Split the tail at the grid edge `zb[-1]`,** not at the nominal $z_{\max}$: `glass.distance_grid(cosmo, 0, 6.0, dx=150.0)` ends at $z = 6.301$.
- **The observation model is linear** and isotropic in harmonic space apart from the masks: no mean field, no simulated quadratic estimator.
- Born approximation, as in [`lensing`](lensing.md).
