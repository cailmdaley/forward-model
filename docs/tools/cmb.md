# `cmb`: CMB-lensing convergence and its observation model

## What it does

In a lightcone mock, a CMB-lensing convergence map $\kappa_{\rm CMB}$ has two parts: the matter shells you simulated, lensed to the last-scattering surface at $z_* \approx 1090$, and everything beyond the last shell.
[`lensing`](lensing.md) builds the first part with the same Born weights it uses for galaxy sources, evaluated at the comoving distance $\chi_{\rm CMB}$.
`cmb` supplies the second part, the "tail": an uncorrelated Gaussian map whose spectrum is the power the shells miss, $C_\ell^{\rm tail} = \max(0,\, C_\ell^{\kappa\kappa,\rm full} - \mathbf w_{\rm CMB}^{\sf T} \mathbf C_\ell^{\delta\delta,\rm eff} \mathbf w_{\rm CMB})$, where $\mathbf C_\ell^{\delta\delta,\rm eff}$ retains the shell pairs actually correlated by `ncorr` and `ncorr_full_below_ell`.
The tail is large: with shells out to $z = 6$ it still holds 12.9% of the power at $\ell = 100$ and 24.7% at $\ell = 1000$.

`observe_cmb` turns the true map into what an experiment reports: a harmonic response $R_\ell$, an analysis filter $F_\ell$, a mask $M$, and reconstruction noise drawn from $N_\ell$,
$\hat\kappa_{\rm obs} = M\,\mathcal Y[F_\ell(R_\ell \kappa_{\ell m} + n_{\ell m})]$, where $\mathcal Y$ is harmonic synthesis.
A separate noise envelope $M_n$ (an SPT- or ACT-like noise map, say) can be applied to the noise term alone.
Every random draw takes explicit latents or a key, and everything is differentiable, including with respect to the latents.
No pixel window is applied implicitly; put any harmonic transfer in `response_ell`.

## Use it

```python
from narcissus.fields import cmb, lensing

res = lensing.born_lensing(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                           nz_weights=nz, chi_sources=chi_src, chi_cmb=chi_cmb,
                           cl_cmb_full=cl_kk_full, shell_cls=cls_shells,
                           ncorr=3, ncorr_full_below_ell=50,
                           tail_latents=z_tail)                          # or tail_key=
kappa_obs = cmb.observe_cmb(res.kappa_cmb, nside=nside, lmax=lmax,
                            response_ell=R_ell, filter_ell=F_ell, mask=mask,
                            noise_cl=N_ell, noise_latents=z_noise)       # optional noise_mask=
```

Passing `cl_cmb_full` and `shell_cls` (with the `ncorr` and `ncorr_full_below_ell` the shells were drawn with) computes the power-matched tail inside `born_lensing`, `born_cmb_convergence`, or `stream_born_lensing` on both HEALPix and GL grids; passing `cl_tail` explicitly overrides it.
`chi_cmb` is $D_M(z_*)$ in units of $c/H_0$, like `chi`.
`lensing.flat_lcdm_background(z, omega_m0, omega_r0=...)` computes it, integrating in $u = (1+z)^{-1/2}$ so 32 quadrature points stay accurate up to recombination.
`lensing.born_cmb_convergence` gives the CMB plane alone.
`cmb.tail_power_spectrum(cl_full, cls_shells, w_cmb, ncorr=..., ncorr_full_below_ell=...)`, `lognormal.white_noise_latents(key, lmax)`, `cmb.gaussian_alm(cl, latents=...)` and `cmb.gaussian_map(cl, nside, latents=...)` are the building blocks behind the tail and the noise; derivatives are zero where $C_\ell \le 0$.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| CMB Born weights (`quadrature=False`), 56 shells of 150 Mpc to $z = 6$ | `glass.MultiPlaneConvergence.add_plane(zeros, 1090)` | 2.79e-10 (`nside` 512) and 2.77e-10 (`nside` 1024) relative RMS; the difference is CAMB's distance spline |
| Limber $\kappa_{\rm CMB}$ integral behind tail fractions, $\ell$ 50 to 2048 | CAMB `PxP` | median 2.3e-4, max 1.1e-3 relative |
| $\kappa_{\rm CMB}$ auto-spectrum, shells plus power-matched tail, $\ell$ 10 to $\ell_{\max}$ | CAMB `PxP` | 0.99941 ± 0.00046 (`nside` 512, 24 realisations; 0.9974 ± 0.0057 on $\ell$ 10 to 50) and 0.99955 ± 0.00020 (`nside` 1024, 16 realisations; 1.0038 ± 0.0057 on $\ell$ 10 to 50) |
| Analytic closure, shells plus power-matched tail | CAMB `PxP` | 1.00000 for every $\ell$ from 12 to 2048 |
| GL (`gl_oversample = 1.25`) against HEALPix, shells plus tail | HEALPix path | 1.3e-4 median relative $C_\ell$ difference (`nside` 512 and 1024) |
| Observed auto-spectrum $\hat\kappa_{\rm obs}$ | $F_\ell^2(R_\ell^2 C_\ell + N_\ell)$ | 0.99940 ± 0.00038 (`nside` 512, $\ell$ 30 to 870) and 0.99992 ± 0.00021 (`nside` 1024, $\ell$ 30 to 1740) |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$, three source bins ($z \approx 0.45, 0.95, 1.65$) | discrete Born theory | 0.99989 ± 0.00137, 0.99991 ± 0.00088, 0.99976 ± 0.00060 (`nside` 1024, $\ell$ 10 to 2048) |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$, three source bins | CAMB `PxW` | 1.00049 ± 0.00138, 1.00003 ± 0.00088, 0.99981 ± 0.00060 (`nside` 1024, $\ell$ 10 to 2048; within 0.05% on every bin) |
| Tail against shells, galaxies and sources | zero correlation | mean $|r| \le 0.0028$ (`nside` 512) and $\le 0.0025$ (`nside` 1024) |
| Gradient of a masked $\hat\kappa_{\rm obs} \times \delta_g$ bandpower, $\ell$ 100 to 300, `nside` 256, `lmax` 512 | central finite differences | 9.3e-12 (spectrum amplitude), 9.2e-12 (response amplitude), 9.1e-9 to 5.7e-7 (matter latents), 8.1e-9 to 6.5e-8 (tail latents), 1.7e-8 to 2.7e-5 (noise latents); 2.74 s per evaluation |

Ensemble ratios are $(2\ell + 1)$-weighted band averages; their scatter is consistent with sample variance in every row.
Conditions: Planck-like cosmology with $\sum m_\nu = 0.06$ eV, CAMB `mead2020`, 56 total-matter shells of 150 Mpc to $z = 6$ (`ncorr = 3`, `ncorr_full_below_ell = 50`), 16-node Born weights with continuous `chi_sources`, `float64`; numbers in `results/cmb_validation.json`, from

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=0:45:00 slurm/run.sh python scripts/validate_cmb.py
```

![kappa_CMB auto- and cross-spectra over theory in a 16-realisation ensemble at nside 1024](../figures/ensemble_cmb_spectra_nside1024.png)

*Sixteen realisations at `nside = 1024`. Top left: the $\kappa_{\rm CMB}$ auto-spectrum, with and without the tail and after observation, tracks theory across $\ell$ 10 to 2048. Bottom left: crosses with all three tomographic source bins sit on both discrete Born theory (dashed) and continuum CAMB `PxW` (solid). Bottom right: the tail is uncorrelated with the simulated fields.*

![Fraction of kappa_CMB power beyond z_max, and closure of the 56-shell setup](../figures/tail_fraction_vs_zmax.png)

*Left: fraction of $\kappa_{\rm CMB}$ power beyond $z_{\max}$, for $z_{\max}$ from 1 to 20. Right: ways of closing the 56-shell lightcone; pure `ncorr = 3` overshoots below $\ell = 18$, while `ncorr_full_below_ell = 50` with the power-matched tail closes to unity for $\ell \ge 12$.*

## Limits

- **The tail is Gaussian and uncorrelated** with everything simulated: its power is matched, its correlation with the last shells is dropped.
- **Horizon-scale gauge mismatch below $\ell \approx 12$.** Pure banded `ncorr = 3` drops distant anticorrelated shell pairs and overshoots full theory by +1.1% at $\ell = 15$ and +6.3% at $\ell = 10$; setting `ncorr_full_below_ell = 50` removes that overshoot down to $\ell = 12$. At $\ell \le 11$, Born projection of synchronous-gauge $\delta_{\rm tot}$ still exceeds CAMB's Weyl potential `PxP` (+1.0% at $\ell = 10$) even with all shell pairs correlated, so $C_\ell^{\rm tail}$ clips to zero there.
- **Shell spectra must be total matter** for unbiased lensing: use `lensing.camb_matter_shell_cls(target="delta_tot")`, not `glass.ext.camb.matter_cls`.
- **The observation model is linear** and isotropic in harmonic space apart from the masks: no mean field, no simulated quadratic estimator. `observe_cmb` takes HEALPix maps or $a_{\ell m}$.
- Born approximation, as in [`lensing`](lensing.md).
