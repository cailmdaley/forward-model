# `cmb`: CMB-lensing convergence, lensed CMB maps, and quadratic estimator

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

For field-level CMB lensing reconstruction (including non-Gaussian foreground biases that the linear Gaussian `observe_cmb` path cannot produce), `cmb` also provides:

- `cmb_alm`: draws unlensed temperature `alm` or correlated `(T, E, B)` `alm` via exact `(T, E)` Cholesky factorisation and independent `B`, from explicit latents or a JAX PRNG key.
- `lens_cmb`: remaps unlensed CMB `alm` onto HEALPix RING `T` or `[T, Q, U]` maps along the great-circle deflection `n' = exp_n(grad phi)` with `phi_lm = 2 kappa_lm / (l(l+1))`, using on-grid spin-1 synthesis for the deflection, `ducc0.sht.synthesis_general` (via `raytrace._field`) for off-grid evaluation, and exact parallel transport for spin-2 polarisation rotation. Differentiable with respect to both `unlensed_alm` and `kappa_cmb`.
- `observe_cmb_maps`: adds optional foreground maps or `alm`, applies optional harmonic beam smoothing, and adds optional Gaussian temperature and polarisation noise.
- `qe_response_n0`: computes the analytic full-sky quadratic-estimator response $R_L^\kappa$ and normalised Gaussian reconstruction noise $N_L^{(0),\kappa}$ for `'tt'`, `'pol'`, or `'gmv'` (joint 2×2 `(T, E)` plus `B`) via exact Gauss-Legendre Wigner-$d$ convolutions in `ducc0`, matching `plancklens.qresp` and `plancklens.nhl` up to $\kappa_{LM} = \frac{L(L+1)}{2}\phi_{LM}$.
- `reconstruct_cmb_lensing`: runs the isotropic-filter full-sky quadratic estimator (`'tt'` in 3 SHTs, `'pol'` in 4, `'gmv'` in 6) on an exact single-pass Gauss-Legendre grid (default) or HEALPix (`niter=0` spin-1 adjoint pass), returning $\hat\kappa$ as a HEALPix map or `alm`. Differentiable with respect to the observed CMB maps and therefore upstream `kappa_cmb`, `unlensed_alm`, and foreground maps.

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

```python
alm_unl = cmb.cmb_alm(cl_tt, cl_ee, cl_te, cl_bb, key=k_cmb, lmax=lmax_unl)
lensed = cmb.lens_cmb(alm_unl, res.kappa_cmb, nside=nside, nthreads=2)
obs = cmb.observe_cmb_maps(lensed, beam_ell=bl, foreground=fg_map,
                           noise_cl=nl_t, noise_cl_pol=nl_p, key=k_noise, nthreads=2)

resp, n0 = cmb.qe_response_n0(cls_weight, cls_total, lmax_cmb=lmax, lmin_cmb=20,
                              lmax_out=lmax_out, estimator="gmv", nthreads=2)
kappa_hat = cmb.reconstruct_cmb_lensing(obs, cls_weight, cls_total, lmax_cmb=lmax,
                                        lmin_cmb=20, lmax_out=lmax_out, estimator="gmv",
                                        beam_ell=bl, response=resp, nthreads=2)
```

Pass the precomputed `resp` from `qe_response_n0` when calling `reconstruct_cmb_lensing` inside `jax.jit`, `jax.grad`, or across an ensemble. `cls_total` holds the beam-deconvolved total spectra $C_\ell + N_\ell / B_\ell^2$.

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

### Lensed CMB and quadratic estimator

Checked at reduced resolution (`nside = 512`, $\ell_{\max}^{\rm CMB} = 1024$, $\ell_{\min}^{\rm CMB} = 20$, $L_{\max} = 512$, `float64`, `nthreads = 2`, 10 $\mu\mathrm{K}$-arcmin temperature noise, 2 arcmin FWHM beam) on the same Planck-like CAMB cosmology (`results/cmb_lensing_qe_validation.json`, produced by `scripts/validate_cmb_lensing_qe.py`):

| What | Reference | Agreement |
|---|---|---|
| `lens_cmb` `T`, `Q`, `U` (`nside = 512`, `epsilon = 1e-10`) | `lenspyx.alm2lenmap` | `1.00e-11` (`T`), `1.70e-11` (`Q`), `1.41e-11` (`U`) relative RMS |
| Lensed spectra `TT`, `EE`, `BB` ($\ell$ 50 to 850, 24 realisations, $\ell_{\max}^{\rm unl} = 1200$, $\ell_{\max}^\kappa = 1024$) | CAMB `lensed_scalar` | `0.99985 ± 0.00083` (`TT`), `0.99908 ± 0.00048` (`EE`), `0.85209 ± 0.00077` (`BB`; rises to `0.9723 ± 0.0019` in 4 sims at $\ell_{\max}^{\rm unl} = 2000$, $\ell_{\max}^\kappa = 1500$, `nside = 1024`) |
| `qe_response_n0` matched `R_L^kappa`, `N_L^{(0),kappa}` ($L$ 2 to 512) | `plancklens.qresp` / `nhl` | `1.52e-8` (`tt`), `9.17e-9` (`pol`), `3.69e-9` (`gmv`) max relative difference |
| `qe_response_n0` unmatched `R_L^kappa`, `N_L^{(0),kappa}` | `plancklens.qresp` / `nhl` | `1.52e-8` (`tt`), `8.47e-9` (`pol`), `3.50e-9` (`gmv`) max relative difference |
| `reconstruct_cmb_lensing` `alm` (`grid="healpix"`, `niter=0`) | `plancklens.qest.eval_qe` | `6.06e-13` (`tt`), `1.78e-12` (`pol`), `2.59e-13` (`gmv`) relative RMS |
| `reconstruct_cmb_lensing` `alm` (`grid="gl"` vs `healpix`) | `plancklens.qest.eval_qe` | `3.01e-3` (`tt`), `2.51e-3` (`pol`), `2.48e-3` (`gmv`) relative RMS (HEALPix quadrature error vs exact GL) |
| Null unlensed GMV auto-spectrum / $N_L^{(0),\kappa}$ ($L$ 20 to 400, 12 sims) | `1` | `0.99903 ± 0.00115` |
| Clean $\langle\hat\kappa \times \kappa_{\rm in}\rangle / \langle\kappa_{\rm in}^2\rangle$ ($L$ 20 to 400, 24 sims) | `1` | `1.00215 ± 0.00518` (`tt`), `1.00056 ± 0.00130` (`gmv`) |
| Correlated toy tSZ foreground (`-A max(kappa - 1.5 sigma_k, 0)^2`, 15.1 $\mu\mathrm{K}$ RMS) | clean / uncorrelated Gaussian fg | `0.60251 ± 0.00543` (`tt`, -39.7%), `0.97416 ± 0.00131` (`gmv`, -2.6%); uncorrelated Gaussian fg with identical $C_\ell$ gives `0.99988 ± 0.00514` (`tt`) |
| End-to-end `jax.grad` through `lens_cmb` + `observe_cmb_maps` + `reconstruct_cmb_lensing` (`nside = 16`) | central finite differences | `tt`: `1.33e-8` (`kappa`), `1.60e-8` (`fg`), `2.19e-10` (`unlensed_alm`); `gmv`: `7.08e-10` (`kappa`), `3.15e-8` (`fg`), `2.17e-13` (`unlensed_alm`) |

Steady-state wall-clock time (median of 3 runs after 1 JIT warm-up) and peak RSS (`VmHWM`) in isolated processes with `nthreads = 2` (`float64`, `epsilon = 1e-7` for lensing):

| Operation | `nside = 256` (`lmax = 512 / 256`) | `nside = 512` (`lmax = 1024 / 512`) | Reference (`lenspyx` / `plancklens`) at `nside = 512` |
|---|---|---|---|
| `lens_cmb` (`T, Q, U`) | 0.636 s (0.62 GiB) | 2.522 s (1.18 GiB) | 2.465 s (0.41 GiB) |
| `reconstruct_cmb_lensing` `tt` (`gl` / `healpix`) | 0.090 / 0.129 s (0.39 / 0.41 GiB) | 0.370 / 0.668 s (0.61 / 0.59 GiB) | 1.513 s (0.32 GiB) |
| `reconstruct_cmb_lensing` `gmv` (`gl` / `healpix`) | 0.204 / 0.409 s (0.42 / 0.42 GiB) | 0.921 / 1.320 s (0.84 / 0.73 GiB) | 4.996 s (0.38 GiB) |
| `qe_response_n0` `tt` | 0.007 s (0.30 GiB) | 0.005 s (0.43 GiB) | 0.017 s (0.13 GiB) |
| `qe_response_n0` `gmv` | 0.140 s (0.29 GiB) | 0.432 s (0.46 GiB) | 1.794 s (0.15 GiB) |

![Lensed CMB spectra at nside 512 vs CAMB](../figures/cmb_lensing_spectra.png)

*Twenty-four realisations at `nside = 512` ($\ell_{\max}^{\rm unl} = 1200$, $\ell_{\max}^\kappa = 1024$, bins of width $\Delta\ell = 30$) against CAMB lensed (solid) and unlensed (dashed) spectra. `TT`, `EE`, and `TE` track the lensed acoustic peaks; the `BB` deficit at high $\ell$ is from truncating the unlensed `E`-mode input at $\ell = 1200$ at this reduced resolution.*

![Full-sky QE N0, cross-spectrum closure, and correlated toy tSZ bias](../figures/cmb_qe_validation.png)

*Left: analytic $N_L^{(0),\kappa}$ for `tt`, `pol`, and `gmv` against `plancklens` (open circles) and 12 unlensed Gaussian `gmv` simulations (squares). Middle: cross-spectrum ratio $\langle\hat\kappa \times \kappa_{\rm in}\rangle / \langle\kappa_{\rm in}^2\rangle$ over 24 clean lensed simulations. Right: adding a correlated, strictly negative toy tSZ map (`15.1` $\mu\mathrm{K}$ RMS) biases `tt` low by 39.7% and `gmv` by 2.6%, whereas an uncorrelated Gaussian foreground with the same $C_\ell$ leaves `tt` unbiased.*

## Limits

- **The tail is Gaussian and uncorrelated** with everything simulated: its power is matched, its correlation with the last shells is dropped.
- **Horizon-scale gauge mismatch below $\ell \approx 12$.** Pure banded `ncorr = 3` drops distant anticorrelated shell pairs and overshoots full theory by +1.1% at $\ell = 15$ and +6.3% at $\ell = 10$; setting `ncorr_full_below_ell = 50` removes that overshoot down to $\ell = 12$. At $\ell \le 11$, Born projection of synchronous-gauge $\delta_{\rm tot}$ still exceeds CAMB's Weyl potential `PxP` (+1.0% at $\ell = 10$) even with all shell pairs correlated, so $C_\ell^{\rm tail}$ clips to zero there.
- **Shell spectra must be total matter** for unbiased lensing: use `lensing.camb_matter_shell_cls(target="delta_tot")`, not `glass.ext.camb.matter_cls`.
- **The observation model `observe_cmb` is linear** and isotropic in harmonic space apart from the masks; use `lens_cmb` + `observe_cmb_maps` + `reconstruct_cmb_lensing` for field-level lensing reconstruction and foreground biases.
- **Full-sky isotropic QE only.** `reconstruct_cmb_lensing` assumes full-sky coverage and isotropic diagonal filtering; survey masks, anisotropic noise, mean-field subtraction, realisation-dependent $N_L^{(0)}$, and bias hardening are not implemented yet.
- **Lensing `BB` bandlimit.** Lensing $B$-modes at $\ell$ draw significant $E \to B$ power from unlensed modes well above $\ell$; in production runs supply `unlensed_alm` up to $\ell_{\max}^{\rm unl} \gtrsim \ell_{\max} + 500$ (e.g. `nside = 2048`–`4096`).
- **CPU-only SHTs.** Both `ducc0.sht.synthesis_general` and the spin-weighted HEALPix/GL SHTs run on CPU via `ducc0`. Full-resolution (`nside = 2048`–`4096`, $\ell_{\max} \sim 3000$–`4000`) timing and memory remain to be measured on a cluster node.
- **Foreground painting** is separate: pass any foreground map or `alm` (e.g. from a halo painter) into `observe_cmb_maps`.
- Born approximation for `born_cmb_convergence`, as in [`lensing`](lensing.md).
