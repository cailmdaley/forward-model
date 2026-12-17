# `selection`: how observing conditions imprint on a galaxy sample

## What it does

A photometric galaxy sample is never selected uniformly across the sky.
Dust dims galaxies, stars hide some and leak into the sample, and the depth and seeing of the imaging decide what is detected and how noisy its photometry is.
The observed density is therefore the true density modulated by a *selection function* $S(\hat n)$, and the sample's redshift distribution $n(z)$ changes with position too.
`selection` forward-models both, at three levels.

**Template contamination.** From survey-property maps $t_k$ ("templates": extinction, stellar density, depth, seeing, airmass, sky brightness, as plain HEALPix arrays), `template_selection` returns $S = 1 + \sum_k (a_k t_k + q_k t_k^2)$, its exponential, or the product $\prod_k (1 + a_k t_k + q_k t_k^2)$, the forms DES, BOSS and DESI weights assume. `stellar_obscuration` gives the area left unmasked by stars, and `observed_density` adds an unclustered stellar population. All of these are differentiable in the coefficients.

**Physically derived selection.** `selection_function` takes a galaxy population (true magnitudes, sizes, redshifts) and the conditions in each pixel. It averages a user-defined cut over realisations of the observation and returns the selected fraction $S(\hat n)$ and the selected $n(z\,|\,\hat n)$. The selection is then a consequence of the conditions, with no fitted coefficient, as in the Euclid visibility mask.
- The default observation, `observe_photometry`, models sky-limited Gaussian photometry: bands dimmed by extinction, noise from the depth grown with the galaxy's size relative to the seeing, and an optional dereddening with a possibly wrong dust map.
- Any other observation model with the signature `observe(key, truth, conditions) -> measured`, such as the transfer function learned from image injections by [`transfer`](transfer.md) (`transfer.observer(model, features)`), replaces it without changing anything downstream. Blending inputs enter as per-pixel neighbour summaries among the conditions.
- `noise_from_maps` turns per-object depth, seeing FWHM and Galactic $E(B - V)$ maps (for example queried from [`HealpixSkyConditions`](contracts.md)) into a per-object [`population.NoiseModel`](population.md) and multiplicative dust transmission factor, in either absolute-depth (`flux_error`) or relative-depth mode.
- `magnification_response` differentiates the selected count $\ln N(\kappa)$ with respect to lensing convergence $\kappa$ at $\kappa = 0$ through magnified fluxes $\mu F$, magnified sizes $\sqrt{\mu}\,r$ (`include_size=True`), any observation model, and any single- or multi-bin selection cut, returning `dlnN_dkappa`, $\alpha = \frac{1}{2}\,d\ln N/d\kappa$, $s = \frac{1}{5}\,d\ln N/d\kappa$, and $c_{\rm mag} = 2(\alpha - 1) = 5s - 2$. By default (`dkappa=None`) it evaluates exact forward-mode autodiff (`jax.jvp`) with fixed random keys; passing a positive `dkappa` switches to common-random-number central finite differences for hard (non-differentiable) cuts.

**Spectra, mocks and randoms.**
- `shell_visibility` turns $n(z\,|\,\hat n)$ into per-shell visibilities for [`clustering.sample_galaxies`](clustering.md).
- `overdensity_weights` writes the observed field as $\sum_s w_s(\hat n)\,f_s(\hat n) + c(\hat n)$.
- `expected_cls` gives its exact expected pseudo-spectrum for densities, convergence and shear (EE, BB and density–shear), the multiplicative cross-terms and E-to-B leakage included. It evaluates the Wigner-3j mode coupling as a product of correlation functions, at $O(\ell_{\max}^2)$ cost and differentiably.
- `apply_selection` thins an existing catalogue; `sample_randoms` draws randoms that follow $S$ and the local $n(z)$; `organised_visibility` builds KiDS-style organised randoms.

On the DESI Legacy Imaging DR9 footprint with its real templates, `expected_cls` matches contaminated mocks to $\chi^2/\ell = 1.02$, where ignoring the cross-terms gives 2.08. It agrees with NaMaster's coupling matrices to $4\times10^{-6}$ (shear) and $2\times10^{-5}$ (density), and is up to 5.6 times faster for one tracer and 19 to 110 times faster for 20-shell variable-depth samples.
From COSMOS2020 galaxies and the DR9 conditions, the physical selection reproduces the DESI ELG target density's trend with galaxy depth, without fitting. It does not reproduce the extinction, seeing and stellar-density trends, so those come from something other than photometric noise.

The templates and observing conditions can be built with [`skymaps`](skymaps.md), from a survey's exposures or a synthetic survey.

## Use it

```python
import jax, jax.numpy as jnp
from narcissus.galaxies import clustering
from narcissus.survey import selection, transfer

# Template contamination from real maps.
t = selection.standardize_templates(templates, mask)                    # (K, npix)
S = selection.template_selection(t, a, quadratic=q, form="product")     # (npix,)
cat = clustering.sample_galaxies(deltas, shells, z, nz, ngal, key, visibility=S * mask)

# Physically derived selection: any cut on what the survey measures.
def cut(m):                                     # m["flux"], m["flux_err"] (N, B) nanomaggies; m["resolution"] (N,)
    g, r, z = (selection.magnitude(m["flux"][..., i]) for i in range(3))
    return ((g < 23.4) & (r - z > 0.15)).astype(g.dtype)

conditions = {"depth": depth, "psf_fwhm": psf, "extinction": ebv[:, None] * R, "dereddening": ebv[:, None] * R}
frac, nz_pix = selection.selection_function(
    cut, {"mag": mag, "size": hlr}, z_pop, jax.random.key(0), z_edges=z_edges, conditions=conditions,
)                                                # (P,), (P, Z); observe=selection.observe_photometry by default

# A learned observation model instead: a fitted `transfer` emulator. `features` builds the model's named
# (N,) input columns from the population and one pixel's conditions (per-band conditions split by name,
# depth margins, blending features from per-pixel neighbour summaries); the DES Y6 version, with
# `condition_names`, `r_b` and `blending`, is `_features` in scripts/validate_transfer.py.
def features(truth, cond):
    n = truth["mag_i"].shape[0]
    cols = {k: truth[k] for k in ("mag_g", "mag_r", "mag_i", "mag_z", "size", "fracdev", "e_abs")}
    cols.update({k: jnp.broadcast_to(cond[k], (n,)) for k in condition_names})
    cols.update({f"margin_{b}": cond[f"depth_{b}"] - truth[f"mag_{b}"] - r_b[b] * cond["ebv"] for b in "griz"})
    cols.update(blending(truth, cond))
    return cols

model = transfer.load("des_y6_maglim_bin2.npz")             # selection into MagLim++ bin 3
frac, nz_pix = selection.selection_function(lambda m: m["weight"], truth, z_pop, key, z_edges=z_edges,
                                            conditions=conditions, observe=transfer.observer(model, features),
                                            n_draws=1)       # p_det is deterministic: one draw suffices

# Variable depth in a mock, and the expected spectra of the selected samples.
vis = selection.shell_visibility(nz_pix, nz_parent, z_edges, shells)          # (S, npix)
w, c = selection.overdensity_weights(vis, mask, shell_fractions=f_s, bias=b_s)
cl_gg = selection.expected_cls(cls_dd, w, lmax=1000, offset_a=c)
ee_bb = selection.expected_cls(cls_ee, w_src, lmax=1000, spins=(2, 2))       # w_src = source counts x Born weights
cl_gE = selection.expected_cls(cls_dE, w, w_src, lmax=1000, spins=(0, 2))

ra, dec, zr = selection.sample_randoms(1.0, key, visibility=frac_map, nz=nz_map, z_edges=z_edges)

# Per-object NoiseModel from spatial sky maps, and exact magnification response through a cut.
noise_map, dust_trans = selection.noise_from_maps(
    depth_obj, snr=5.0, base_noise=base_noise, psf_fwhm=seeing_obj,
    ebv=ebv_obj, extinction_coeffs=R_ext,
)
observe_mag = lambda k, f, r: pop.observe(f * dust_trans, r, k, noise_map, detection_band=2)
resp = selection.magnification_response(
    cut_bins, observe_mag, flux_true, jax.random.key(0), size=hlr_true,
)  # resp.alpha, resp.s, resp.c_mag, resp.counts; pass dkappa=0.01 for hard cuts
```

Depths are 5σ point-source limiting magnitudes, extinctions in magnitudes, sizes half-light radii and PSF sizes FWHM in arcsec, fluxes nanomaggies ($m = 22.5 - 2.5\log_{10}F$).
`selection_function` reuses the same random keys for every pixel, so $S(\hat n)$ has no pixel-to-pixel Monte Carlo noise. Its cost scales as population × pixels × draws: $1.1\times10^{8}$ evaluations per second on 16 CPU cores and $5.1\times10^{8}$ on an A100 MIG slice.

## Checked against

| Check | Result |
|---|---|
| Contaminated density spectra vs 100 mocks (linear; nonlinear with stars) | $\chi^2/\ell$ = 1.02, 1.09 (2.08, 2.56 without cross-terms) |
| Coupling vs NaMaster 3.0.1: density, `nside` 256–2048 | $\le 1.6\times10^{-5}$ relative |
| Coupling vs NaMaster: shear EE / BB / density–shear | $3.6\times10^{-6}$ / $4\times10^{-12}$ (of max) / $6.6\times10^{-6}$ relative |
| Coupling vs brute-force Wigner 3j (spin 0, 2, 0×2) | $10^{-8}$ relative (`tests/test_selection.py`) |
| Variable-depth lens, lens × convergence, convergence vs 40 shell mocks | $\chi^2/\ell$ = 1.14, 1.12, 1.15; within 1.5% at $\ell \ge 50$ |
| Variable-depth shear EE, BB, lens × shear vs 20 mocks with shear at source positions | within 0.7% at $30 \le \ell \le 512$ (`nside` 512); at `nside` 256, BB +0.8% above $\ell = 300$ from pixelisation |
| Varying-$n(z)$ clustering bias vs CARDiAC 1.1.6 | 1.35–1.43% vs 1.37–1.48% of $C_\ell$ |
| Extended-source noise vs DR9 galaxy depths | 8% low; exact with noise radius 1.26 $r_{1/2}$ (photerr 24–68% high) |
| DESI ELG density vs galaxy depth, no fit | 5.2% predicted, 2.9% observed swing (DECaLS); 2.7%, 4.4% (DES) |
| DESI ELG density vs $E(B-V)$, seeing, stellar density | not reproduced |
| Randoms from the forward-model selection, $w(\theta)$ vs clean twin | within 2σ (+1.7% / +2.9%); organised randoms +7.5% / +29% |
| Mitigation closure with NaMaster, DES ISD and ElasticNet, regressis, SYSNet | on null mocks, linear methods remove ≤ 2% of large-scale power, random forest 13 ± 1%, SYSNet 18 ± 1%; on nonlinear contamination linear methods leave 2.4× the signal |
| Gradients, depth → `selection_function` → `expected_cls` | $10^{-5}$ against finite differences |
| `magnification_response` vs closed-form noisy power-law integral (50k objects, 32 draws) | within 0.14–0.84% for sigmoid width $\tau/F_{\rm cut} \le 0.0625$ ($3.6\times10^{-8}$ vs smooth FD); hard-cut FD +0.57% |
| 5-bin tomographic `population` + `noise_from_maps` + `frostz` (70k galaxies, 8 draws) | AD vs smooth FD $8.3\times10^{-5}$ relative; AD vs hard-cut FD within $1.01\sigma$ in all 5 bins with 1.8–2.6× smaller SE; `noise_from_maps` sky noise matches `flux_error` to machine precision |

The full account, with figures, is on the [validation page](../validation/selection.md); the comparison with the field's codes is on the [landscape page](../validation/landscape/selection.md).
Reproduce with `python scripts/validate_selection.py {stage, closed-form, trend, sources-nz, variable-depth, shear, randoms, cardiac}`, `python scripts/validate_selection_mitigation.py`, and `python scripts/validate_magnification_response.py` (`results/magnification_response_validation.json`, 8 CPUs / 32 GB via `slurm/run.sh`).

![Magnification response closure against analytic flux cut and 5-bin population + frostz selection](../figures/magnification_response_validation.png)

*Left: relative error of forward-mode autodiff `magnification_response` against the exact Gaussian-integral derivative on a noisy power-law sample as a function of sigmoid width $\tau/F_{\rm cut}$, compared with hard-cut finite differences ($\Delta\kappa = 0.01$). Right: 5-bin tomographic $\alpha_{\rm mag}(z)$ through `population.observe` (with `noise_from_maps`) and `frostz` photo-$z$ quality cuts, comparing smooth AD against hard-cut FD, flux-only magnification, and the naive single-band $i$-magnitude count slope.*
The inputs are downloaded into `$SELECTION_SCRATCH/data`: the DR9 `pixweight-1-dark.fits` map (`data.desi.lbl.gov/public/ets/target/catalogs/dr9/1.1.1/pixweight/main/resolve/dark/`), the SFD and CSFD maps (Zenodo 8207175) and the COSMOS2020 CLASSIC catalogue. The external codes (`pymaster`, `sys_mapping`, `regressis`, `sysnet`, `cardiac`, `photerr`) go on `PYTHONPATH`.

## Limits

- **Gaussian photometry by default.** Sky-limited Gaussian noise misses blending, sky-subtraction errors, Tractor's model choice and the non-Gaussian tails that image injection (Balrog, Obiwan) measures. That is why the DESI test reproduces the depth trend but not the seeing, stellar-density and extinction trends. A learned observation model plugs in through `observe`; template contamination covers effects not yet understood.
- **Population.** The validation's population is one 1.6 deg² field (COSMOS2020), with HSC photometry used as DECam. Its predicted $n(z)$ carries that field's large-scale-structure spikes, and its ELG density is 27% above DESI's.
- **Smooth cuts for gradients.** With hard cuts the Monte Carlo average is piecewise constant in the parameters; gradients need sigmoids, which bias the selection and `magnification_response` by the cut width squared (keeping $\tau/F_{\rm cut} \lesssim 0.06$ keeps the magnification bias under 1%; pass `dkappa > 0` for hard cuts).
- **Isotropic fields independent of the selection.** `expected_cls` assumes the selection does not correlate with the fields it modulates, so magnification and obscuration by the galaxies themselves are outside it. Shear B modes in the input are assumed zero.
- **Pixel scale.** `expected_cls` describes the continuous product of weights and fields; on a HEALPix grid the two differ above $\ell \approx$ `nside` (shear BB +0.8% at $\ell > 300$ for `nside` 256, gone at `nside` 512). Use `nside` ≥ the largest multipole compared.
- **Shell resolution.** Within a shell, galaxies keep the parent $n(z)$; shells must be narrower than the $n(z)$ features that vary.
- **Sampling is not differentiable.** `apply_selection`, `sample_randoms` and `organised_visibility` are discrete.
