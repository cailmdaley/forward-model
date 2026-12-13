# Clustering-systematics selection: the field

[`selection`](../../tools/selection.md) against the codes the field uses to model and to remove photometric clustering systematics, on the same Narval nodes (16 cores of an AMD EPYC Zen 2 CPU node) at the same problem sizes, steady state after compilation.
No public code forward-models a physically derived selection with a spatially varying $n(z)$ through to the expected two-point data vector; the comparison is therefore stage by stage.
For the expected spectrum of a selected sample, `selection.expected_cls` agrees with NaMaster's mode-coupling matrix to $2\times10^{-5}$ or better, is 1.0 to 5.6 times faster for one tracer at `nside` 256 to 2048, and 19 to 110 times faster for a 20-shell variable-depth sample, whose shell pairs NaMaster needs one workspace each for; its memory is 0.9 to 1.4 times NaMaster's.
For per-object photometric noise it is 7.4 times faster than `photerr` and closer to DR9's own galaxy depths (8% low, against 24% and 68% high for `photerr`'s GAaP and aperture models).
For making a contaminated catalogue, it is level with `sys_mapping` (12% slower, from the position sampler) and 1.7 times faster than `regressis`'s mock thinning.
For the variable-depth effect itself, `narcissus` reproduces CARDiAC's prediction (Baleato Lizancos & White 2023) to 0.07 percentage points of a 1.4% effect, without Limber, for any per-pixel $n(z)$, in 3.3 s against 71 s.
For removing contamination, the closure with the field's mitigation codes shows that on mocks with real DR9 templates NaMaster deprojection recovers a linear selection to 0.4% and ElasticNet to 4%, but on a nonlinear selection both leave a residual 2.3 to 2.4 times the clean large-scale signal, while the random forest and SYSNet handle nonlinear selections but over-correct by 12–16% when there is nothing to correct; no weighting undoes the dilution by stars.
Every row is in `results/landscape/selection.json`.

![Expected-spectrum cost, mitigation closure and the variable-n(z) effect](../../figures/landscape_selection.png)

*(a) Wall time and (b) peak memory of the expected pseudo-spectrum of a selected sample against `nside` (`lmax = 2 nside`, window `lmax = 3 nside - 1`), for one tracer and for 20 shells: `narcissus` against NaMaster's coupling matrix (for 20 shells, 3 of the 210 shell-pair workspaces timed and scaled). (c) Worst bias of the cleaned spectrum at $\ell < 100$, in units of the per-bandpower statistical error, for each mitigation code and each injected contamination. (d) Fractional change of the angular galaxy spectrum from a spatially varying mean redshift, CARDiAC against `narcissus`.*

## Expected spectrum of a selected sample

Problem: the DR9 south footprint and a linear template selection (8 DR9 maps), the pseudo-spectrum $\langle\tilde C_\ell\rangle$ to `lmax = 2 nside` from a galaxy spectrum to `3 nside - 1`; for 20 shells, a lens sample whose selection differs from shell to shell. `narcissus` evaluates the coupling as a product of correlation functions on Gauss–Legendre nodes; NaMaster (pymaster 3.0.1, built with GSL 2.7, FFTW 3.3.10 and CFITSIO 4.5.0) builds the Wigner-3j coupling matrix per pair of windows and multiplies.

| `nside` | shells | narcissus [s] | NaMaster [s] | speed-up | narcissus [GiB] | NaMaster [GiB] |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 0.18 | 0.2 | 1.0 | 0.63 | 0.54 |
| 256 | 20 | 2.76 | 117.5 * | 42.6 | 1.21 | 0.90 |
| 512 | 1 | 0.47 | 1.4 | 3.0 | 1.09 | 0.74 |
| 512 | 20 | 21.47 | 2337.6 * | 108.9 | 3.37 | 2.41 |
| 1024 | 1 | 1.78 | 7.1 | 4.0 | 1.70 | 1.60 |
| 1024 | 20 | 90.05 | 1698.9 * | 18.9 | 8.68 | 8.30 |
| 2048 | 1 | 9.06 | 50.8 | 5.6 | 4.82 | 5.12 |

\* 3 of the 210 shell-pair workspaces timed and scaled; the scaled times vary by node load (the `nside` 512 point exceeds the 1024 one).

Agreement between the two, one tracer: $1.6\times10^{-5}$ (`nside` 256), $2.6\times10^{-6}$ (512), $4.8\times10^{-7}$ (1024), $1.8\times10^{-7}$ (2048), maximum relative difference over $2 \le \ell \le 2\,$`nside`.
Where NaMaster wins: memory, by up to 1.4 times at `nside` 256–512 for 20 shells (the window cross-spectra of all shell pairs are held at once), and for many spectra sharing one window, where its coupling matrix, once built, is applied in $O(\ell_{\max}^2)$ like ours; a coupling matrix is also what an estimator needs to decouple, which is analysis and stays NaMaster's.

## Photometric noise

| Code | DR9 $\sigma_{\rm gal}/\sigma_{\rm point}$, model/data (16–84%) | $10^6$ galaxies × 3 bands | Per-object seeing | Differentiable |
|---|---|---:|---|---|
| `selection.flux_error` / `observe_fluxes` | 0.918 (0.903–0.932); 1.00 with the fitted noise radius | 0.092 s | yes | yes |
| `photerr` 1.6.0, `auto` aperture | 1.68 (1.57–1.78) | 0.685 s | no (one PSF per band) | no |
| `photerr` 1.6.0, GAaP | 1.24 (1.19–1.28) | — | no | no |

The data column is DR9's ratio of point-source to galaxy (0.45″ exponential) depth, per pixel, against each code's extended-source scaling at the pixel's seeing. `photerr` models aperture photometry, which is noisier than DR9's model fits; that is a difference of survey, not a bug.

## Contaminated catalogues

Problem: `nside` 1024, 8 DR9 templates, a linear multiplicative selection, about 0.3 galaxies per arcmin² over the DR9 south footprint (13 million galaxies).

| Code | Wall time [s] | Peak memory [GiB] | Galaxies |
|---|---:|---:|---:|
| narcissus (`template_selection` + `galaxies.sample_positions_from_delta`) | 1.91 | 3.44 | 15061769 |
| `sys_mapping` 1.4.7 (`apply_contamination` + GLASS sampling) | 1.71 | 3.43 | 15061328 |
| `regressis` 1.0.0 (`create_flag_imaging_systematic`, thinning a 1.6× denser mock) | 3.24 | 4.43 | 15331681 |

`narcissus` loses 12% to `sys_mapping`; the difference is in the position sampler (GLASS's against `galaxies.sample_positions_from_delta`), which the galaxies page covers. `regressis` only thins an existing mock and its time excludes making that mock.

## Mitigation closure

Contamination injected into narcissus lognormal mocks (`nside` 256, DR9 south templates); each mock is generated twice from the same matter field, and the table gives the mean fractional bias of the cleaned spectrum against its clean twin, averaged over $\ell < 100$, and in brackets the worst bandpower bias at $\ell < 100$ in units of one realisation's statistical error. *null*: no contamination. *linear*: $S = 1 + \sum_k a_k t_k$, 7.5% rms. *nonlinear*: product form with quadratic terms, stellar obscuration and a 3% unclustered stellar population. *physical*: the DESI-ELG selection predicted from COSMOS2020 through the DR9 conditions (1.4% rms). NaMaster's deprojection bias is corrected with the true input spectrum.

| Method | null | linear | nonlinear | physical | time per mock [s] |
|---|---:|---:|---:|---:|---:|
| none (30 mocks) | +0.0% (0.0) | +6045.0% (974.1) | +5386.9% (886.7) | +25.6% (3.3) | 0 |
| true selection (30 mocks) | +0.0% (0.0) | -0.8% (0.2) | -5.6% (1.0) | -1.0% (0.3) | 0 |
| NaMaster deprojection (30 mocks) | -0.6% (0.1) | +0.4% (0.5) | +240.1% (21.7) | +0.6% (0.2) | 3 |
| ISD (DES, linear, `sys_mapping`) (30 mocks) | -1.6% (0.2) | +16.9% (1.2) | +245.1% (22.9) | +0.5% (0.3) | 2 |
| ElasticNet (DES, `sys_mapping`) (30 mocks) | -2.2% (0.3) | -4.3% (0.5) | +232.8% (19.2) | -2.4% (0.4) | 335 |
| random forest (`regressis`) (4 mocks) | -12.5% (1.0) | -11.8% (1.2) | -15.0% (1.2) | -11.8% (1.0) | 308 |
| MLP (`regressis`) (4 mocks) | -4.0% (0.7) | -0.7% (0.9) | -7.1% (0.8) | -3.3% (0.7) | 227 |
| SYSNet (4 mocks) | -16.1% (1.0) | -14.6% (1.0) | -22.3% (1.8) | -16.0% (1.1) | 1010 |

What the closure shows. On a linear selection, NaMaster deprojection and the MLP recover the clean spectrum to better than 1% at $\ell < 100$ and ElasticNet over-corrects by 4%; ISD with linear fits and a threshold of 2 stops early and leaves +17%; the random forest and SYSNet remove 12–16% of the real large-scale power even when there is nothing to remove (null row), the over-correction the DESI papers mitigate with feature selection. On the nonlinear selection every method that is linear in the templates leaves a residual 2.3 to 2.5 times the clean signal at $\ell < 100$, and the flexible ones recover it to 7–22% below the truth. The physical selection is weak (1.4% rms) and nearly linear in the templates, so the linear methods recover it to 0.5–2.4%. No method, the true weight included, undoes additive stars: weighting corrects the mean density but the unclustered stars still dilute the clustering by $(1 - f_\star)^2$, −5.6% for $f_\star$ = 3%. The two DES methods are run through `sys_mapping`'s implementations, since the DES code is not public.

![Bias of each mitigation method against the clean twin](../../figures/selection_mitigation_closure.png)

*Mean bandpower bias of the cleaned spectrum against its clean twin, in units of one realisation's statistical error, for each injected contamination. Grey dashed: no correction; black: weighting by the true selection.*

## Variable-depth spectra

Problem: CARDiAC's own example (Baleato Lizancos & White 2023): a Gaussian $n(z)$ centred on $z = 0.59$ with $\sigma_z = 0.06$, its mean shifted pixel by pixel by a template of rms 0.01 (`MockTemplate`, power-law spectrum, `nside` 128), linear bias 1.6, full sky. `narcissus` takes CARDiAC's per-pixel selection function, bins it in redshift, and runs `shell_visibility` and `expected_cls` on 40 shells of width 0.02 with CAMB shell spectra.

| | CARDiAC 1.1.6 | `narcissus` |
|---|---|---|
| $\Delta C_\ell / C_\ell$, $50 \le \ell \le 256$ | 1.37–1.48% | 1.35–1.43% |
| Method | Limber, mode-coupling and additive terms, Wigner-3j sums | exact pseudo-spectrum of the shell-weighted field, no Limber |
| Wall time | 71 s (10 multipoles, serial) | 3.3 s (all $\ell \le 256$; CAMB shell spectra precomputed) |
| Also gives | cosmic shear and galaxy–galaxy lensing for Gaussian $n(z)$ | any per-pixel $n(z)$, masks, lensing weights, gradients |

The two agree on the effect, including its template-specific wiggles in $\ell$, to within 0.07 percentage points; narcissus is 3% lower on average, as expected from the triangular shell windows widening the $n(z)$ by $\Delta z^2/6$. The mean-$n(z)$ spectra themselves differ by 5–7% (CARDiAC's Limber projection of its own CAMB set-up against narcissus's shell spectra), which cancels in the ratio. CARDiAC needed three changes to run under SciPy 1.18 and NumPy 2.5 ([upstream notes](selection-upstream.md)); run in parallel after JAX had started threads, its process pool deadlocked, so it runs serially here.

## Capability

| Code | Run here | What it does and does not do |
|---|---|---|
| narcissus.selection | measured | template (linear, exponential, quadratic, product), stellar obscuration and contamination; physical selection from extinction, depth and seeing through any cut; per-pixel n(z); exact expected pseudo-spectra for clustering, galaxy-galaxy lensing and convergence; truth and organised randoms; differentiable throughout except sampling |
| NaMaster 3.0.1 | measured | mode-coupling matrices and template deprojection; computes the coupling of any window but has no model of how a selection arises; one workspace per window pair, O(lmax^3) |
| sys_mapping 1.4.7 | measured | linear additive+multiplicative and per-template nonlinear contamination of an overdensity map, GLASS mocks, ISD, ElasticNet, MCMC fits; real-space two-point correction for linear models; no physical selection, no n(z) variation |
| regressis 1.0.0 | measured | random-forest, MLP and linear regression of target density on templates (k-fold); thins mocks by inverse weights; no physical selection, no n(z) variation |
| SYSNet (sysnetdev) | measured | neural-network regression of density on templates with Poisson likelihood; mitigation only |
| photerr 1.6.0 | measured | LSST-style per-object magnitude errors with aperture/GAaP extended-source scaling and per-object depth; one PSF size per band (no seeing map); NumPy, not differentiable; no selection or spatial output |
| CARDiAC 1.1.6 | measured | Limber prediction of the clustering bias from anisotropic Gaussian n(z) (mean, width, interloper templates); full sky; needs SciPy < 1.14 and Numba (patched here) |
| GLASS | documentation | accepts a visibility map when sampling positions; no selection model |
| Balrog (DES) / Obiwan (DESI) | documentation | image-level injection that measures the transfer function and detection probability on real images; the most faithful selection but costs CPU-years and is not differentiable; not run here |
| Euclid visibility mask | documentation | detection probability per position and redshift from depth maps and a luminosity function (Euclid prep. XCII); the same construction as selection_function, built for the spectroscopic survey; code not public |
| KiDS organised randoms | documentation | SOM-based randoms (Johnston et al. 2021); code not public; reimplemented as selection.organised_visibility |
