# `selection`: how observing conditions imprint on a galaxy sample

## What it does

A photometric galaxy sample is never selected uniformly across the sky.
Galactic dust dims every galaxy, stars hide galaxies behind their masks and leak into the sample, and the depth and seeing of the imaging decide what is detected and how noisy its photometry is.
The observed galaxy density is therefore the true density modulated by a *selection function* $S(\hat n)$, and the redshift distribution $n(z)$ of the sample changes with position too.
`selection` forward-models both, at three levels.

**Template contamination.** Given survey-property maps $t_k(\hat n)$ ("templates": extinction $E(B-V)$, stellar density, depth, seeing, airmass, sky brightness, exposure count, as plain HEALPix arrays), `template_selection` returns $S = 1 + \sum_k (a_k t_k + q_k t_k^2)$, its exponential, or the product $\prod_k (1 + a_k t_k + q_k t_k^2)$, the forms DES, BOSS and DESI weights assume.
`stellar_obscuration` gives the area left unmasked by stars, $e^{-\sum_m n_{\star,m} A_m}$, and `observed_density` adds an unclustered stellar population that passes the galaxy cuts.
All of it is differentiable in the coefficients.

**Physically derived selection.** Given a galaxy population (intrinsic magnitudes, half-light radii, redshifts: from a deep catalogue, or from a population model) and the conditions at a position (reddening, point-source depth and PSF size per band), `observe_fluxes` draws the photometry a survey would measure: each band dimmed by $A_b = R_b E(B-V)$, Gaussian sky noise from the depth, enlarged for extended sources by the noise-equivalent area, $\sigma = \sigma_{\rm point}\sqrt{1 + (2 r_{1/2}/{\rm FWHM})^2}$, and optionally dereddened with a (possibly wrong) dust map.
`selection_function` averages any user-defined cut over noise realisations and over the population, pixel by pixel, and returns the selected fraction $S(\hat n)$ and the selected $n(z\,|\,\hat n)$.
The selection is then a consequence of the conditions, not a fitted coefficient; with a smooth cut it is differentiable in the conditions, the population and the cut's parameters.
This is the construction of the Euclid spectroscopic visibility mask (detection probability marginalised over a luminosity function, per position and redshift), for any photometric cut.

**Spectra, mocks and randoms.**
`shell_visibility` turns $n(z\,|\,\hat n)$ into one visibility per matter shell, which [`galaxies.sample_galaxies`](galaxies.md) accepts directly, so a mock catalogue carries the variable depth.
`overdensity_weights` writes the observed overdensity as $\delta_{\rm obs} = \sum_s w_s(\hat n)\,\delta_s(\hat n) + c(\hat n)$, and `expected_cls` gives its exact expected pseudo-spectrum,

$$\langle \tilde C^{ab}_\ell \rangle = \sum_{ss'} \sum_{\ell'} M_{\ell\ell'}[w^a_s, w^b_{s'}]\, C^{ss'}_{\ell'} + \tilde C^{c_a c_b}_\ell ,$$

the mode-coupling of each shell spectrum by the cross-spectrum of its weight maps (the multiplicative cross-terms of the contamination) plus the deterministic imprint.
It is evaluated as a product of correlation functions on Gauss–Legendre nodes, which equals the Wigner-3j coupling matrix exactly and costs $O(\ell_{\max}^2)$ instead of $O(\ell_{\max}^3)$; it is differentiable in the spectra and in every map, so gradients flow from a dust coefficient or a magnitude limit to the clustering and galaxy–galaxy-lensing data vector.
`apply_selection` thins an existing catalogue (an N-body mock, say) by a selection map; `sample_randoms` draws randoms whose positions follow $S(\hat n)$ and whose redshifts follow the local $n(z\,|\,\hat n)$; `organised_visibility` builds the data-driven random density of KiDS's organised randoms (Johnston et al. 2021): a self-organising map of the pixels' template values, its cells grouped hierarchically, each group given its mean galaxy density.

On the DESI Legacy Imaging DR9 footprint with its real extinction, stellar-density, depth and seeing maps, `expected_cls` matches 100 contaminated mock catalogues to $\chi^2/\ell = 1.02$ over 511 multipoles (ignoring the multiplicative cross-terms gives 2.08), agrees with NaMaster's coupling matrix to $2\times10^{-5}$, and is up to 5.6 times faster for one tracer and 19 to 110 times faster for a 20-shell variable-depth sample.
Fed the COSMOS2020 galaxies and the DR9 conditions, the physical selection reproduces the form and size of the DESI ELG target density's dependence on extinction-corrected galaxy depth (a 5% predicted against a 3% observed swing in DECaLS, 2.6% against 4.4% in DES) with no fitted coefficient; the extinction, seeing and stellar-density trends of the same targets it does not reproduce, which says those come from something other than photometric noise.

## Use it

```python
import jax, jax.numpy as jnp
from narcissus import galaxies, selection

# Template contamination: real DR9 maps, standardized on the footprint.
t = selection.standardize_templates(templates, mask)                  # (K, npix)
S = selection.template_selection(t, a, quadratic=q, form="product")   # (npix,)
S = S * selection.stellar_obscuration(star_density, mask_area=2e-5)   # deg^-2, deg^2
cat = galaxies.sample_galaxies(deltas, shells, z, nz, ngal, key, visibility=S * mask)

# Physically derived selection: a DESI-like ELG cut through DR9 conditions.
def cut(flux, flux_err, resolution):           # fluxes in nanomaggies, (..., N, B)
    g, r, z = (selection.magnitude(flux[..., i]) for i in range(3))
    return ((g < 23.4) & (r - z > 0.15)).astype(flux.dtype)

frac, nz_pix = selection.selection_function(
    cut, mag, z_pop, jax.random.key(0), z_edges=z_edges,
    ebv=ebv, depth=depth, extinction_coefficients=R, size=hlr, psf_fwhm=psf, ebv_map=ebv,
)                                               # (P,), (P, Z)

# Variable depth in a mock, and the exact expected spectrum of the selected sample.
vis = selection.shell_visibility(nz_pix, nz_parent, z_edges, shells)          # (S, npix)
w, c = selection.overdensity_weights(vis, mask, shell_fractions=f_s, bias=b_s)
cl_gg = selection.expected_cls(shell_cls, w, lmax=1000, offset_a=c)          # pseudo-C_ell
cl_gk = selection.expected_cls(shell_cls, w, mask * q_source.T, lmax=1000)  # x convergence

# Randoms that know the selection.
ra, dec, zr = selection.sample_randoms(1.0, key, visibility=frac_map, nz=nz_map, z_edges=z_edges)
```

Depths are point-source limiting magnitudes at signal-to-noise `snr` (default 5); sizes are half-light radii and PSF sizes FWHM, in arcsec; fluxes are nanomaggies ($m = 22.5 - 2.5\log_{10}F$).
`selection_function` reuses the same noise draws for every pixel, so $S(\hat n)$ has no pixel-to-pixel Monte Carlo noise; its cost is population × pixels × draws, about $1.1\times10^{8}$ population-pixel-draw evaluations per second on 16 CPU cores and $5.1\times10^{8}$ on an A100 MIG slice (`a100_1g.5gb`): a 75,000-galaxy population over 63,000 pixels at `nside` 128 with 8 draws takes 210 s on CPU.

## Checked against

All validation runs on the DR9 south footprint (DECaLS and DES, `FRACAREA` > 0.95, $E(B-V) < 0.15$; about 13,000 deg²), with the DR9 survey-property maps (`pixweight-1-dark`, Legacy Surveys DR9) as templates and conditions, and COSMOS2020 (Weaver et al. 2022; HSC $g, r, z$, HST half-light radii, LePhare redshifts; 72,000 galaxies and 3,400 stars over 1.59 deg²) as the galaxy population.

| What | Reference | Agreement | Source |
|---|---|---|---|
| Expected pseudo-spectrum of a linearly contaminated sample (8 templates, 7.5% rms selection), `nside` 256, $2 \le \ell \le 512$ | 100 narcissus mocks (Poisson-sampled, same templates) | $\chi^2/\ell = 1.02$; binned ratio within 1.4%; dropping the multiplicative cross-terms gives $\chi^2/\ell = 2.08$ | `results/selection_closed_form.json` |
| Same, product form with quadratic terms, stellar obscuration and a 3% unclustered stellar population | 100 narcissus mocks | $\chi^2/\ell = 1.09$ (2.56 without cross-terms) | same |
| Mode coupling inside `expected_cls` | NaMaster 3.0.1 `NmtWorkspace.couple_cell`, one tracer, `nside` 256 to 2048 | max relative difference $1.6\times10^{-5}$ to $1.8\times10^{-7}$ | `results/landscape/selection.json` |
| Same, brute force | Wigner-3j coupling matrix (`ducc0.misc.wigner3j_int`) | $10^{-10}$ relative | `tests/test_selection.py` |
| Variable-depth lens sample (20 shells, DESI-ELG selection), its cross-spectrum with the convergence of a variable-depth source sample, and the source convergence auto-spectrum | 40 narcissus lognormal shell mocks through `galaxies.sample_galaxies` with per-shell visibility | $\chi^2/\ell$ = 1.17, 1.12, 1.15 over $2 \le \ell \le 512$; within 1% for $\ell \ge 50$ | `results/selection_variable_depth.json` |
| Change of the galaxy spectrum from a spatially varying mean redshift (Gaussian $n(z)$ in comoving distance, $\bar z = 0.59$, $\sigma_z = 0.06$, shift rms 0.01, `nside` 128, 40 shells) | CARDiAC 1.1.6 (Baleato Lizancos & White 2023), same per-pixel $n(z)$ | $\Delta C_\ell / C_\ell$ = 1.35–1.43% against 1.37–1.48% for $50 \le \ell \le 256$, including the template-specific wiggles; narcissus 3% lower on average, as expected from the shell windows widening $n(z)$ by $\Delta z^2/6$ | `results/selection_vs_cardiac.json` |
| Extended-source noise $\sigma_{\rm gal}/\sigma_{\rm point}$ for DR9's 0.45″ exponential galaxy | DR9 `GALDEPTH`/`PSFDEPTH` and `PSFSIZE`, 266,000 pixels | model/data 0.918 (16–84%: 0.903–0.932) with the half-light radius; exact with a noise radius of 1.26 $r_{1/2}$ fitted on the footprint (photerr: 1.68 `auto`, 1.24 `gaap`) | `results/landscape/selection.json` |
| `observe_fluxes`, `selection_function` against analytic Gaussian thresholds | $\Phi((F - F_{\rm cut})/\sigma)$ | 0.4% with 4,000 draws | `tests/test_selection.py` |
| Gradients: template coefficients, depth, and depth → `selection_function` → `shell_visibility` → `expected_cls` | central finite differences | $10^{-5}$ relative or better | `tests/test_selection.py` |
| DESI DR9 ELG target density against extinction-corrected galaxy depth $g$ (10 percentile bins) | DESI `pixweight` ELG density | peak-to-peak swing 5.2% predicted, 2.9% observed (DECaLS); 2.6% and 4.4% (DES); shallow regions gain targets in both, by Eddington scattering of faint galaxies over the fibre-magnitude limit | `results/selection_desi_elg_trend.json` |
| Same, against $E(B-V)$, seeing and stellar density | DESI `pixweight` | not reproduced: observed swings of 11.6%, 6.8% and 9% (DECaLS) against predicted 4.4%, 2.3% and 7.7%, the last two of opposite sign | same |
| Mean density of the selected sample | DESI ELG targets | 3,095 deg$^{-2}$ predicted (2,870 noiseless galaxies, 90 stars) against 2,439 (DECaLS) and 2,293 (DES) | same |
| Randoms from the forward-model selection (`sample_randoms` with $S$) | Landy–Szalay $w(\theta)$ (TreeCorr) of the uncontaminated twin, 8 mocks | mean fractional bias +1.7% at $\theta < 0.5°$ and +2.9% above, every bin within 2σ of zero (uniform randoms: +197% and ×61) | `results/selection_randoms.json` |
| Organised randoms (`organised_visibility`, 100 groups) | same | +7.5% at $\theta < 0.5°$, +29% above (10 groups: +20%, +218%): groups of pixels cannot follow a continuous selection exactly | same |
| Closure: contamination injected into 30 paired mocks, removed by NaMaster deprojection, DES ISD and ElasticNet (`sys_mapping`), `regressis` random forest and MLP, and SYSNet (4 mocks each) | the uncontaminated twin of each mock | linear contamination: NaMaster and the MLP leave $< 1\%$ at $\ell < 100$, ElasticNet −4%, ISD +17%, random forest and SYSNet over-correct by 12–15% (and by 12–16% with no contamination at all); with quadratic, product, obscuration and star terms the linear methods leave +230–245%; a weight cannot undo additive stars, which dilute the spectrum by $(1 - f_\star)^2$ (−5.6% for $f_\star$ = 3%) even with the true selection | `results/selection_mitigation.json`, [landscape](../validation/landscape/selection.md) |

![Expected spectra of contaminated samples against mocks](../figures/selection_closed_form.png)

*Pseudo-spectra of 100 contaminated mocks over the DR9 south footprint against `expected_cls` (solid), the same model without the multiplicative cross-terms (dashed) and the uncontaminated spectrum (dotted). Top: the contamination dominates below $\ell \approx 100$. Bottom: residuals; the mocks follow the full model, and the model without cross-terms drifts low by 0.5–0.9% at $\ell > 50$.*

![DESI ELG density trends against the physical selection](../figures/selection_desi_elg_trends.png)

*DESI DR9 ELG target density, relative to its mean, in percentile bins of each survey property (points; DECaLS filled, DES open), and the density the physical selection predicts from COSMOS2020 through the same conditions (solid; dotted: sky reddened by CSFD but dereddened with SFD). The galaxy-depth trend is reproduced in form and size; the others are not. Last panel: predicted $n(z)$ of the 10% shallowest and deepest DECaLS pixels.*

![Variable-depth spectra against shell mocks](../figures/selection_variable_depth.png)

*Lens auto-spectrum, lens–convergence cross-spectrum and convergence auto-spectrum of variable-depth samples: 40 shell mocks against `expected_cls` with the per-pixel $n(z)$ (solid) and with the footprint-mean $n(z)$ under the same angular selection (dashed). The varying $n(z)$ moves the lens auto-spectrum by 0.3–0.6% for $\ell > 30$, the cross-spectrum by −7 to −8.5% and the convergence auto-spectrum by +3 to +7%, because deep regions hold both more and more distant sources. Across the footprint the selected ELGs' mean redshift ranges from 1.06 to 1.13 (5th to 95th percentile of pixels).*

![Randoms against the clean twin](../figures/selection_randoms.png)

*Landy–Szalay $w(\theta)$ of a contaminated mock with uniform, truth (`sample_randoms` with the forward-model selection) and organised randoms, against its uncontaminated twin (8 mocks). Right: fractional bias; truth randoms are unbiased within the errors, organised randoms leave 7–30% (100 groups) or 20–500% (10 groups) at large separations.*

Reproduce with

```bash
sbatch --account=<account> --cpus-per-task=1 --mem=40G --time=00:40:00 slurm/run.sh python scripts/validate_selection.py stage
sbatch --account=<account> --cpus-per-task=8 --mem=16G --time=01:30:00 slurm/run.sh python scripts/validate_selection.py closed-form
sbatch --account=<account> --cpus-per-task=16 --mem=48G --time=01:30:00 slurm/run.sh python scripts/validate_selection.py trend
sbatch --account=<account> --cpus-per-task=16 --mem=32G --time=01:00:00 slurm/run.sh python scripts/validate_selection.py sources-nz
sbatch --account=<account> --cpus-per-task=16 --mem=48G --time=02:00:00 slurm/run.sh python scripts/validate_selection.py variable-depth
sbatch --account=<account> --cpus-per-task=16 --mem=24G --time=02:00:00 slurm/run.sh python scripts/validate_selection.py randoms
sbatch --account=<account> --cpus-per-task=8 --mem=24G --time=05:00:00 slurm/run.sh python scripts/validate_selection.py cardiac
```

Inputs, downloaded into `$SELECTION_SCRATCH/data`: the DR9 `pixweight-1-dark.fits` map (`data.desi.lbl.gov/public/ets/target/catalogs/dr9/1.1.1/pixweight/main/resolve/dark/`), the SFD and CSFD HEALPix maps (Zenodo record 8207175) and the COSMOS2020 CLASSIC catalogue; the DES/DECaLS split uses the DR9 footprint file shipped with `regressis`. Run with `PYTHONPATH` pointing at the external codes (`pymaster`, `sys_mapping`, `regressis`, `sysnet`, `cardiac`, `photerr`) and `MODULES="python/3.12.4 arrow gsl/2.7 fftw/3.3.10 cfitsio/4.5.0 mpi4py/4.0.3"`; the comparison with the field's codes is in the [landscape page](../validation/landscape/selection.md).

## Limits

- **Gaussian photometry.** Noise is sky-limited and Gaussian in flux; source Poisson noise, blending, sky-subtraction errors and the non-Gaussian tails measured by Balrog and Obiwan are absent. The noise-equivalent area assumes Gaussian profiles: for DR9's exponential galaxies the half-light radius under-predicts the noise by 8%, which a size factor fitted on `GALDEPTH` (1.26) removes.
- **Not every survey property is physics yet.** The DESI ELG test reproduces the depth trend but not the extinction, seeing and stellar-density trends. Swapping SFD for CSFD in the sky (a dust-map error) changes the predicted extinction trend by at most 0.1%; COSMOS stars passing the cuts predict density rising with stellar density where DESI's falls, so the dominant star effect in DR9 is a loss (blending or unmasked halos), not contamination. Seeing enters only through noise here, while DESI's density falls by 7% with worse seeing: Tractor's choice between point-source and galaxy models, which depends on seeing, is not modelled. Template contamination (`template_selection`) is how to add such effects until they are understood.
- **Population and photometric system.** The validation uses COSMOS2020's HSC photometry as DECam $g, r, z$ without colour terms, from one 1.6 deg² field (its sample variance and the colour terms are the likely reasons the predicted ELG density is 27% above DESI's).
- **Monte Carlo over noise.** `selection_function` averages `n_draws` common noise draws; with a hard cut its output is piecewise constant in the parameters, so gradients need smooth cuts (sigmoids), which bias the selection by the cut width squared.
- **Spin-0 fields.** `expected_cls` treats densities and convergence; shear (spin-2) mode coupling and the E/B mixing of a variable-depth source sample are not included. Fields are assumed statistically isotropic and independent of the selection, so a selection that correlates with the density (magnification, or obscuration by the galaxies themselves) is outside it.
- **Shell resolution.** Within a shell, galaxies keep the parent $n(z)$; the per-pixel $n(z)$ enters through shell weights, so shells must be narrower than the $n(z)$ features that vary.
- **Sampling is not differentiable.** `apply_selection`, `sample_randoms` and `organised_visibility` are discrete.
