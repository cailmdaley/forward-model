# `selection`: how observing conditions imprint on a galaxy sample

A photometric galaxy sample is never selected uniformly across the sky: dust, stars, depth and seeing modulate the observed density by a selection function $S(\hat n)$, and change the sample's redshift distribution $n(z)$ from place to place.
`narcissus.survey.selection` forward-models both: as template contamination $S = 1 + \sum_k (a_k t_k + q_k t_k^2)$ from survey-property maps $t_k$ (the forms DES, BOSS and DESI weights assume), or as a physically derived selection that applies a survey's cut to a galaxy population observed under each pixel's conditions.
`expected_cls` then gives the exact expected pseudo-spectrum of the selected sample, for density, convergence and shear, including the multiplicative cross-terms and E-to-B leakage, differentiably.

## Usage

```python
import jax
from narcissus.survey import selection

t = selection.standardize_templates(templates, mask)                  # (K, npix)
S = selection.template_selection(t, a, quadratic=q, form="product")   # template contamination

frac, nz_pix = selection.selection_function(                          # physical selection
    cut, {"mag": mag, "size": hlr}, z_pop, jax.random.key(0), z_edges=z_edges,
    conditions={"depth": depth, "psf_fwhm": psf, "extinction": ebv[:, None] * R},
)

vis = selection.shell_visibility(nz_pix, nz_parent, z_edges, shells)  # per-shell visibility for clustering
w, c = selection.overdensity_weights(vis, mask, shell_fractions=f_s, bias=b_s)
cl_gg = selection.expected_cls(cls_dd, w, lmax=1000, offset_a=c)
```

`selection_function` observes the population with sky-limited Gaussian photometry by default; any other model with the signature `observe(key, truth, conditions)`, such as a [`transfer`](transfer.md) emulator, replaces it.
`magnification_response` differentiates the selected count with respect to convergence through magnified fluxes and sizes and any cut, giving the magnification-bias slope.
`sample_randoms` draws randoms that follow $S$ and the local $n(z)$.
Survey-property maps come from [`skymaps`](skymaps.md).

## Validation

Numbers from `scripts/validate_selection.py`; the full account is in the [DESI selection study](../studies/desi-selection.md).

- **Expected spectra:** on the DESI Legacy Imaging DR9 footprint with its real templates, `expected_cls` matches 100 contaminated mocks to $\chi^2/\ell = 1.02$ (linear) and 1.09 (nonlinear with stars), against 2.08 and 2.56 without the cross-terms.
- **Against NaMaster:** the mode coupling agrees with NaMaster 3.0.1 to $\le 1.6\times10^{-5}$ for density (`nside` 256–2048) and $3.6\times10^{-6}$ for shear EE. It is 1.0 to 5.6 times faster for one tracer and 19 to 110 times faster for a 20-shell variable-depth sample.
- **Variable depth:** lens, lens × convergence and convergence spectra match 40 shell mocks to $\chi^2/\ell$ = 1.14, 1.12, 1.15; the clustering bias from a varying $n(z)$ is 1.35–1.43% of $C_\ell$, against 1.37–1.48% from CARDiAC 1.1.6.
- **Physical selection:** from COSMOS2020 galaxies and DR9 conditions, without fitting, it predicts the DESI emission-line-galaxy (ELG) density's trend with galaxy depth (5.2% predicted, 2.9% observed swing in DECaLS), but not its trends with extinction, seeing or stellar density.
- **Mitigation closure:** on null mocks, linear cleaning methods remove ≤ 2% of large-scale power, a random forest 13 ± 1% and SYSNet 18 ± 1%; on nonlinear contamination, linear methods leave 2.4× the signal.
- **Gradients** from depth through `selection_function` to `expected_cls` match finite differences to $10^{-5}$.

![Expected pseudo-spectra against contaminated mocks](../figures/selection_closed_form.png)
*`expected_cls` follows 100 contaminated mocks within their errors for linear and nonlinear contamination; dropping the multiplicative cross-term leaves a residual of up to a per cent.*

## Limits

- Gaussian photometry misses blending, sky-subtraction errors and non-Gaussian tails, which is why the DESI test reproduces the depth trend but not the others; plug in a learned observation model through `observe`.
- The validation population is one 1.6 deg² field (COSMOS2020); its ELG density is 27% above DESI's.
- Gradients need smooth cuts, which bias the selection by the cut width squared; pass `dkappa > 0` to `magnification_response` for hard cuts.
- `expected_cls` assumes the selection is independent of the fields it modulates, and zero input shear B modes.
- On a HEALPix grid the expected spectrum departs from the mocks above $\ell \approx$ `nside`; use `nside` at least the largest multipole compared.
- Within a shell galaxies keep the parent $n(z)$, so shells must be narrower than the $n(z)$ features that vary.
- `apply_selection`, `sample_randoms` and `organised_visibility` are not differentiable.
