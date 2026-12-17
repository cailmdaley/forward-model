# `redshift_clustering`: clustering redshifts and marginalised n(z) likelihood

Clustering redshifts infer the redshift distribution of a photometric sample from its angular cross-correlation with a spectroscopic reference sample in narrow redshift slices.
`measure_clustering_redshifts` measures these correlations with TreeCorr at fixed physical or comoving scales, with delete-one-patch jackknife errors.
`build_wz_operators` and `wz_log_likelihood_nz` give a differentiable JAX likelihood for a parametrised $n(z)$ following DES Y6 (d'Assignies et al. 2025, arXiv:2510.23565), marginalising over the evolution of the photometric sample's bias and over lensing magnification; `fit_nz_shift_stretch` and `fit_nz_modes` fit a shift-and-stretch or basis-mode $n(z)$.

## Usage

```python
from narcissus.redshift import redshift_clustering as wz

meas = wz.measure_clustering_redshifts(
    ra_u, dec_u, ra_r, dec_r, z_r, ra_rand, dec_rand, z_edges,
    cosmo=cosmo, scale_range=(1.5, 5.0), scale_unit="cMpc", n_patch=64,
)
ops = wz.build_wz_operators(cosmo, z_edges, z_grid, scale_range=(1.5, 5.0), scale_unit="cMpc")
fit = wz.fit_nz_shift_stretch(
    meas, ops, nz_fid, bias_model="powerlaw", alpha_prior=(1.0, 1.0),
    include_magnification=True, diagonal_cov=True,
)
fit.z_mean_post, fit.z_mean_std
```

Use `diagonal_cov=True` when the number of redshift slices is not much smaller than the number of jackknife patches; with the full covariance, a Hartlap correction is applied.

## Validation

- **Against `yet_another_wizz`** (v3.1.2) on identical catalogues and 24 shared patches, 10 slices: cross-correlations agree to at most 0.0156σ, and jackknife errors to 0.25% relative RMS.
- **Likelihood** against a closed-form multivariate normal: within $10^{-11}$; JAX gradients match finite differences to $10^{-4}$ relative.
- **Closure on twelve 4800 deg² lognormal mock skies** with four DES/UNIONS-like source bins, evolving source bias and source magnification: the shift-and-stretch fit on 1.5–5 cMpc recovers $\langle z\rangle$ with a largest offset of $+0.0062 \pm 0.0033$ (Bin 1), and the mock-to-mock scatter is 0.59 to 1.29 times the mean posterior error.
- **A mismatched bias-evolution prior** biases the mean redshift low: on the same mocks, imposing $b_u \propto (1+z)^{\alpha}$ with $\alpha = 1 \pm 1$ on flat source bias pulls Bin 3 down by $-0.0156 \pm 0.0017$, and together with unmodelled magnification and an omitted matter correlation term the shift reaches $-0.0203 \pm 0.0045$, well short of the $-0.075$ to $-0.082$ low reading of the DES Y6 clustering-alone recipe.

Numbers from `scripts/validate_redshift_clustering.py`.

![12-sky WZ closure and error-bar calibration across four tomographic bins](../figures/wz_closure_bins.png)

*Recovered minus true $\langle z\rangle$ over 12 mock skies for each fit and scale cut (left), and the mock-to-mock scatter against the mean jackknife posterior error (right).*

## Limits

- Pair counting runs in TreeCorr and is not differentiable; only the operators and likelihood are.
- Limber projection and scale-independent linear bias on Halofit $P(k)$: one-halo bias, redshift-space distortions and slice-boundary correlations are not modelled.
- For a unimodal $n(z)$ a power-law bias tilt is nearly degenerate with a mean shift, so clustering alone constrains $\langle z\rangle$ no better than the prior on bias evolution.
- Inverting a full jackknife covariance needs many more patches than slices; otherwise use `diagonal_cov=True`.
