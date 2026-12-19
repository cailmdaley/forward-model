# `redshift_clustering`: clustering redshifts and marginalized n(z) likelihood

With clustering redshifts, you infer the redshift distribution of a photometric sample from its angular cross-correlation with a spectroscopic reference sample in narrow redshift slices.
`measure_clustering_redshifts` measures these correlations with TreeCorr at fixed physical or comoving scales, with delete-one-patch jackknife errors.
`build_wz_operators` and `wz_log_likelihood_nz` implement a differentiable JAX likelihood for a parametrized $n(z)$, following DES Y6 (d'Assignies et al. 2025, arXiv:2510.23565).
`wz_log_likelihood_nz` marginalizes over the evolution of the photometric sample's bias and over lensing magnification.
`fit_nz_shift_stretch` and `fit_nz_modes` fit a shift-and-stretch or basis-mode $n(z)$.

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

When the number of redshift slices isn't much smaller than the number of jackknife patches, use `diagonal_cov=True`.
With the full covariance, the fitting functions apply a Hartlap correction.

## Validation

- **Against `yet_another_wizz`** (v3.1.2) on identical catalogs and 24 shared patches, 10 slices: cross-correlations agree to at most 0.0156σ, and jackknife errors to 0.25% relative RMS.
- **Likelihood** against a closed-form multivariate normal: within $10^{-11}$; JAX gradients match finite differences to $10^{-4}$ relative.
- **Closure on twelve 4800 deg² lognormal mock skies** with four DES/UNIONS-like source bins, evolving source bias, and source magnification: on 1.5–5 cMpc, `fit_nz_shift_stretch` recovers $\langle z\rangle$ with a largest offset of $+0.0062 \pm 0.0033$ (Bin 1), and the mock-to-mock scatter is 0.59 to 1.29 times the mean posterior error.
- **A mismatched bias-evolution prior** biases the mean redshift low. On the same mocks, when we impose $b_u \propto (1+z)^{\alpha}$ with $\alpha = 1 \pm 1$ on flat source bias, Bin 3 shifts by $-0.0156 \pm 0.0017$. With unmodeled magnification and an omitted matter correlation term as well, the shift reaches $-0.0203 \pm 0.0045$, well short of the $-0.075$ to $-0.082$ low reading of the DES Y6 clustering-alone recipe.

We computed the numbers with `validation/validate_redshift_clustering.py`.

![12-sky WZ closure and error-bar calibration across four tomographic bins](../figures/wz_closure_bins.png)

*Recovered minus true $\langle z\rangle$ over 12 mock skies for each fit and scale cut (left), and the mock-to-mock scatter against the mean jackknife posterior error (right).*

## Limitations

- TreeCorr counts the pairs, so pair counting isn't differentiable; only the operators and likelihood are.
- `build_wz_operators` uses Limber projection and scale-independent linear bias on Halofit $P(k)$; it doesn't model one-halo bias, redshift-space distortions, or slice-boundary correlations.
- For a unimodal $n(z)$, a power-law bias tilt is nearly degenerate with a mean shift, so from clustering alone you can constrain $\langle z\rangle$ no better than the prior on bias evolution.
- To invert a full jackknife covariance, you need many more patches than slices; otherwise, use `diagonal_cov=True`.
