# `blending`: joint shear-bias and effective redshift calibration

When galaxies at different redshifts overlap on the sky, the measured shear of a tomographic bin responds to shear applied at other redshifts.
You then have to calibrate the multiplicative shear bias $m$ and the effective lensing redshift distribution $n_{\rm eff}(z)$ together (MacCrann et al. 2022, arXiv:2012.08567; Li et al. 2023, arXiv:2210.07163).
`blending` measures this joint response from image simulations with shear applied to one true-redshift slice at a time; you build them with [`sampling`](sampling.md) and match them with [`measure`](measure.md).
`calibrate_blending` computes the per-slice response $N_{\gamma,i}^\alpha$ of each bin $i$ to shear in slice $\alpha$, with a delete-one-tile jackknife covariance.
It then fits the MacCrann et al. smooth perturbation model analytically by generalized least squares and returns $m_i$, the mean-redshift shift $\Delta\bar{z}_i$, and $n_{{\rm eff},i}(z)$.
`apply_blending_kernel` transfers the fitted kernel onto an external photometric $n(z)$ ensemble, and `tiles_required` scales a measured uncertainty to a target precision.

## Usage

```python
import numpy as np
from narcissus.images import sampling
from narcissus.measure import blending

z_slices = blending.UNIONS_Z_SLICES                              # (0, 0.38, 0.55, 0.75, 1.05, 3.0)
truth_arms = sampling.make_zslice_arms(truth_base, z_slices, tangent_center=tile.tangent_center,
                                       g_in=0.025, components=(1, 2), background="minus")
# inject, measure and match each arm on each tile -> matched_arms[arm_name][tile_id]

cal = blending.calibrate_blending(matched_arms, z_slices, np.linspace(0.0, 3.0, 301),
                                  g_in=0.025, background="minus", n_samples=4000, seed=42)
cal.m, cal.m_err, cal.dz, cal.dz_err, cal.nz_eff                 # per tomographic bin
n_tiles = blending.tiles_required(sigma_ref=0.0075, n_tiles_ref=25, target_sigma=0.002)
```

`background` selects the pairing scheme: `"minus"` (DES Y3: $+g$ inside the slice, $-g$ outside), `"zero"`, or `"noshear"`.
For bins with an outlier bump, pass `g_template` to add a high-redshift template to the fit.

## Validation

- **Against `sp_validation`** (the UNIONS calibration code), 4 bins × 5 slices on 12 tiles: responses, closure, and jackknife covariance agree to $3.3\times10^{-16}$; the smooth-model fit matches the `emcee` posterior means of `sp_validation` within $6.0\times10^{-5}$ and runs 31× faster (0.39 s against 11.8 s).
- **Synthetic recovery** on 25 tiles with injected $m$ and $\Delta\bar{z}$: largest $m$ pull 1.64, linearity closure within $1.71\sigma$.
- **Jackknife errors** over 20 realizations of 16 tiles: response pulls have mean $-0.066$ and standard deviation $1.033$.
- **Noiseless recovery** in all three pairing schemes: within $10^{-12}$.

Scaling from the 25-tile UNIONS pilot ($\sigma_m = 2.8\times10^{-3}$ non-tomographic), you need 49 tiles to reach $\sigma_m = 2\times10^{-3}$ without tomography, and 352 for the worst of four bins.
We computed the numbers with `validation/validate_blending.py`.

![Synthetic 25-tile recovery of slice response excess, effective n(z), joint (m, Delta z) parameters, and tile-count precision scaling](../figures/blending_validation.png)

*Recovered slice responses, $n_{\rm eff}(z)$ and $(m, \Delta\bar{z})$ track the injected truth on 25 synthetic tiles, and the uncertainty falls as $N_{\rm tiles}^{-1/2}$ (bottom right).*

## Euclid DR1 unrecognized-blend & co-sheared morphology forensics (`euclid_blends`, `euclid_dr1_morphology`)

Two companion modules provide strictly blind (single-object, star-galaxy, and mock image-simulation only) space-truth blending and morphology diagnostics using **Euclid DR1 MER/VIS** exclusively:

- `narcissus.euclid_blends`: exact spherical cross-matching (`find_unrecognized_blends`), Poisson sky baseline (`poisson_blend_expectation`), single-object PSF leakage regression (`estimate_single_object_psf_leakage`, `paired_psf_leakage_difference`), and 90°-cancelled CRN GalSim blend shear-bias simulations (`simulate_blend_shear_bias`).
- `narcissus.euclid_dr1_morphology`: Euclid DR1 Wide North (`184 deg²` `north_h225` + `45 deg²` depth-complete `VIS < 25.0`) space-resolved morphology & bulge/disk census (`summarize_dr1_morphology_vs_prior`), same-$z$ physical pair vs chance-projection decomposition (`classify_blend_pairs_by_photoz`), and co-sheared physical-pair vs differentially-sheared chance-projection CRN shear-response calibration (`simulate_coshear_vs_projection_dm`, `simulate_dr1_morphology_dm`). Checked in `tests/test_euclid_blends.py` and `tests/test_euclid_dr1_morphology.py`: co-sheared physical pairs cancel naive chance-projection bias by `36–59%` through separation-vector shear (tightening DR1-weighted UNIONS `Δm_blend` to `-1.1%` to `-2.8%` across `S1–S4`), while recalibrating the galaxy prior to Euclid DR1's disky, rounder population shifts shear response by `-2.2%` to `-4.4%`.

## Limitations

- With few tiles, the fitted errors are biased low: at 16 tiles, the $(m, \Delta\bar{z})$ pulls broaden to a standard deviation of 1.62 to 2.01. Use 50 to 100 tiles before you trust the fit's errors.
- On a bin with a high-redshift outlier bump, a two-parameter kernel fit biases $\Delta\bar{z}$ (+0.0088 on an injected +0.0194); with `g_template`, the bias drops to +0.0010.
- `calibrate_blending` assumes the response is linear in the shear step. If you need a metacalibration selection response, pass it as `r_sel`.
- `blending` needs synthetic skies with known true redshifts: with injections into real images, you can't isolate cross-redshift leakage from real background galaxies.
- Not differentiable.
