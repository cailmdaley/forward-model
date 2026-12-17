# `blending`: joint shear-bias and effective redshift calibration

When galaxies at different redshifts overlap on the sky, the measured shear of a tomographic bin responds to shear applied at other redshifts, so the multiplicative shear bias $m$ and the effective lensing redshift distribution $n_{\rm eff}(z)$ must be calibrated together (MacCrann et al. 2022, arXiv:2012.08567; Li et al. 2023, arXiv:2210.07163).
`blending` measures this joint response from image simulations in which shear is applied to one true-redshift slice at a time, built with [`sampling`](sampling.md) and matched with [`measure`](measure.md).
`calibrate_blending` forms the per-slice response $N_{\gamma,i}^\alpha$ of each bin $i$ to shear in slice $\alpha$, with a delete-one-tile jackknife covariance, and fits the MacCrann et al. smooth perturbation model analytically by generalised least squares, returning $m_i$, the mean-redshift shift $\Delta\bar{z}_i$ and $n_{{\rm eff},i}(z)$.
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

`background` selects the pairing scheme: `"minus"` (DES Y3: $+g$ inside the slice, $-g$ outside), `"zero"` or `"noshear"`.
`g_template` adds a high-redshift template to the fit for bins with an outlier bump.

## Validation

- **Against `sp_validation`** (the UNIONS calibration code), 4 bins × 5 slices on 12 tiles: responses, closure and jackknife covariance agree to $3.3\times10^{-16}$; the smooth-model fit matches its `emcee` posterior means within $6.0\times10^{-5}$, 31× faster (0.39 s vs 11.8 s).
- **Synthetic recovery** on 25 tiles with injected $m$ and $\Delta\bar{z}$: largest $m$ pull 1.64, linearity closure within $1.71\sigma$.
- **Jackknife errors** over 20 realisations of 16 tiles: response pulls have mean $-0.066$ and standard deviation $1.033$.
- **Noiseless recovery** in all three pairing schemes: within $10^{-12}$.

Anchored to the 25-tile UNIONS pilot ($\sigma_m = 2.8\times10^{-3}$ non-tomographic), reaching $\sigma_m = 2\times10^{-3}$ needs 49 tiles without tomography and 352 for the worst of four bins.
Numbers from `scripts/validate_blending.py`.

![Synthetic 25-tile recovery of slice response excess, effective n(z), joint (m, Delta z) parameters, and tile-count precision scaling](../figures/blending_validation.png)

*Recovered slice responses, $n_{\rm eff}(z)$ and $(m, \Delta\bar{z})$ track the injected truth on 25 synthetic tiles, and the uncertainty falls as $N_{\rm tiles}^{-1/2}$ (bottom right).*

## Limits

- Few tiles bias the fitted errors low: at 16 tiles the $(m, \Delta\bar{z})$ pulls broaden to a standard deviation of 1.62 to 2.01. Aim for 50 to 100 tiles before trusting the fit's errors.
- A two-parameter kernel fit on a bin with a high-redshift outlier bump biases $\Delta\bar{z}$ (+0.0088 on an injected +0.0194); adding `g_template` reduces this to +0.0010.
- The response is assumed linear in the shear step; pass a metacalibration selection response as `r_sel` when needed.
- It needs synthetic skies with known true redshifts: injections into real images cannot isolate cross-redshift leakage from real background galaxies.
- Not differentiable.
