# `blending`: joint shear-bias and effective redshift calibration

## What it does

When galaxies at different redshifts overlap on the sky, the measured shear of a tomographic bin responds to shear applied at redshifts outside the bin, so the multiplicative shear bias $m$ and the effective lensing redshift distribution $n_{\rm eff}(z)$ cannot be calibrated separately (MacCrann et al. 2022, arXiv:2012.08567; Li et al. 2023, arXiv:2210.07163).

`narcissus.blending` measures this joint response as plain functions on [`MatchedTable`](contracts.md)s from paired image-simulation arms produced with [`sampling`](sampling.md) (`make_zslice_arms` or `make_paired_arms(..., z_slice=...)`):

- **`accumulate_arm`** sums per-(bin, tile) weights, ellipticities and shear responses (`r11`, `r22`, optional `r12`, `r21` and `r_sel`) for one simulation arm.
- **`estimate_response`** computes the slice shear response $N_{\gamma,i}^\alpha = \Delta\bar{g}_i / \Delta g_\alpha$ per tomographic bin $i$ and true-redshift slice $\alpha$, its sum $\sum_\alpha N_{\gamma,i}^\alpha$, the constant-shear response $\bar{R}_i = 1 + m_i$, the linearity closure residual $\sum_\alpha N_{\gamma,i}^\alpha - \bar{R}_i$, and the joint delete-one-tile jackknife covariance across all bins and slices.
- **`photometric_nz`** computes the response-weighted baseline $N_{\gamma,i}^{\alpha,\mathrm{mcal}}$ and normalized $n_{\gamma,i}^{\mathrm{mcal}}(z)$ from the unsheared arm (MacCrann et al. 2022, Eq. 17).
- **`fit_blending_kernel`** fits the smooth perturbation model $n_{\gamma,i}(z) = (1 + F_i(z))\,n_{\gamma,i}^{\mathrm{mcal}}(z) + g_{0,i} G_i(z)$ with $F_i(z) = a_0 + a_1\,\phi'(z)/\phi(z)$ (Eqs. 19–25). Because the model is linear in $(a_0, a_1[, g_0])$, the Gaussian posterior is solved analytically by generalized least squares and sampled directly with no MCMC burn-in, returning $m_i$, $\Delta\bar{z}_i$, $n_{{\rm eff},i}(z) = n_{\gamma,i}(z)/(1 + m_i)$, and the blending kernel $F_i(z)$.
- **`apply_blending_kernel`** applies a fitted kernel $(F_i(z), g_{0,i} G_i(z))$ to any external photometric $n(z)$ curve or realization ensemble.
- **`calibrate_blending`** runs the full sequence from a mapping of paired `MatchedTable` arms.
- **`slice_mean_redshift_shift`** computes the non-parametric slice-level shift $\Delta\bar{z}_i$, and **`tiles_required`** scales a measured uncertainty at $N_{\rm ref}$ tiles to the tile count required for a target precision.

This module is built as a forward-modelling playground for UNIONS 3×2pt and blending physics; it is not a replacement for official production cosmic-shear $n(z)$ calibrations.

## Use it

```python
import numpy as np
from narcissus import blending, sampling

z_slices = blending.UNIONS_Z_SLICES                              # (0, 0.38, 0.55, 0.75, 1.05, 3.0)
truth_arms = sampling.make_zslice_arms(
    truth_base, z_slices, tangent_center=tile.tangent_center,
    g_in=0.025, components=(1, 2), background="minus",           # DES Y3 minus-background (15 arms)
)
# After pixel injection + measure.match per tile and arm -> matched_arms[arm_name][tile_id]

z_grid = np.linspace(0.0, 3.0, 301)
cal = blending.calibrate_blending(
    matched_arms, z_slices, z_grid,
    g_in=0.025, background="minus",                              # or "zero" or "noshear"
    g_template=[g_highz, None, None, None],                      # optional additive G(z) per bin
    use_inj_weight=False,                                        # True for importance-sampled Balrog
    n_samples=4000, seed=42,
)
# cal.response.N_gamma      : (B, K) slice response; cal.response.cov : (B, K+1, K+1) jackknife cov
# cal.response.R_bar, m     : constant-shear 1 + m and m per bin; cal.response.closure : linearity check
# cal.m, cal.m_err          : fitted m per bin; cal.dz, cal.dz_err : shift in mean redshift
# cal.nz_eff, cal.kernel    : (B, M) effective n_eff(z) and blending kernel F(z)

nz_eff_ens, m_ens, dz_ens = blending.apply_blending_kernel(
    z_grid, external_nz_ensemble, cal.kernel[0], additive=cal.fits[0].additive
)
n_tiles = blending.tiles_required(sigma_ref=0.0075, n_tiles_ref=25, target_sigma=0.002)
```

Three pairing modes are supported identically by `sampling.make_zslice_arms` and `blending.calibrate_blending`: `"minus"` (DES Y3 / UNIONS pilot: $+g_{\rm in}$ in slice $\alpha$, $-g_{\rm in}$ outside, differenced against constant $-g_{\rm in}$ for $\Delta g = 2g_{\rm in}$), `"zero"` (paired $\pm g_{\rm in}$ in slice $\alpha$, $0$ outside, $\Delta g = 2g_{\rm in}$), and `"noshear"` (one-sided $+g_{\rm in}$ in slice $\alpha$ against `"noshear"`, $\Delta g = g_{\rm in}$).
Each arm in `matched_arms` may be either a single `MatchedTable` carrying a `tile_id` column or a `{tile_id: MatchedTable}` dict.

## Checked against

All numbers below are from `results/blending_validation.json` (Slurm job `12202696`, 2 CPUs, 8 GB, 28.4 s wall time) and `tests/test_blending.py` (11 unit tests, full suite job `12202697`).

| What | Reference | Agreement | Source |
|---|---|---|---|
| $\bar{R}$, $N_\gamma^\alpha$, closure, jackknife `cov` (4 bins × 5 slices, 12 tiles) | `CosmoStat/sp_validation` `feat/blending-joint-m-nz` (`zslice_blending.py`) | max abs diff $2.2\times 10^{-16}$, $2.2\times 10^{-16}$, $3.3\times 10^{-16}$, $1.9\times 10^{-18}$ | `results/blending_validation.json` |
| Baseline $N_\gamma^{\alpha,\mathrm{mcal}}$ and $n_{\rm mcal}(z)$ | `sp_validation.zslice_blending.ngamma_mcal_prediction` | exact ($0.0$) | same |
| Smooth kernel fit: MAP $\theta$; posterior $(m, \Delta\bar{z})$ and errors | `sp_validation` `fit_ngamma_model` (`emcee`, 4,000 steps) | MAP $2.2\times 10^{-16}$; means within $6.0\times 10^{-5}$, stds within $1.0\times 10^{-4}$; 31× faster (0.39 s vs 11.8 s) | same |
| 25-tile synthetic recovery, 4 bins × 5 slices, UNIONS-like counts ($25\text{k}\text{–}78\text{k}$/bin) | injected $m = (+2.1, -11.0, -21.5, -12.3)\times 10^{-3}$, $\Delta\bar{z} = (+19.4, +3.0, -0.9, -2.9)\times 10^{-3}$ | closure $\le 1.71\sigma$; max $|N_\gamma\text{ pull}| = 2.07$; max $|m_{\rm fit}\text{ pull}| = 1.64$; Bin 1 $\Delta\bar{z} = (+21.5 \pm 3.8)\times 10^{-3}$ | same |
| 20-realisation jackknife pull check (16 tiles) | $\mathcal{N}(0, 1)$ | $N_\gamma$: mean $-0.066$, std $1.033$; $m_{\rm const}$: $+0.108$, $1.033$; closure: $-0.126$, $0.981$ | same |
| Z-slice position shearing (`sampling.make_zslice_arms`, `1p_z2`) | GalSim `CelestialCoord` gnomonic projection | $2.8\times 10^{-14}$ deg max error; $0.0$ deg star shift | same |
| Exact noiseless recovery in `minus`, `zero` and `noshear` modes | injected 4×5 response matrix | $< 10^{-12}$ on $N_\gamma$, $\bar{R}$, $m$, closure | `tests/test_blending.py` |
| End-to-end contract chain (`sampling` $\to$ `measure.match` $\to$ `blending`) | injected response on 16 synthetic tiles | recovered within $3\sigma$; `apply_blending_kernel` round-trips MAP to $10^{-12}$ | `tests/test_blending.py` |

**UNIONS 25-tile pilot catalogues.** The saved catalogues from the owner's 25-tile UNIONS pilot (`skills_2-zslice25`, Route 2a SOM blended: $m_{\rm const} = (+2.1, -11.0, -21.5, -12.3)\times 10^{-3}$, Bin 1 $\Delta\bar{z}_1 = +0.0194 \pm 0.0047$, non-tomographic $m = -11.0 \pm 2.8\times 10^{-3}$) reside on the Alliance **Nibi** cluster at `/project/6001537/cdaley/blending-joint-m-nz/products/*/final_cat_*_skills_2-zslice25.hdf5` (14 branches, ~4.3 GB total; fit outputs in `results/pilot25/results_skills_2-zslice25.yaml`), which is not mounted on Narval.
To reproduce them directly on Narval, stage that directory from Nibi (via `rsync -avP` or Globus from `nibi.alliancecan.ca:/project/6001537/cdaley/blending-joint-m-nz/`).
The estimator itself is verified to machine precision ($2\times 10^{-16}$) against the exact `sp_validation.zslice_blending` code that produced those numbers.

**Tiles needed for a given precision.** Anchoring `tiles_required` to the 25-tile UNIONS pilot's jackknife uncertainties (fit $\sigma_m = (7.5, 5.0, 4.5, 4.5)\times 10^{-3}$, non-tomographic $\sigma_m = 2.8\times 10^{-3}$; $\sigma_{\Delta\bar{z}} = (4.7, 2.4, 3.2, 3.6)\times 10^{-3}$; scaling confirmed empirically across 10–100 synthetic tiles as $N_{\rm tiles}^{-1/2}$):

| Target precision ($\times 10^{-3}$) | Non-tomo $\sigma_m$ (tiles) | Per-bin $\sigma_m$: Bins 1–4 (tiles) | Worst bin for $\sigma_m$ | Per-bin $\sigma_{\Delta\bar{z}}$: Bins 1–4 (tiles) | Worst bin for $\sigma_{\Delta\bar{z}}$ |
|---:|---:|---|---:|---|---:|
| $5.0$ | 8 | 56, 25, 20, 20 | 56 | 22, 6, 10, 13 | 22 |
| $3.0$ | 22 | 156, 69, 56, 56 | 156 | 61, 16, 28, 36 | 61 |
| $2.0$ | 49 | 352, 156, 127, 127 | 352 | 138, 36, 64, 81 | 138 |
| $1.0$ | 196 | 1,406, 625, 506, 506 | 1,406 | 552, 144, 256, 324 | 552 |

![Synthetic 25-tile recovery of slice response excess, effective n(z), joint (m, Delta z) parameters, and tile-count precision scaling](../figures/blending_validation.png)

*Top left: recovered $\Delta N_\gamma^\alpha$ (points) against injected truth (dotted) and MacCrann+22 fit (solid) for Bins 1 and 3 on 25 synthetic tiles. Top right: photometric (dashed) against effective $n_{\rm eff}(z)$ (solid) across all four bins. Bottom left: recovered vs injected $(m_i, \Delta\bar{z}_i)$. Bottom right: empirical synthetic uncertainty scaling alongside the $N_{\rm tiles}^{-1/2}$ curves anchored to the 25-tile UNIONS pilot (dash-dotted line at $2\times 10^{-3}$).*

```bash
sbatch --account=def-waerbeke_cpu --cpus-per-task=2 --mem=8G --time=00:15:00 \
       --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \
       slurm/run.sh python scripts/validate_blending.py
```

## Limits

- **Finite-tile covariance inversion.** Inverting a $p\times p$ jackknife covariance estimated from $N_{\rm tiles}$ tiles underestimates fitted parameter errors when $N_{\rm tiles}$ is not much larger than $p$ (Hartlap 2007; Dodelson & Schneider 2013). With $p = 6$ observables ($\bar{R}$ plus 5 slices) and $N_{\rm tiles} = 16$, individual $N_\gamma^\alpha$ pulls have std $1.03$, whereas GLS-fitted $(m, \Delta\bar{z})$ pulls broaden to std $1.62\text{–}2.01$; even at $N_{\rm tiles} = 25$ the Hartlap factor alone is $1/\sqrt{17/24} = 1.19$. Aim for $N_{\rm tiles} \gtrsim 50\text{--}100$ before trusting inverse-covariance-weighted fits.
- **Unimodal $\phi(z)$ basis on bimodal $n_{\rm phot}(z)$ tails.** When $n_{\rm phot}(z)$ carries a secondary high-$z$ outlier bump far above the main peak, the unimodal derivative $\phi'(z)/\phi(z)$ becomes strongly negative there and amplifies the bump under a positive shift: in the bimodal diagnostic (`results/blending_validation.json`), a 2-parameter $(a_0, a_1)$ fit biases $\Delta\bar{z}_1$ by $+0.0088$ on an injected $+0.0194$ shift. Supplying an additive high-$z$ template `g_template` ($g_0 G(z)$) reduces that bias to $+0.0010$.
- **Selection response and linearity.** `accumulate_arm` uses per-object shear responses (`r11`, `r22`, optional `r12`, `r21`) from `MatchedTable`; if an external metacalibration selection response $R_S$ is required, pass it via `r_sel`. Non-linear shear response at large $\Delta g$ breaks the closure identity $\sum_\alpha N_\gamma^\alpha = \bar{R}$.
- **Requires synthetic skies with known true redshifts.** Real-image Balrog injections cannot isolate cross-redshift shear leakage from real background galaxies whose true redshifts and shears are unknown.
- **Not differentiable.** Table accumulation and jackknife resampling run on Arrow/NumPy arrays.
