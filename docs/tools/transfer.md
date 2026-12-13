# `transfer`

## What it does

`narcissus.transfer` implements the pure-JAX non-Gaussian joint transfer-function emulator (`JointTransferEmulator`, conforming to the `TransferFunction` protocol in `narcissus.contracts.transfer`) that maps a `TruthCatalog` and `SkyConditions` to measured fluxes, flux errors, sizes, detection probabilities, and spin-2 shears without running pixel-level rendering.

It has three auditable layers:

1. **Local crowding / blending features (`extract_local_blend_features`)**: 3D unit-sphere `cKDTree` within a configurable angular radius (default `5"`), returning per-object `neighbor_sb`, nearest- and second-nearest-neighbor distances (`d1_arcsec`, `d2_arcsec`), and flux ratios (`flux_ratio_1`, `flux_ratio_2`).
2. **Calibrated local-blending `P_det` (2-layer JAX MLP)**: differentiable w.r.t. truth fluxes, sizes, sky conditions, and local-blending features in `DetectionMode.EXPECTED_WEIGHT`, and Bernoulli-sampled in `DetectionMode.BERNOULLI`.
3. **Conditional affine-coupling normalizing flow + explicit `ShearResponseParams` spin-2 layer**: models non-Gaussian `(flux, flux_err, hlr_obs)` residuals (blending flux boosts, Eddington bias, skewed tails) conditioned on truth, sky conditions, and crowding, paired with an explicit auditable `(m, c1, c2, alpha_psf, beta_psf, eta_psf, sigma_e)` shear layer fitted from paired sheared injection arms (`fit_shear_response_paired`).

All weights and convention metadata serialize to a single pickle-free JSON file (`.save` / `.load`).

## Use it

```python
import jax
from narcissus.contracts.transfer import DetectionMode, LocalBlendMode
from narcissus.transfer import (
    extract_local_blend_features,
    fit_shear_response_paired,
    fit_transfer_emulator,
)

lb = extract_local_blend_features(ra, dec, flux_r, radius_arcsec=5.0)
sr = fit_shear_response_paired(e1_p, e1_m, dg1=0.02, e2_p=e2_p, e2_m=e2_m, dg2=0.02, psf_e1=psf_e1, psf_e2=psf_e2)
emu, history = fit_transfer_emulator(
    truth, sky_cond, detected, obs_flux, obs_flux_err, obs_hlr,
    bands=("cfis_megacam_r",), shear_response=sr, local_blend=lb,
    local_blend_mode=LocalBlendMode.KDTREE_5ARCSEC, key=jax.random.PRNGKey(0),
)
out = emu.apply(truth_val, sky_val, key=jax.random.PRNGKey(1), local_blend=lb_val, detection_mode=DetectionMode.EXPECTED_WEIGHT)
```

## Checked against

- Unit tests (`tests/test_transfer.py`): pair geometry, exact CRN paired-arm `m` recovery, `TransferFunction` protocol conformance, `jax.grad` differentiability in `EXPECTED_WEIGHT` mode, and JSON round-trip.
- Held-out **synthetic** clustered UNIONS-like tiles (`scripts/validate_transfer.py`, `results/transfer_validation.json`; 32k train / 16k val):
  - `P_det`: Brier `0.1654` vs oracle `0.1648` (no-blending `0.2331`), Pearson `r = 0.9973` vs `0.4585`.
  - Paired-arm shear response: `m = -0.02400` (truth `-0.024`), `alpha_psf = 0.0426` (truth `0.032`, within `~0.17σ` uncancelled shape-noise scatter in `0.5*(e_p + e_m)`).
  - Clustered `w(θ < 10")` mean relative error: `9.8%` vs `516.3%` without blending.
  - Held-out tile `C_ℓ` mean relative error: `6.61%` all-`ℓ` (`2.50%` for `ℓ ≥ 400`) vs `58.8%` (`68.6%`) without blending.

## Limits

- Wave 1 validation uses synthetic clustered UNIONS-like tiles, not real Balrog single-exposure pixel injections yet (connecting River 1's MegaCam pixel injections is Wave 2).
- `extract_local_blend_features` uses `scipy.spatial.cKDTree` on CPU and is not itself differentiated through positions; gradients flow through `LocalBlendFeatures` arrays and all neural/flow/shear parameters.
- Trained on matched Balrog/image-simulation injection tables; extrapolation outside the training flux/seeing/crowding support is not guaranteed.
