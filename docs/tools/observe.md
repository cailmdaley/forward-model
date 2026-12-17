# `observe`: pixel oracle, learned emulator, and closure checks

`narcissus.observe` maps a truth catalog to a measured catalog through pixels or a learned emulator under one signature: `observe(c, cond, latents) -> c_hat`.
Each output dict keeps rows aligned with `c` and carries a `weight` column, so shapes stay fixed inside JAX.

- `pixels.observe(c, cond, seed)` runs the pixel oracle: single-exposure C++ GalSim injection (`images.injection.inject`), coaddition (`images.coaddition.coadd` when SWarp is available, or an inverse-variance Python stack otherwise), measurement (`measure.sextractor`, `sep` with GalSim HSM shapes, `measure.metadetect`, or `measure.genshear`), and matching (`measure.match.match`). Undetected or cut-rejected rows carry `weight = 0`.
- `emulated.observe(c, cond, latents)` evaluates a fitted [`transfer.TransferModel`](transfer.md) held in `cond["transfer"]`. It magnifies `c` by `c["kappa"]` and sets `weight` to detection probability times selection probability, using `transfer.measurement_marginal_cdf` for a single-column cut on a measured output and soft sigmoid edges otherwise. `emulated.observe_sampled` draws hard Bernoulli detections and hard cuts from the same latents.
- `closure.closure(oracle_table, emulated_table, *, bins)` checks completeness against true magnitude, calibration of detection probability, medians and 16–84% half-widths of measured-minus-true residuals, mean shear response, selected density against survey conditions, and the angular power spectrum ratio of clustered selected samples.

## Usage

```python
import jax
from narcissus.observe import closure, emulated, pixels

c_hat_oracle = pixels.observe(c_truth, {"survey": survey_cond, "band": "cfis_megacam_r"}, seed=42)

cond = {"transfer": model, "depth": 24.5, "psf_fwhm": 0.70, "selection": {"mag": (None, 23.5)}}
latents = emulated.draw_latents(jax.random.key(0), cond, n=len(c_truth["mag"]))
c_hat_smooth = emulated.observe(c_truth, cond, latents)
c_hat_mock = emulated.observe_sampled(c_truth, cond, latents)

report = closure.closure(
    c_hat_oracle, c_hat_smooth, bins=10, truth=c_truth,
    conditions={"depth": depth_arr, "psf_fwhm": psf_arr},
)
```

Recipes call `cond["observe"](c, cond, latents["observe"])` to swap between the emulator and the pixel oracle.
Because `cond["selection"]` holds cut bounds as plain arrays, you can differentiate `emulated.observe` with respect to cut parameters, convergence `c["kappa"]`, and survey conditions in `cond`.

## Validation

Run the test suite (`OMP_NUM_THREADS=2 pytest --jaxtyping-packages=narcissus.observe,beartype.beartype tests/test_observe.py tests/test_transfer.py tests/test_selection.py`) and the synthetic closure (`OMP_NUM_THREADS=2 python scripts/validate_observe_closure.py`).

- **Fixture oracle:** On `tests/fixtures/one_tile` (500 objects, 3 MegaCam exposures, inverse-variance stack, `sep` + GalSim HSM), `pixels.observe` detects 106 objects in 18.6 s with median Kron magnitude residual $+0.067$ mag (MAD $0.037$ mag) and shape correlations $r(e_1) = 0.881$, $r(e_2) = 0.926$.
- **Shapes and gradients:** `jax.eval_shape` matches across `emulated.observe`, `emulated.observe_sampled`, and `pixels.observe`. `jax.test_util.check_grads` passes to `rtol = 1e-4` for summed `weight` with respect to 1D and 2D cuts, convergence, and depth. The analytic gradient $\mathrm{d}\mathbb{E}[N]/\mathrm{d}m_{\mathrm{cut}}$ matches 256-draw hard-cut finite-difference resampling within 5%.
- **Synthetic closure:** A `TransferModel` trained on 4,000 clustered GalSim/`sep` galaxies (plus 409 paired shear-arm galaxies) and tested on 1,500 held-out galaxies reaches AUC 0.980, ECE 0.025, completeness max $|\Delta|$ of 0.050, magnitude residual median diff $-0.033$ mag (width within 0.1%), half-light radius median diff $-0.002$ arcsec (width within 0.1%), shear response $0.883 \pm 0.125$ against $0.716 \pm 0.141$, and depth and PSF trends within 0.030. On a 1,200-galaxy clustered tile (`mag < 23.5`), selected fractions agree (0.4901 vs 0.4900) with angular power spectrum mean ratio 1.031 ($r_\ell = 0.954$–$0.996$).

## Limitations

- `pixels.observe` takes an integer `seed` and isn't differentiable.
- Without SWarp or SExtractor on `PATH`, `pixels.observe` falls back to a bilinear inverse-variance stack and `sep` with GalSim HSM `REGAUSS` shapes.
- Multi-column cuts use sigmoid edges of width `selection_width`, introducing an $O(\mathrm{width}^2)$ bias.
- `emulated.observe` passes `c["ra"]` and `c["dec"]` through unchanged and omits centroid noise and spurious detections.
