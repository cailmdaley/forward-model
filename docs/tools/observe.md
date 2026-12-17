# `observe`: pixel oracle, learned emulator, and closure checks

`narcissus.observe` maps a truth catalog to a measured catalog through pixels or a learned emulator under one signature: `observe(c, cond, latents) -> c_hat`.
Output dicts keep rows aligned with `c` and carry `weight`, so shapes stay fixed inside JAX.

- `pixels.observe(c, cond, seed)` runs `images.injection.inject`, `images.coaddition.coadd` (`backend=cond["coadd"]`: `"swarp"` or `"python"`), a measurement adapter (`cond["measure"]`: `"sextractor"`, `"sep"`, `"metadetect"`, or `"genshear"`), and `measure.match`. Undetected or cut-rejected rows carry `weight = 0`.
- `emulated.observe(c, cond, latents)` evaluates `cond["transfer"]`, magnifies `c` by `c["kappa"]`, and sets `weight` to detection probability times selection probability (`transfer.measurement_marginal_cdf` for a 1D cut on a measured output, soft sigmoid edges otherwise). `emulated.observe_sampled` draws hard Bernoulli detections and hard cuts from the same latents.
- `closure.closure(oracle_table, emulated_table, *, bins)` checks completeness, calibration, residual medians and 16–84% half-widths, mean shear response (paired arms or `gamma` regression), condition density trends, and curved-sky HEALPix $C_\ell$ ratios through `fields.sht`. We use HEALPix because survey-scale tests run on curved, masked footprints matching `fields.sht` and `observe.selection`.

## Schema and usage

Both observers use one schema:

- `c`: `mag`, `hlr` (arcsec), `e_int` `(n, 2)`, `gamma` `(n, 2)`, optional `kappa`, `ra`, `dec`, and extra model inputs.
- `cond` (emulated): `transfer`, `e_psf` `(2,)` or `(n, 2)`, optional `selection` mapping columns to `(lo, hi)` or `(lo, hi, width)`, optional `features(c_lensed, cond)`, and condition columns.
- `cond` (pixels): `survey`, `band`, `coadd`, `measure`, optional `bg`, and `selection`.
- `c_hat`: `ra`, `dec`, `p_det`, `weight`, measured columns (`mag`, `hlr`, `snr`), and `e` `(n, 2)`.

```python
import jax
from narcissus.observe import closure, emulated, pixels

c_hat_oracle = pixels.observe(
    c_truth, {"survey": survey_cond, "band": "cfis_megacam_r", "coadd": "python", "measure": "sep"}, seed=42,
)
cond = {"transfer": model, "depth": 24.5, "psf_fwhm": 0.70, "e_psf": [0.015, -0.010], "selection": {"mag": (None, 23.5)}}
latents = emulated.draw_latents(jax.random.key(0), cond, n=len(c_truth["mag"]))
c_hat_smooth = emulated.observe(c_truth, cond, latents)
report = closure.closure(c_hat_oracle, c_hat_smooth, bins=10, truth=c_truth)
```

Recipes call `cond["observe"](c, cond, latents["observe"])` to swap between the emulator and the pixel oracle.

## Validation

Run `OMP_NUM_THREADS=2 pytest --jaxtyping-packages=narcissus.observe,beartype.beartype tests/test_observe.py tests/test_transfer.py tests/test_selection.py` and `OMP_NUM_THREADS=2 python scripts/validate_observe_closure.py`.

- **Fixture oracle:** On `tests/fixtures/one_tile` (500 objects, 3 exposures, `coadd="python"`, `measure="sep"`), `pixels.observe` detects 105 objects in 21.3 s with median Kron magnitude residual $+0.069$ mag (MAD $0.058$ mag) and shape correlations $r(e_1) = 0.881$, $r(e_2) = 0.906$.
- **Shapes and gradients:** `jax.eval_shape` matches across `emulated.observe`, `emulated.observe_sampled`, and `pixels.observe`. `check_grads` passes (`rtol = 1e-4`) for summed `weight` against 1D/2D cuts, `kappa`, and `depth`, and $\mathrm{d}\mathbb{E}[N]/\mathrm{d}m_{\mathrm{cut}}$ matches 256-draw hard-cut finite differences within 5%.
- **Synthetic closure:** Trained on 4,000 clustered galaxies plus 2,580 paired shear-arm galaxies ($\Delta\gamma = 0.03$) and tested on 1,500 held-out galaxies, `emulated.observe` reaches AUC 0.977, ECE 0.033, completeness max $|\Delta|$ of 0.070, magnitude median diff $-0.025$ mag, `hlr` median diff $+0.010$ arcsec, and depth/PSF trends within 0.036. Across 100 HEALPix pixels (`nside = 32`, 3,969 galaxies, `mag < 23.5`), selected fractions match (0.538 vs 0.541) with $C_\ell$ mean ratio 0.973.
- **Shear response:** On 6,000 held-out galaxies in 90-degree-rotated pairs (2,606 matched), oracle $R_\gamma = 0.900 \pm 0.016$ disagrees with emulated $R_\gamma = 0.788 \pm 0.003$ ($0.829 \pm 0.003$ on oracle-matched rows), and oracle $R_{\mathrm{sel}} = -0.095 \pm 0.030$ against emulated $0.0$. Three effects cause the gap: 9.1% of `sep` detections fail HSM (`p_det` weights faint failures the oracle drops), `fit_shear_response` overfits tile noise across 12 discrete `(depth, psf_fwhm)` tiles, and `Detection` omits shear dependence.

## Limitations

- `pixels.observe` takes an integer `seed` and isn't differentiable.
- `emulated.observe` passes `ra` and `dec` through unchanged and omits centroid noise, spurious detections, HSM failure probability, and $R_{\mathrm{sel}}$.
- Multi-column cuts use sigmoid edges of width `spec[2]` (default 0.05), adding $O(\mathrm{width}^2)$ bias.
