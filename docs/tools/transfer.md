# `transfer`: catalogue-level emulator of detection, photometry, shapes and shear response

A survey pipeline turns each true object into either nothing or a row of measured quantities, depending on the object, the observing conditions where it fell, and its neighbours.
Synthetic-source injection (DES Balrog, SKiLLS, [`images`](images.md)) samples that mapping at hundreds of CPU-hours per square degree; `narcissus.survey.transfer` learns it from such a matched truth-to-measurement table and applies it to any truth catalogue in pure JAX, with gradients.
It has three fitted layers: a calibrated neural-network detection probability, a mixture density network (a network that outputs a Gaussian mixture) for the joint measured photometry, signal-to-noise and size, and a rotation-equivariant shape model with shear response.
A model with only a detection layer, trained on "selected into a sample", is a selection-function emulator.

## Usage

```python
import jax
from narcissus.survey import transfer

det = transfer.fit_detection(inputs, detected, key=jax.random.key(0))
meas = transfer.fit_measurement({k: v[detected] for k, v in inputs.items()}, outputs, key=jax.random.key(1))
shapes = transfer.fit_shapes(inputs_det, e_int, e_psf, e_obs, key=jax.random.key(2))
resp = transfer.fit_shear_response(inputs_both, e_plus, e_minus, step=0.01, selection=r_sel,
                                   key=jax.random.key(3))
model = transfer.TransferModel(det, meas, shapes, resp)
transfer.save(model, "des_y6_metadetect.npz")

out = transfer.apply(model, truth_inputs, key=jax.random.key(4), selection="sample",
                     e_int=e_int, e_psf=e_psf, gamma=g_true)
```

Inputs are whatever named per-object columns the caller fits on: true properties, survey-property maps at each position, and three local-blending features from `neighbour_features`.
`apply(..., selection="expected")` weights every object by its detection probability instead of drawing, and is differentiable.
`transfer.observer(model, features)` plugs a fitted model into [`selection.selection_function`](selection.md).
Models are saved as plain `.npz` with JSON metadata.

## Validation

Trained on 20 million DES Y6 Balrog injections (Anbajagane et al. 2025) and checked on 5 million from sky regions never seen in training. Numbers from `scripts/validate_transfer.py`.

- **Detection:** AUC 0.970, expected calibration error 0.0010; completeness against true $i$ within 0.0065 in every bin.
- **Measured quantities:** in bins of true $i$ below 23.5, medians of measured-minus-true magnitude within 0.007 mag and 16–84% widths within 1.6%.
- **Shear response:** $\langle R \rangle$ = 0.8435 against metadetect's $0.8431 \pm 0.0008$.
- **Magnification response** $\mathrm{d}\ln N / \mathrm{d}\kappa$ of the metadetect sample: 0.830 by autodiff against Balrog's $0.821 \pm 0.009$.
- **Source density** in deciles of seven survey properties: within 0.0026 of Balrog's $n/\langle n \rangle$ in all 89 bins.
- **Against edelweiss** (the GalSBI emulator), on the same 4 million training and 1 million held-out injections: expected calibration error 0.0015 against 0.020, and 0.72 million objects per second on 16 CPU cores against 0.030 million (31 million per second on an A100 slice).

![Predicted lens-sample density against survey properties](../figures/transfer_sp_trends.png)
*Applied without fitting to the lens data, the emulator (dashed) predicts the DES Y6 MagLim++ density trends with depth, seeing, sky noise and extinction; it and Balrog over-predict the loss at high stellar density.*

## Limits

- A fitted model describes DES Y6 metadetect and MagLim++ on the Y6 deep-field population; another survey needs its own injection table, of a few million injections spanning its conditions.
- Stellar density is the one property it gets wrong, as Balrog does: 6.9% fewer lens galaxies in the densest tenth of the sky against 3.6% in the data, likely from stars entering the real sample (inferred, not tested).
- MagLim++ magnification response in bins 1 and 2 is low ($1.78$ vs $2.13 \pm 0.11$, $2.36$ vs $2.85 \pm 0.20$).
- The faint end ($i \gtrsim 23.5$) is least accurate: medians off by up to 0.03 mag (0.08 in $z$) and widths by up to 9%.
- Shapes are first order in shear, and $R$ is the metadetect response, not a blending-induced multiplicative bias.
- Blending features need a neighbour catalogue; features computed from truth rather than detections are untested.
- On 16 CPU cores, XGBoost fits the detection layer 5 times faster and `photerr` applies 1.9 times faster, though `photerr` cannot model this measurement.
