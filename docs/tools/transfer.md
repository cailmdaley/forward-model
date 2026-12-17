# `transfer`: catalogue-level emulator of detection, photometry, shapes and shear response

## What it does

A survey pipeline turns every true object into either nothing or a row of measured quantities, and the mapping depends on the object (brightness, size, shape), on how the sky was observed where it fell (depth, seeing, sky noise, airmass, extinction, stellar density) and on what lies next to it.
Synthetic-source injection (DES Balrog, SKiLLS, [`images`](images.md)) samples that mapping object by object at a cost of hundreds of CPU-hours per square degree.
`transfer` learns it from such a matched truth-to-measurement table and then applies it to any truth catalogue in pure JAX, with gradients: 0.7 million objects per second on 16 CPU cores in under 0.6 GB, and 31 million per second on an A100 slice ([landscape comparison](../validation/landscape/transfer.md)).

The emulator is three fitted layers, each a function of a table of named per-object *inputs* (true properties, the survey conditions at the object's position, and local-blending features):

- **Detection.** `fit_detection` trains a multilayer perceptron by logistic regression on the label "this injection is in the measured catalogue" (detection plus whatever quality cuts the catalogue applies) and recalibrates its logit on held-out rows (Platt scaling), giving a calibrated probability $P_{\rm det}$. `apply` either draws a Bernoulli detection per object or, for differentiable statistics, keeps every object with weight $P_{\rm det}$.
- **Measured quantities.** `fit_measurement` trains a mixture density network: a network maps the inputs to the weights, means and full covariances of a mixture of Gaussians over the measured quantities of detected objects (here: the measured-minus-true asinh magnitude and flux error in $griz$, the signal-to-noise and the size ratio $T/T_{\rm PSF}$), so heavy tails, bimodality and correlations between bands are modelled jointly.
- **Shapes and shear response.** `fit_shapes` fits $e_{\rm obs} = A\,e_{\rm int} + \alpha\,e_{\rm PSF} + c + \sigma\,n$ with spin-0 coefficients $A$, $\alpha$, $\sigma$ that depend on the inputs, a constant additive $c$ and isotropic unit noise $n$, so the layer is rotation-equivariant by construction. `fit_shear_response` fits the shear response $R$ of the measured ellipticity from paired sheared measurements (metadetect's `1p/1m/2p/2m` arms); `sample_shapes` adds $R\,g$ for a true reduced shear $g$. $R$ includes a constant selection response $R_{\rm sel}$ from the arms' catalogue-level means.

`neighbour_features` turns a neighbour catalogue into three blending inputs per object (summed nearby flux relative to the object's own, the magnitude difference to and distance from the brightest neighbour within $5''$), the ingredient whose absence biased clustered mocks in earlier emulators (Fischbacher et al. 2026).
`save` and `load` write a fitted `TransferModel` as a plain `.npz` (arrays plus JSON metadata, no pickle).
A model with only a detection layer is a selection-function emulator: fitted with the label "selected into a sample", it predicts the selection probability of a lens sample directly.

## Use it

```python
import jax
from narcissus.survey import transfer

# Matched table: one row per injection, detected or not. `inputs` maps names to (N,) arrays.
det = transfer.fit_detection(inputs, detected, key=jax.random.key(0))
meas = transfer.fit_measurement({k: v[detected] for k, v in inputs.items()},
                                {"dmag_i": dmag_i, "log_s2n": log_s2n, ...}, key=jax.random.key(1))
shapes = transfer.fit_shapes(inputs_det, e_int, e_psf, e_obs, key=jax.random.key(2))
resp = transfer.fit_shear_response(inputs_both, e_plus, e_minus, step=0.01, selection=r_sel,
                                   key=jax.random.key(3))
model = transfer.TransferModel(det, meas, shapes, resp)
transfer.save(model, "des_y6_metadetect.npz")

# Apply to any truth catalogue with the same input columns.
out = transfer.apply(model, truth_inputs, key=jax.random.key(4), selection="sample",
                     e_int=e_int, e_psf=e_psf, gamma=g_true)
# out["weight"] is the Bernoulli detection, out["dmag_i"], out["log_s2n"], ... the measured
# quantities, out["e"] the measured ellipticity.

# Differentiable selection: gradients of expected counts with respect to anything upstream.
n_expected = lambda x: transfer.detection_probability(model.detection, x).sum()
grad = jax.grad(n_expected)(truth_inputs)
```

**Selection functions.** `transfer.observer(model, features)` wraps a fitted model as the observer of [`selection`](selection.md)'s `selection_function`: `features(truth, conditions)` builds the model's named `(N,)` input columns from a population's truth and one pixel's conditions (splitting per-band conditions into `depth_g`, ..., forming depth margins, rescaling per-pixel neighbour summaries to each object's magnitude), and the observer returns `p_det` and the measured outputs with `weight = p_det`. It is pure JAX and safe under `jit`, `vmap` and `lax.map`.

**Inputs are the caller's choice.** The layers take whatever columns they were fitted on and standardise them; they assume nothing about the survey. For DES the inputs are the true asinh magnitudes, size and shape of the deep-field object, the decasu 10σ depth, seeing, sky noise and airmass maps, Gaia stellar density, the per-band depth margin (depth minus the magnitude after Milky Way extinction at the object's position) and the three blending features from Y6 Gold neighbours (`scripts/validate_transfer.py` builds them).
**Outputs should be unbounded.** Transform measured quantities that are cut at a threshold (`log10(S/N - 10)`, `log10(T/T_PSF - 0.5)`) so the mixture never puts mass below the cut.

**Differentiability.** `detection_probability`, `measurement_log_prob`, `measurement_marginal_cdf` and `sample_shapes` are differentiable in every input; `sample_measurement` is differentiable through the chosen mixture component for a fixed key, not through the discrete choice of component; `apply` is differentiable with `selection="expected"`. The `fit_*` functions and `neighbour_features` are not (training and a neighbour search).

## Checked against

Trained and checked on the public DES Y6 Balrog catalogues (Anbajagane et al. 2025): 143.9 million synthetic galaxies and stars injected into real DES single-epoch images and re-measured by the Y6 pipelines, of which 105.1 million fall inside the joint LSS–shear mask with good zero-points.
The fitting sample is 20 million injections (9.85 million detected by metadetect after its catalogue cuts); every check below uses 5 million injections from sky regions never seen in training (a random 22% of `nside = 16` HEALPix pixels, about 13 deg² each).
The detection label is "in the metadetect `noshear` catalogue" (detected, $S/N > 10$, $T/T_{\rm PSF} > 0.5$, no flags, masked fraction below 0.1); the measured quantities are metadetect's `pgauss` fluxes and errors in $griz$, `gauss_s2n` and `gauss_T_ratio`; shapes are `gauss_g_1, gauss_g_2`.
Inputs are 28 columns: true $griz$ asinh magnitudes, size, bulge fraction and $|e|$ of the deep-field object; $griz$ 10σ depth, seeing and sky noise, $i$-band airmass and Gaia stellar density from the Y6 survey-property maps at `nside = 1024`; the four depth margins (depth minus extincted magnitude); and the three blending features from Y6 Gold neighbours within $5''$.
Fitting all layers plus six MagLim++ selection layers took 405 s on one A100: detection 20 s (40,000 Adam steps of 8,192 objects, three 128-wide layers), the measured-quantity mixture 290 s (16 components, three 256-wide layers, 160,000 steps), shapes 11 s, response 6 s and each selection layer 13 s. The default, smaller mixture (8 components, 128-wide, 80,000 steps; 72 s) gives the same bright-end agreement but faint-end medians up to 2.5 times further off (`results/transfer_mdn_capacity.json`).
Numbers are in `results/transfer_validation.json`, `results/transfer_magnification.json`, `results/transfer_sp_trends.json` and `results/transfer_selection.json`.

| What | Reference | Agreement |
|---|---|---|
| Detection probability, 5 M held-out injections | Balrog detected or not | AUC 0.970, Brier score 0.062; expected calibration error 0.0010, largest reliability-bin offset 0.007 |
| Completeness against true $i$ in thirds of $i$-band depth ($18 < i < 27$, 0.25 mag bins) | Balrog detected fraction | within 0.0065 in every bin |
| Ten measured quantities of 2.46 M held-out detections | Balrog (metadetect) | probability-integral-transform KS distance 0.004–0.011 per quantity; in 0.5 mag bins of true $i$ below 23.5, medians within 0.007 mag and 16–84% widths within 1.6%; for $23.5 < i < 25.5$, medians within 0.03 mag ($0.08$ in $z$) and widths within 9% |
| Joint distribution of the ten measured quantities | Balrog | rank correlations within 0.003; 0.01% and 0.1% tails of measured-minus-true magnitude reproduced (e.g. $i$: $-3.79$ vs $-3.78$ mag at 0.01%, $-1.65$ vs $-1.70$ at 0.1%) |
| Shapes: response to intrinsic ellipticity, scatter, PSF leakage | Balrog | slope 0.820 vs 0.819; $\sigma_e$ per component 0.2302 vs 0.2298; leakage $(0.005, 0.012)$ vs $(0.003, 0.009)$ |
| Shear response $\langle R \rangle$ of held-out detections | metadetect `1p/1m/2p/2m` finite differences | 0.8435 vs $0.8431 \pm 0.0008$; within 0.014 in each of seven $S/N$ bins from 10 to $10^5$; selection response $R_{\rm sel} = 0.031$ |
| Source density (detected and DES Y6 magnitude and colour cuts) in deciles of depth, seeing, sky, airmass, extinction, stellar density and blending | Balrog, same injections | within 0.0026 of $n/\langle n \rangle$ in all 89 bins, where Balrog itself varies from 0.22 to 1.50 |
| Magnification response $C = \mathrm{d}\ln N / \mathrm{d}\kappa$ of the metadetect sample, 4.9 M held-out injections | Balrog's paired run with flux and area $\times 1.02$ | autodiff 0.830, finite difference 0.819, Balrog $0.821 \pm 0.009$ |
| $C$ of the six MagLim++ lens bins | same | bins 3–6 within $1.3\sigma$ ($3.43$ vs $3.34 \pm 0.17$, $3.31$ vs $3.43 \pm 0.15$, $2.70$ vs $2.96 \pm 0.20$, $2.24$ vs $2.15 \pm 0.29$); bins 1 and 2 low: $1.78$ vs $2.13 \pm 0.11$ and $2.36$ vs $2.85 \pm 0.20$ |
| Density of the MagLim++ lens sample (all six bins) against eleven survey properties: the emulator applied to a uniform deep-field population over the 4,171 deg² Y6 footprint, positions from the joint mask, neighbours from Y6 Gold | Unweighted real MagLim++ catalogue, $n/\langle n\rangle$ in deciles of each property at `nside = 512`, delete-one-region jackknife errors over 95 `nside = 8` regions | ten properties without stellar density: $\chi^2 = 164$ for 100 bins (no trend: 253; Balrog's own unweighted-tier injections: 119). Stellar density alone: 128 for 10 bins (no trend: 119; Balrog: 73). All eleven: 292 for 110 (372; 192). The emulator and Balrog agree to $\chi^2 = 66$ for 110 bins |
| Joint [`selection`](selection.md) pipeline (`selection_function` with `transfer.observer`, `nside = 128`, 23,010 Y6 pixels, passed to `selection.expected_cls`) | DES Y6 MagLim++ systematics weight model ($1/w$), published lens $n(z)$, and unweighted minus weighted $C_\ell$ | pixel-level correlation with $1/w$: $0.34, 0.04, 0.61, 0.42, 0.65, 0.70$ across bins 1–6 (selected fraction RMS 2.6%–7.1%); mean $z$ within 0.003–0.035 of DES published $n(z)$; per-pixel $\bar z$ RMS 0.0019–0.0032 (correlation with $i$-band depth rising from 0.07 in bin 1 to 0.56 in bin 6) |

![Detection calibration and completeness](../figures/transfer_detection.png)

*Left: observed detected fraction against predicted $P_{\rm det}$ for 5 million held-out injections, on the diagonal everywhere. Right: completeness against true $i$ magnitude in thirds of the $i$-band depth (points: Balrog; lines: emulator).*

![Measured quantities given truth](../figures/transfer_measurement.png)

*Top: median and 16–84% range of measured-minus-true magnitude ($g$, $i$), $i$-band flux error, $S/N$ and $T/T_{\rm PSF}$ against true $i$ magnitude, Balrog (grey band, black) and emulator (teal). The measured `pgauss` flux is a Gaussian-weighted aperture flux, hence the offset from the total flux for bright, extended galaxies. Bottom: histograms of the probability integral transform; flat at 1 means calibrated.*

![Predicted lens-sample density against survey properties](../figures/transfer_sp_trends.png)

*Relative density $n/\langle n\rangle$ of the MagLim++ lens sample (all six tomographic bins) in deciles of $i$-band depth, seeing, sky noise and airmass, $E(B-V)$ and Gaia stellar density. Black: the real, unweighted catalogue with jackknife errors; orange: the trend DES's own systematics weights remove ($1/w$); squares: Balrog's unweighted injections; dashed: the emulator applied to a uniform population with no clustering. Without being fitted to the lens data, the emulator predicts the observed trends, including the 2% rise with sky noise and the 3% fall with extinction; it and Balrog over-predict the loss at high stellar density, which real data offset with stars entering the sample (Balrog injects a fixed star fraction; inferred, not tested).*

![Joint transfer-and-selection check on DES Y6 MagLim++](../figures/transfer_selection.png)

*Plugged into [`selection.selection_function`](selection.md) through `transfer.observer`, the emulator produces per-pixel selection maps (top left, bin 3) that track DES's $1/w$ contamination model across the footprint (top right, $r = 0.61$), recovers the six tomographic $n(z)$ distributions and their pixel-to-pixel mean-redshift shifts (bottom left), and feeds `selection.expected_cls` to predict the large-scale clustering contamination $\Delta C_\ell / C_\ell^{\rm clean}$ alongside the unweighted-minus-weighted data difference (bottom right; the larger amplitude at $\ell < 10$ reflects the uncancelled stellar-density loss).*

**Stellar density is the one property the emulator gets wrong, and Balrog shares the failure.** In the densest tenth of the sky the emulator predicts 6.9% fewer lens galaxies than average and Balrog 8.0%, where the data show 3.6% fewer; the excess loss appears in all six bins and grows with stellar density (`results/transfer_sp_trends.json`). What is known:

- *Masking is not the cause.* The emulator is trained only on injections inside the joint mask and applied only inside it, the same footprint as the data; before that restriction the predicted loss near stars was larger still.
- *Unmodelled stellar wings are not the cause either*: Balrog injects into the real images, so scattered light and the wings of real stars are in its training labels, and the blending features see Gold neighbours, stars included.
- *The likely cause is stars entering the real sample* (inferred, not tested). Misclassified stars add to the data in proportion to the stellar density, offsetting the galaxies lost there. Balrog injects deep-field stars at a fixed fraction everywhere, and the uniform population applied here does the same, so neither tracks this term.
- *The Gaia density map is a proxy* at 3.4′ resolution for the faint stars that blend and contaminate; data, Balrog and emulator all see the same proxy, so it can blur the trend but does not explain the difference.

What to do: when stellar density matters, put stars into the truth catalogue at the density the star map gives at each position. The emulator was trained on injected stars as well as galaxies and predicts which of them enter the sample. Otherwise, model the residual stellar term with [`selection`](selection.md)'s template contamination.

**What the checks found.** Three choices in the inputs mattered more than network size:

- *Local blending.* Without the three neighbour features the held-out Brier score degrades from 0.062 to 0.076 and the AUC from 0.970 to 0.953, and in the most blended tenth of the sky the predicted density is $0.38\,\langle n\rangle$ where Balrog measures $0.22\,\langle n\rangle$ (`--no-blend` ablation, `results/transfer_validation_noblend.json`).
- *Blending enters magnification.* Magnifying an object leaves its real neighbours unchanged, so its blending features change too. Leaving them fixed gave $C = 0.76$ for the metadetect sample against Balrog's 0.82 ($6\sigma$ low); propagating them closed the gap.
- *Extinction only through the depth margin.* Given Balrog's tile-averaged extinction as separate inputs, the network used them as tile labels: held-out scores were unchanged, but on a uniform population with extinction from the CSFD map it produced a spurious rise and fall of 10% peak to trough across $E(B-V)$. With extinction entering only through depth minus extincted magnitude, that structure disappears and the predicted density follows the data in $E(B-V)$ ($\chi^2 = 9$ for 10 bins).

Training only on injections inside the joint mask also matters: injections that land in masked holes around bright stars are never in any sample, and a model trained on them predicts a stellar-density trend the masked data cannot show.

Reproduce with `scratch/desy6/stage_transfer.py` (staging, login node) and `python scripts/validate_transfer.py prepare | fit | check | magnification | sp | selection`, then `python scripts/plot_transfer.py`; `prepare`, `magnification` and `sp` ran on 16 CPUs with 110–160 GB in 13, 8 and 55 minutes, `fit` and `check` on one A100.

Against other codes on the same held-out injections, see the [landscape comparison](../validation/landscape/transfer.md).


## Limits

- **Trained on one survey's injections.** A fitted model is a statement about DES Y6 metadetect and Gold/MagLim++ processing of the Y6 deep-field population. Applying it to another survey, or to galaxies unlike the deep fields (fainter than $i \approx 25.5$, extreme colours), extrapolates. The code itself assumes no survey; a UNIONS model needs UNIONS injections from [`images`](images.md) and [`measure`](measure.md).
- **Refitting for another survey.** The code assumes no survey; a new fit needs a synthetic-source-injection table for that survey with one row per injected object, detected or not:
  - truth: position, intrinsic flux per band, the Milky Way extinction applied, size, bulge fraction, intrinsic ellipticity and the rotation applied;
  - the label: in the measured catalogue after its quality cuts;
  - for detected objects: measured fluxes and errors, $S/N$, size (or size ratio to the PSF), ellipticity and PSF ellipticity;
  - for the shear layer, the measured ellipticity in sheared arms (metadetect's `1p/1m/2p/2m`, or paired injections at $\pm g$);
  - and, in the survey's own maps at each injection position: depth, seeing, sky noise and airmass per band, extinction, stellar density, the footprint mask, and the survey's real detections as neighbours.

  How many: the 4-million-injection fit (2 million detected) matches the 20-million one to 0.0004 in detection AUC and 0.0004 in Brier score on held-out sky (`results/transfer_bench_summary.json`), but, fitted with the smaller default mixture, its median measured-minus-true magnitudes are 2–3 times further off. A few million injections spread over the full range of conditions is the minimum; for UNIONS, at Balrog's density of about 14,000 injections per 0.5 deg² tile, that is 300 or more tiles chosen to span the survey's depth, seeing and stellar density. [`images`](images.md) and [`measure`](measure.md) produce such a table.
- **Selection layers know only what Balrog knows.** MagLim++ selection uses DNF photometric redshifts and WISE photometry that Balrog copies from the deep fields rather than measuring; the emulator inherits both. That copy is a plausible cause of the low magnification response in MagLim++ bins 1 and 2 (WISE fluxes are not magnified in Balrog's paired run while optical fluxes are), but this was not tested.
- **The faint end is the least accurate.** Above $i \approx 23.5$, where metadetect's $S/N > 10$ cut truncates the distributions, medians of measured-minus-true magnitude are off by up to 0.03 mag (0.08 mag in $z$ at $i = 25$) and widths by up to 9%; a larger mixture trained longer helps (`results/transfer_mdn_capacity.json`).
- **Draws are clipped to the training range** of each measured quantity; a mixture component of negligible weight otherwise produces values far outside it about once per million draws.
- **Shapes are first order in shear.** $e_{\rm obs} = A\,e_{\rm int} + R\,g + \alpha\,e_{\rm PSF} + c + \sigma n$ neglects the shape-noise dependence on shear and any correlation between the shape noise and the photometric outputs; $R$ is the metadetect response (calibrated shear needs $1/\langle R \rangle$, as in DES), not a multiplicative bias from image simulations, and Balrog cannot measure blending-induced $m(z)$ because it has no truth for the real galaxies it is injected among.
- **Blending features need a neighbour catalogue.** Applied to a mock, `neighbour_features` should be computed from the mock's own detectable objects, or from a real catalogue at real positions as here; the two are not the same population. Neighbour features computed from truth rather than detections have not been tested.
- **Not a calibration of any survey's redshift distribution.** The layers emulate selection and measurement; calibrating a real sample's $n(z)$ is analysis and is out of scope.

