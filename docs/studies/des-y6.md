# DES Y6 source redshifts

Run on public Dark Energy Survey Year 6 (DES Y6) catalogues, [`narcissus.redshift.calibration`](../tools/calibration.md) reproduces the published mean redshifts of the self-organising-map (SOM) calibration stage in bins 1–3 within 0.8σ and sits 1.26σ low in bin 4.
The transfer weights dominate the answer: dropping the shear weight and response shifts bin 1 by +0.113 (+9.4σ), while the deep-SOM seed, deep photometry, and point redshifts versus full $p(z)$ each move the means by at most 0.0041.

## Setup

SOMPZ, the DES method, assigns wide-field galaxies to cells of a SOM trained on their photometry, links those cells to cells of a deep, many-band SOM through Balrog (DES's synthetic-source injection), and gives each deep cell a redshift distribution from a calibration sample.
Every input here is public (21.5 GB staged):

- **Wide sample.** The DES Y6 metadetect shape catalogue, 139,662,173 galaxies in four tomographic bins with `griz` fluxes, shear weights $w$ and responses $R$.
- **Deep sample.** DES Y3 deep fields in COSMOS, SN-C3, SN-E2 and SN-X3 (`ugrizJHKs`); 490,537 objects with at least one Balrog detection (DES: 489,886).
- **Balrog transfer sample.** 41,065,732 detections after the DES selection and mask (DES: 41,013,618).
- **Redshift calibration sample.** 127,576 objects: 18,457 public spectra, then COSMOS2020 full $p(z)$.
  PAUS+COSMOS sits behind a login, so its objects fall back to COSMOS2020.

The 64×64 deep SOM and 32×32 wide SOM are trained with `calibration.train_som` on one A100 GPU in 397.7 s and 226.4 s; assigning all 139.7M wide galaxies takes 257.7 s.

## Results

The reference is the SOMPZ stage of Yin et al. (2025, arXiv:2510.23566) Table 2, before the clustering-redshift and blending steps of the final DES product.

| Bin | `narcissus` (DES wide bins) | `narcissus` (own wide bins) | DES Table 2 SOMPZ | $\sigma_{\rm T2}$ | Difference (DES bins) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4057 | 0.3723 | 0.415 | 0.012 | −0.78σ |
| 2 | 0.5464 | 0.5410 | 0.548 | 0.011 | −0.14σ |
| 3 | 0.8338 | 0.8331 | 0.842 | 0.012 | −0.69σ |
| 4 | 1.1437 | 1.1358 | 1.179 | 0.028 | −1.26σ |

**DES wide bins** uses DES's published per-galaxy bin labels, isolating the deep-field and transfer chain.
**Own wide bins** is end to end: each wide cell goes to the bin holding most of its $p(z)$, matching DES's labels on 82.5% of weighted sources; reassigned cells at the bin edges pull bin 1 down by −0.033.
Against the public final $n(z)$ the total variation distance is 7.7%, 5.3%, 6.1% and 7.9%: the single-realisation $n(z)$ keeps narrow COSMOS large-scale-structure spikes that DES's ensemble averages over.

![Full n(z) comparison per tomographic bin against DES Y6](../figures/desy6_nz_comparison.png)

*The rebuilt $n(z)$ (teal: DES wide bins; dashed orange: own wide bins) follows the DES Y6 public mean and its 68%/95% envelope (black and grey) in every bin, with sharper large-scale-structure spikes.*

Changing one ingredient at a time shows where the answer comes from:

- **Shear weight and response.** Without $w$ and $R$, faint higher-redshift galaxies get too much weight: +0.1132 in bin 1 (9.43σ).
- **Injection-count weight.** Without $1/N_{\rm inj}$, the over-injected bright objects pull every bin low by 0.019 to 0.043.
- **Calibration sample.** Spectra alone, without COSMOS2020, drop bin 4 by −0.0728 (2.60σ).
- **Small effects.** The deep-SOM seed, Y6 deep `griz`, empty-cell filling, COSMOS2020 point redshifts, dropping spectra and restricting $N_{\rm inj}$ to the mask each move the means by at most 0.0041 ($\le 0.18\sigma$).

![Single-ingredient ablations relative to fiducial narcissus SOMPZ](../figures/desy6_ablations.png)

*Mean-redshift shifts for 18 single-ingredient changes; orange bars leave DES's $\pm 1\sigma$ band (grey), and most changes stay well inside it.*

The residual offset in bin 4 survives every public-data variation tested; DES's trained SOMs, PAUS+COSMOS and exact per-injection weighting are the untested ingredients.

## Uncertainties and weak-lensing modes

The four SOMPZ uncertainty terms (shot noise, sample variance, deep zero points and redshift-sample bias) are all computed with `narcissus.redshift.calibration`.
Their total is 0.0075, 0.0080, 0.0076 and 0.0130 per bin when the redshift-sample bias is drawn independently per cell, against DES's 0.012, 0.011, 0.012 and 0.028.
Shot noise, sample variance and zero points run 0.3 to 0.7 times DES's, because this implementation leaves out parts of DES's error propagation (Balrog-weighted effective counts, separate deep-field fluctuations, zero-point shifts in the injected photometry); drawing one coherent redshift-sample bias brackets DES from above (0.0179 to 0.0422).

`calibration.fit_nz_modes` compresses $n(z)$ uncertainty into the modes that matter for cosmic shear.
On 4,000 draws of DES's public ensemble, 7 modes (DES's published count) capture 99.95% of the expected $\Delta\chi^2$; the rebuilt ensemble has the same eigenvalue decay.

## What it means for a user

`narcissus.redshift.calibration` reproduces the DES Y6 SOMPZ calibration from public data to within the published uncertainty in three of four bins, with SOM training and assignment taking minutes on one GPU.
The weights carried through the Balrog transfer, not the SOM details, set the answer, so they are where a SOMPZ calibration needs the most care.
Clustering redshifts and blending corrections are not part of this run.

Numbers from `scripts/validate_desy6.py`.
