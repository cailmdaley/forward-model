# DES Y6 source redshifts

We ran [`narcissus.redshift.calibration`](../tools/calibration.md) on public Dark Energy Survey Year 6 (DES Y6) catalogs.
It reproduces the published mean redshifts of the self-organizing map (SOM) calibration stage within 0.8σ in bins 1–3, and its bin-4 mean is 1.26σ low.
The transfer weights matter most.
Dropping the shear weight and response shifts bin 1 by +0.113 (+9.4σ).
In contrast, the deep-SOM seed, the deep photometry, and point redshifts versus full $p(z)$ each move the means by at most 0.0041.

## Setup

SOMPZ, the DES method, estimates $n(z)$ in three steps:

1. Assign wide-field galaxies to cells of a SOM trained on their photometry.
2. Link those cells to cells of a deep, many-band SOM through Balrog (DES's synthetic-source injection).
3. Give each deep cell a redshift distribution from a calibration sample.

We used only public inputs (21.5 GB staged):

- **Wide sample.** The DES Y6 metadetect shape catalog, 139,662,173 galaxies in four tomographic bins with `griz` fluxes, shear weights $w$, and responses $R$.
- **Deep sample.** DES Y3 deep fields in COSMOS, SN-C3, SN-E2, and SN-X3 (`ugrizJHKs`); 490,537 objects with at least one Balrog detection (DES: 489,886).
- **Balrog transfer sample.** 41,065,732 detections after the DES selection and mask (DES: 41,013,618).
- **Redshift calibration sample.** 127,576 objects: 18,457 public spectra, then COSMOS2020 full $p(z)$.
  PAUS+COSMOS requires a login, so for its objects we use COSMOS2020 instead.

`calibration.train_som` trains the 64×64 deep SOM in 397.7 s and the 32×32 wide SOM in 226.4 s on one A100 GPU.
Assigning all 139.7M wide galaxies takes 257.7 s.

## Results

We compare with the SOMPZ stage of Yin et al. (2025, arXiv:2510.23566) Table 2, which comes before the clustering-redshift and blending steps of the final DES product.

| Bin | `narcissus` (DES wide bins) | `narcissus` (own wide bins) | DES Table 2 SOMPZ | $\sigma_{\rm T2}$ | Difference (DES bins) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4057 | 0.3723 | 0.415 | 0.012 | −0.78σ |
| 2 | 0.5464 | 0.5410 | 0.548 | 0.011 | −0.14σ |
| 3 | 0.8338 | 0.8331 | 0.842 | 0.012 | −0.69σ |
| 4 | 1.1437 | 1.1358 | 1.179 | 0.028 | −1.26σ |

For the **DES wide bins** column, we use DES's published per-galaxy bin labels to isolate the deep-field and transfer chain.
The **own wide bins** column is end to end: we assign each wide cell to the bin that contains most of its $p(z)$.
These assignments match DES's labels on 82.5% of weighted sources.
Reassigning cells at the bin edges shifts bin 1 by −0.033.
Against the public final $n(z)$, the total variation distance is 7.7%, 5.3%, 6.1%, and 7.9%.
Our single-realization $n(z)$ keeps narrow COSMOS large-scale-structure spikes, which DES's ensemble averages out.

![Full n(z) comparison per tomographic bin against DES Y6](../figures/desy6_nz_comparison.png)

*The rebuilt $n(z)$ (teal: DES wide bins; dashed orange: own wide bins) follows the DES Y6 public mean and its 68%/95% envelope (black and gray) in every bin, with sharper large-scale-structure spikes.*

To see which ingredients drive the result, we changed one at a time:

- **Shear weight and response.** Without $w$ and $R$, faint higher-redshift galaxies get too much weight: +0.1132 in bin 1 (9.43σ).
- **Injection-count weight.** Without $1/N_{\rm inj}$, the over-injected bright objects bias every bin low by 0.019 to 0.043.
- **Calibration sample.** Using spectra alone, without COSMOS2020, shifts bin 4 by −0.0728 (2.60σ).
- **Small effects.** Changing the deep-SOM seed, Y6 deep `griz`, empty-cell filling, COSMOS2020 point redshifts, dropping spectra, or restricting $N_{\rm inj}$ to the mask moves the means by at most 0.0041 ($\le 0.18\sigma$) each.

![Single-ingredient ablations relative to fiducial narcissus SOMPZ](../figures/desy6_ablations.png)

*Mean-redshift shifts for 18 single-ingredient changes. Orange bars fall outside DES's $\pm 1\sigma$ band (gray); most changes are well inside it.*

The bin-4 offset persists in every public-data variation we tested.
We didn't test DES's trained SOMs, PAUS+COSMOS, or exact per-injection weighting.

## Uncertainties and weak-lensing modes

`narcissus.redshift.calibration` computes all four SOMPZ uncertainty terms: shot noise, sample variance, deep zero points, and redshift-sample bias.
When we draw the redshift-sample bias independently per cell, the totals are 0.0075, 0.0080, 0.0076, and 0.0130 per bin, against DES's 0.012, 0.011, 0.012, and 0.028.
Shot noise, sample variance, and zero points are 0.3 to 0.7 times DES's values, because our implementation leaves out parts of DES's error propagation: Balrog-weighted effective counts, separate deep-field fluctuations, and zero-point shifts in the injected photometry.
When we instead draw one coherent redshift-sample bias, the totals (0.0179 to 0.0422) bracket DES from above.

`calibration.fit_nz_modes` compresses $n(z)$ uncertainty into the modes that matter for cosmic shear.
On 4,000 draws of DES's public ensemble, 7 modes (the number DES publishes) account for 99.95% of the expected $\Delta\chi^2$.
Our rebuilt ensemble has the same eigenvalue decay.

## What it means for a user

`narcissus.redshift.calibration` reproduces the DES Y6 SOMPZ calibration from public data to within the published uncertainty in three of four bins.
SOM training and assignment take minutes on one GPU.
The result depends on the weights in the Balrog transfer, not on the SOM details, so put the most care into those weights in a SOMPZ calibration.
We didn't include clustering redshifts or blending corrections in this run.

`validation/validate_desy6.py` produces these numbers.
