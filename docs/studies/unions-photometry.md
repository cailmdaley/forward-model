# UNIONS photometry and HATS spectroscopic redshifts

On 199.37 deg² of UNIONS DR6 five-band (`ugriz`) photometry, two independent redshift calibrations agree: self-organising-map (SOM) direct calibration with [`narcissus.redshift.calibration`](../tools/calibration.md) and clustering redshifts with [`narcissus.redshift.redshift_clustering`](../tools/redshift_clustering.md) match within $1.1\sigma$ in all four tomographic bins.
The real-sky choices matter more than the algorithm settings: which spectra calibrate the SOM moves the bin-3 mean redshift by up to 0.074, and clustering redshifts against DESI need a footprint where bright- and dark-time coverage overlap to give physical galaxy biases.

## Setup

- **Sources.** 856 UNIONS DR6 tiles around the Extended Groth Strip (EGS); after flag, morphology and $18 < r < 24.5$ cuts and a BPZ photometric-redshift range $Z_B \in [0.10, 1.20]$, 6,354,593 galaxies (8.85 arcmin⁻²) in four equal-count bins.
- **Spectra.** Sébastien Fabbro's CANFAR HATS spectroscopic compendium (`zensus/20261122`): 142,776 calibrators matched within 1″, from DESI DR1, SDSS DR17 and EGS DEEP2/DEEP3.
- **SOM calibration.** A $64 \times 64$ SOM on ten `ugriz` colours plus $r$ magnitude, trained on the calibrators in 20.7 s on 16 CPU cores, grouped into 1,000 cell groups and cleaned with the Wright et al. (2020) gold cut.
  Groups holding 99.94% of sources contain at least one calibrator.
- **Clustering redshifts.** The cross-correlation of each source bin with spectroscopic reference galaxies in thin redshift slices, at 1.5–5 comoving Mpc, against SDSS DR17 over 173.1 deg² (bins 1–3, since SDSS stops at $z = 0.90$) and DESI DR1 over 38.4 deg² (all four bins), fitted as a shift and stretch of the SOM $n(z)$.

## Results

| Bin | $Z_B$ range | SOM $\langle z \rangle$ | Gold fraction | $\sigma_{\rm 3sDir}$ (199 deg²) | WZ − SOM, SDSS | WZ − SOM, DESI |
|---:|---|---:|---:|---:|---:|---:|
| 1 | $[0.10, 0.45)$ | 0.3636 | 92.91% | 0.0059 | $+0.0055 \pm 0.0151$ | $-0.0251 \pm 0.0386$ |
| 2 | $[0.45, 0.64)$ | 0.5436 | 96.27% | 0.0044 | $-0.0149 \pm 0.0138$ | $-0.0088 \pm 0.0562$ |
| 3 | $[0.64, 0.82)$ | 0.7649 | 92.55% | 0.0045 | $-0.0126 \pm 0.0128$ | $+0.0076 \pm 0.0271$ |
| 4 | $[0.82, 1.20]$ | 0.9992 | 98.21% | 0.0045 | — | $-0.0144 \pm 0.0894$ |

*$\sigma_{\rm 3sDir}$ is the SOM uncertainty on $\langle z \rangle$ from 2,000 draws including shot noise and sample variance over the full patch; at an EGS-like 2 deg² it rises to 0.0122–0.0168. WZ is the clustering-redshift mean.*

![SOM direct calibration versus clustering-redshift n(z) across four tomographic bins](../figures/unions_som_vs_wz_nz.png)

*The fiducial SOM $n(z)$ (teal) against clustering-redshift points (black: SDSS, bins 1–3; grey: DESI, bin 4) and the shift-and-stretch fits to them (dashed orange: SDSS; green: DESI); vertical lines mark the SOM and clustering-redshift means.*

**Calibrator selection.** SOM architecture changes (`32×32` to `101×101`, 500 to 2,000 groups, training on wide galaxies) stay within $|\Delta\langle z \rangle| \le 0.0075$.
The spectra used do not: EGS DEEP2/DEEP3 alone pulls bin 3 down by $-0.0527$, from large-scale structure in that single field, and DESI DR1 + SDSS DR17 alone pulls bins 1–3 up by $+0.0187$, $+0.0300$ and $+0.0214$, because DESI's completeness dips at $z \in [0.50, 0.70]$ between its target classes.
Clustering redshifts arbitrate: in bin 2 SDSS gives $\langle z \rangle = 0.5287 \pm 0.0138$, rejecting the DESI+SDSS-only SOM (0.5737) by $3.3\sigma$, and in bin 3 it lies $3.1\sigma$ above EGS-only and $2.7\sigma$ below DESI+SDSS-only.
Neither subset alone is unbiased; the combined sample is.

**Reference footprint.** Without the joint bright- and dark-time mask, holes in DESI Year-1 dark-time coverage inflate the reference auto-correlation and give an unphysical median reference bias $b_r = 4.97$.
On the clean footprints, SDSS gives median $b_r = 2.07$ and DESI 1.53 at 1.5–5 cMpc, rising with redshift through each survey's target classes as expected.

**Clustering-redshift modelling.** The main lever is the prior on the slope $\alpha$ of the source bias with redshift: fixing $\alpha = 0$ instead of $\alpha = 1 \pm 1$ shifts the SDSS means up by $+0.003$ to $+0.005$, and freeing it removes the negative pull at the cost of roughly doubling $\sigma_{\langle z \rangle}$.
Magnification changes the SDSS means by $\le 0.0001$.
With 26 DESI slices and 40 jackknife patches, inverting the full jackknife covariance shifts bin 3 by $-0.066$, so the diagonal fit is the fiducial one.

**Differentiable zero points.** The derivative of $\langle z \rangle$ with respect to the five zero-point offsets, through `soft_cell_weights` with `jax.jacrev`, agrees with finite differences to $3.99 \times 10^{-9}$, and traces the 4000 Å break moving redward: $+0.170\ \mathrm{mag}^{-1}$ in $g$ for bin 1 up to $+0.368\ \mathrm{mag}^{-1}$ in $i$ for bin 4.

![Clustering-redshift shift ablations relative to fiducial SOM across four bins](../figures/unions_wz_ablations.png)

*Clustering-redshift minus SOM mean for each modelling choice (scale cut, covariance, bias slope, magnification, $w_{mm}(z)$); the SDSS fits at 1.5–5 cMpc cluster tightly around the SOM's $\pm 1\sigma$ band (grey), and the DESI fits are consistent with it within their larger errors.*

## What it means for a user

The two calibration routes in `narcissus.redshift` run end to end on real survey data and agree within the clustering-redshift errors.
The spectroscopic sample, not the SOM configuration, is where a calibration goes wrong; combine independent spectroscopic surveys and use clustering redshifts to check the result.
For clustering redshifts, use reference samples with uniform coverage, keep the number of redshift slices well below the number of jackknife patches, and report results under more than one bias-slope prior.

Numbers from `scripts/validate_unions_photometry.py`.
