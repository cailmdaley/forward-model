# UNIONS photometry and HATS spectroscopic redshifts

Run on 199.37 deg² of UNIONS DR6 five-band (`ugriz`) photometry and Sébastien Fabbro's CANFAR HATS spectroscopic compendium (`zensus/20261122`), [`narcissus.redshift.calibration`](../tools/calibration.md) and [`narcissus.redshift.redshift_clustering`](../tools/redshift_clustering.md) agree within $1.1\sigma$ across all four equal-count tomographic bins.
Direct SOM calibration on 6,354,593 clean galaxies yields fiducial mean redshifts of 0.3636, 0.5436, 0.7649, and 0.9992 with gold fractions of 92.9%, 96.3%, 92.6%, and 98.2%.
Independent clustering redshifts measured against SDSS DR17 (173.1 deg², bins 1–3) give $\Delta\langle z \rangle = \langle z \rangle_{\rm WZ} - \langle z \rangle_{\rm SOM} = +0.0055 \pm 0.0151$, $-0.0149 \pm 0.0138$, and $-0.0126 \pm 0.0128$ at 1.5–5 cMpc, while DESI DR1 restricted to its joint bright- and dark-time overlap (38.4 deg², bins 1–4) gives $-0.0251 \pm 0.0386$, $-0.0088 \pm 0.0562$, $+0.0076 \pm 0.0271$, and $-0.0144 \pm 0.0894$.
Across both tools, real-sky choices dominate over algorithm settings: spectroscopic selection splits EGS DEEP2/3 from DESI+SDSS SOM calibrations by up to 0.074 in bin 3 (with SDSS clustering redshifts favouring the combined sample), and intersecting DESI Year-1 bright- and dark-time coverage is required to recover physical reference galaxy biases.

## Staged data and sample selection

Every staged input is recorded with exact CANFAR URIs, versions, row counts, and SHA-256 checksums in `scratch/unions_nz/README.md` (4.8 GB total staged under `$SCRATCH/unions-nz/`):

- **UNIONS DR6 photometry.** All 856 contiguous `UNIONS_DR6` `_ugriz_photoz_ext.cat` tiles covering $\mathrm{RA} \in [202.0^\circ, 226.0^\circ]$, $\mathrm{Dec} \in [42.0^\circ, 54.5^\circ]$ (199.37 deg² box, zero missing tiles, enclosing the Extended Groth Strip) contain 28,468,805 deduplicated objects.
- **Galaxy and tomographic selection.** Requiring `Flag == 0`, complete five-band GAaP `ugriz` photometry (applying the UNIONS `z2` fallback offset of $-0.110489$ mag where primary `z` is missing), finite positive flux errors, extended morphology (`FLUX_RADIUS > 2.2`, `MU_MAX - MAG_AUTO > -0.6`), and $18 < r < 24.5$ leaves 7,852,118 clean galaxies (out of 15,314,443 five-band detections). Restricting to BPZ $Z_B \in [0.10, 1.20]$ leaves 6,354,593 tomographic sources (1,004,847 via `z2` fallback; 8.85 arcmin⁻² overall), split into four equal-count bins at $Z_B = [0.10, 0.45, 0.64, 0.82, 1.20]$.
- **CANFAR HATS spectroscopic compendium (`zensus/20261122`).** The 93 `Norder=5` HATS partitions overlapping the patch contain 1,740,463 rows, of which 270,315 are clean galaxies (`specz_class == "GALAXY"`, `specz_norm_flag >= 3`, $0.005 < z < 4.0$): 191,462 from DESI DR1, 55,305 from SDSS DR17, and 13,446 from EGS DEEP2/DEEP3. Cross-matching within 1″ to the clean UNIONS galaxies yields 142,776 calibrators (115,948 in $Z_B \in [0.10, 1.20]$: 107,136 DESI DR1, 19,465 SDSS DR17, and 8,767 EGS DEEP2/3, of which 7,670 fall in the BPZ range), with only 462 star matches (0.32% contamination). Against $z_{\rm spec}$, UNIONS BPZ achieves $\mathrm{NMAD} = 0.0390$ and a 3.44% outlier rate ($|\Delta z|/(1+z) > 0.15$).

## SOM direct calibration

The fiducial SOM follows the UNIONS 11-feature space (all ten `ugriz` colours plus `r` magnitude, z-score standardised) on a $64 \times 64$ periodic Euclidean grid trained for 60 epochs on all 142,776 calibrators (`train_som` in 20.7 s on 16 CPU cores), compressed into 1,000 Ward groups with `group_som_cells` and calibrated with `gold_selection` plus `direct_calibrate` (`results/unions_photometry_nz.json`).
Across the 4,012 source-occupied cells, 3,896 (99.85% of sources) contain at least one calibrator (3,704 with $\ge 5$, median 31 per cell); after grouping into 1,000 Ward clusters, 980 of 997 source-occupied groups (99.94% of sources) contain at least one calibrator (941 with $\ge 5$, median 86.5 per group).
The Wright et al. (2020) gold quality cut selects threshold $t = 0.400$, retaining 92.6%–98.2% of sources across the four bins.

| Bin | $Z_B$ range | $N_{\rm src}$ | $n_{\rm eff}^{\rm gold}$ [arcmin⁻²] | $N_{\rm cal}$ | Mean $Z_B$ | SOM $\langle z \rangle$ | Gold frac | $\sigma_{\rm boot}$ | $\sigma_{\rm 3sDir}$ (199 deg²) | $\sigma_{\rm 3sDir}$ (2 deg²) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | $[0.10, 0.45)$ | 1,590,502 | 2.06 | 76,572 | 0.3209 | 0.3636 | 92.91% | 0.0044 | 0.0059 | 0.0157 |
| 2 | $[0.45, 0.64)$ | 1,617,373 | 2.17 | 16,246 | 0.5465 | 0.5436 | 96.27% | 0.0051 | 0.0044 | 0.0122 |
| 3 | $[0.64, 0.82)$ | 1,525,027 | 1.97 | 10,685 | 0.7265 | 0.7649 | 92.55% | 0.0043 | 0.0045 | 0.0152 |
| 4 | $[0.82, 1.20]$ | 1,621,691 | 2.22 | 12,445 | 0.9927 | 0.9992 | 98.21% | 0.0026 | 0.0045 | 0.0168 |

Uncertainty ensembles are drawn in two ways: 1,000 multinomial calibrator bootstraps (shot noise only, $\sigma_{\langle z \rangle} = 0.0026\text{–}0.0051$) and 2,000 `sample_3sdir_nz` draws on $\Delta z = 0.05$ over $z \in [0, 2.5]$ with 10 superphenotypes (overlap metric 0.460) and `sample_variance_lambda` at $b = 1.3$.
At the full 199.4 deg² patch area `3sDir` yields $\sigma_{\langle z \rangle} = 0.0044\text{–}0.0059$, while at an EGS-like 2.0 deg² deep-field area (reflecting the small sky footprint that dominates faint high-$z$ spectra) sample variance inflates $\sigma_{\langle z \rangle}$ to 0.0122–0.0168.

## SOM sensitivity, calibrator selection, and diagnostics

Varying SOM resolution, Ward group count, training sample, metric, and calibrator selection relative to the fiducial $64 \times 64$ (`n_groups = 1000`) calibration isolates which choices move $\langle z \rangle$:

| Variant | $\Delta\langle z \rangle$ Bin 1 | $\Delta\langle z \rangle$ Bin 2 | $\Delta\langle z \rangle$ Bin 3 | $\Delta\langle z \rangle$ Bin 4 | Gold frac [%] |
|---|---:|---:|---:|---:|---|
| Euclidean $64 \times 64$, `g500` | +0.0024 | +0.0016 | +0.0050 | −0.0012 | 94.4 / 96.9 / 95.1 / 98.8 |
| Euclidean $64 \times 64$, `g2000` | −0.0005 | −0.0002 | −0.0059 | +0.0010 | 92.5 / 95.7 / 90.5 / 97.7 |
| Euclidean $64 \times 64$, `g250` | +0.0083 | −0.0009 | +0.0143 | −0.0009 | 96.0 / 97.6 / 96.6 / 99.3 |
| Euclidean $32 \times 32$, `g500` | +0.0071 | −0.0030 | +0.0040 | −0.0015 | 95.5 / 96.7 / 95.5 / 99.0 |
| Euclidean $101 \times 101$, `g1000` | −0.0015 | −0.0003 | +0.0036 | +0.0010 | 91.9 / 95.8 / 92.8 / 98.2 |
| Euclidean $101 \times 101$, `g2000` | −0.0011 | −0.0053 | −0.0032 | +0.0022 | 91.8 / 93.7 / 89.3 / 97.3 |
| Wide-trained $64 \times 64$, `g1000` | −0.0054 | −0.0075 | +0.0046 | +0.0050 | 89.2 / 87.2 / 86.4 / 95.3 |
| Noise-aware `asinh` fluxes $32 \times 32$, `g400` | +0.0141 | −0.0005 | +0.0158 | +0.0041 | 88.0 / 98.1 / 95.8 / 98.9 |
| Calibrators: EGS DEEP2/DEEP3 only ($N = 7{,}670$) | −0.0142 | −0.0183 | −0.0527 | −0.0122 | 95.9 / 94.3 / 89.9 / 96.6 |
| Calibrators: DESI DR1 + SDSS DR17 only ($N = 98{,}499$) | +0.0187 | +0.0300 | +0.0214 | +0.0010 | 92.9 / 88.6 / 85.3 / 97.5 |
| No gold QC (all supported groups) | +0.0356 | +0.0023 | +0.0083 | +0.0010 | 99.4 / 96.5 / 94.7 / 98.9 |

SOM architecture changes (`32×32` through `101×101`, `500`–`2000` groups, or training on wide galaxies rather than calibrators) stay within $|\Delta\langle z \rangle| \le 0.0075$.
Over-coarsening to 250 groups or switching to the noise-aware `asinh` flux SOM on linear GAaP fluxes and errors (trained on 60,000 calibrators, assigning 200,000 sources in 268.3 s) shifts bins 1 and 3 by +0.008 to +0.016, driven by cells near the $z \approx 0.45$ and $z \approx 0.8$ colour boundaries.
Dropping the gold quality cut shifts bin 1 up by +0.0356 (0.3636 to 0.3992) by admitting high-redshift interlopers in the 7% of bin-1 cells that fail the $|z_{\rm spec} - Z_B|$ cut.

Spectroscopic selection is the single largest lever in the SOM calibration.
Calibrating on EGS DEEP2/DEEP3 alone (7,670 magnitude-limited spectra without colour preselection) pulls every bin low, reaching $-0.0527$ in bin 3 ($\langle z \rangle = 0.7122$) from single-field large-scale structure in EGS (an overdensity near $z \approx 0.73$ and underdensity near $z \approx 0.85$).
Conversely, calibrating on DESI DR1 + SDSS DR17 alone (98,499 spectra) pulls bins 1–3 high by $+0.0187$, $+0.0300$, and $+0.0214$, because DESI's spectroscopic completeness dips at $z \in [0.50, 0.70]$ between BGS and LRG/ELG targets, underweighting the low-$z$ half of cells that span $z \approx 0.5\text{–}0.85$.
The two subsets bracket the combined `zensus` calibration by 0.033, 0.048, and 0.074 in bins 1–3.

**Differentiable zero-point response.** Applying `soft_cell_weights` at temperature $T = 0.25$ and differentiating $\langle z \rangle$ with respect to five-band zero-point offsets $\delta_{\rm ZP} = (\delta u, \delta g, \delta r, \delta i, \delta z)$ via `jax.jacrev` agrees with central finite differences ($h = 10^{-5}$ mag) to $3.99 \times 10^{-9}$ maximum relative difference across all 20 bin–band entries.
The Jacobian traces the 4000 Å break stepping redward across the filter set: $+0.170\ \mathrm{mag}^{-1}$ in $g$ for bin 1, $+0.237$ and $+0.337\ \mathrm{mag}^{-1}$ in $r$ for bins 2 and 3, and $+0.368\ \mathrm{mag}^{-1}$ in $i$ for bin 4.

**Weak-lensing mode compression.** Running `fit_nz_modes` with `cosmic_shear_metric` for a UNIONS-scale cosmic-shear forecast ($f_{\rm sky} = 0.12$, $\sigma_e = 0.27$, 25 multipoles in $\ell \in [30, 2000]$) requires 4 modes to capture $> 99\%$ of $E[\Delta\chi^2] = 18.10$ for the 2 deg² `3sDir` ensemble, 5 modes for the 199 deg² `3sDir` ensemble ($E[\Delta\chi^2] = 1.65$), and 6 modes for the bootstrap ensemble ($E[\Delta\chi^2] = 1.24$).

![SOM colour-space redshift map, differentiable zero-point sensitivity, and WL-mode compression](../figures/unions_som_diagnostics.png)

*Left: $64 \times 64$ Euclidean SOM coloured by mean spectroscopic redshift per cell (white cells lack calibrators; 99.94% of sources sit in supported Ward groups). Centre: $\partial\langle z \rangle/\partial\delta_{\rm ZP}$ from `jax.jacrev` through `soft_cell_weights` (bars) against central finite differences (black dots). Right: discarded cosmic-shear $E[\Delta\chi^2]$ fraction versus number of `WL-modes` kept.*

## Clustering redshifts

Clustering redshifts are measured with `measure_clustering_redshifts` (`r_power = -1`, `weight_mode = "bin"`, `bin_slop = 0.05`, 40 spatial $k$-means jackknife patches, 200,000 uniform randoms per survey mask) against two independent spectroscopic reference sets drawn from `zensus/20261122`:

- **SDSS DR17** across 173.1 deg² (45,267 clean galaxies in 16 slices of $\Delta z = 0.05$ over $z \in [0.10, 0.90]$, zero empty pixels or patches, overlapping 1.23M–1.38M gold UNIONS sources per bin). Because SDSS stops at $z = 0.90$, fits are evaluated on bins 1–3.
- **DESI DR1** restricted to pixels with complete joint bright- and dark-time coverage (`nside = 128` pixels with $\ge 60$ bright-time galaxies at $z < 0.45$ and $30\text{–}110$ dark-time galaxies at $z > 0.55$, leaving 38.4 deg², 43,558 galaxies in 26 slices over $z \in [0.10, 1.40]$, and 277k–309k gold UNIONS sources per bin across all four bins). Without this joint mask, DESI Year-1 dark-time holes across 105 of 732 bright-time pixels inflate the measured $w_{rr}$ auto-correlation and drive the inferred reference bias to an unphysical median $b_r = 4.97$.

On the clean footprints, both surveys recover textbook galaxy biases from $b_r(z) = \sqrt{w_{rr} \Delta z / w_{mm}}$: SDSS DR17 gives median $b_r = 2.07$ at 1.5–5 cMpc (2.02 at 5–15 cMpc), climbing from 1.16–1.63 in MGS ($z < 0.25$) through 1.98–2.19 in BOSS LOWZ/CMASS ($0.35 < z < 0.75$) to 2.73–3.05 in eBOSS LRG ($z > 0.75$); DESI DR1 gives median $b_r = 1.53$ at 1.5–5 cMpc (1.78 at 5–15 cMpc), rising from 1.04–1.40 in BGS to 1.50–2.23 in LRG/ELG.

![SOM direct calibration versus clustering-redshift n(z) across four tomographic bins](../figures/unions_som_vs_wz_nz.png)

*Fiducial SOM $n(z)$ (teal), EGS DEEP2/3-only SOM (dotted blue), and `asinh`-flux SOM (dot-dashed gold) compared against clustering-redshift measurements rescaled by their best-fit bias amplitude (black circles: SDSS DR17 over 173 deg² in bins 1–3; grey squares: DESI DR1 over 38.4 deg² in bin 4) and shift-and-stretch MAP fits at 1.5–5 cMpc (dashed orange: SDSS; green: DESI). Vertical lines mark fiducial SOM (dotted) and WZ posterior (dashed) mean redshifts.*

Forward clustering and magnification operators are precomputed with `build_wz_operators` (nonlinear Halofit $w_{mm}(z)$ fiducial, plus linear $P(k)$ and omitted-$w_{mm}$ ablations) and fitted to the fiducial SOM templates with `fit_nz_shift_stretch` (`dz_prior = (0, 0.15)`, `ln_stretch_prior = (0, 0.25)`).
The table reports $\Delta\langle z \rangle = \langle z \rangle_{\rm WZ} - \langle z \rangle_{\rm SOM}$ and its posterior standard deviation across scale cuts, covariance choices, bias models, magnification, and $w_{mm}(z)$ handling:

| Configuration | $\Delta\langle z \rangle$ Bin 1 | $\Delta\langle z \rangle$ Bin 2 | $\Delta\langle z \rangle$ Bin 3 | $\Delta\langle z \rangle$ Bin 4 |
|---|---:|---:|---:|---:|
| SDSS 1.5–5 cMpc ($\alpha = 1 \pm 1$, mag, diag) | $+0.0055 \pm 0.0151$ | $-0.0149 \pm 0.0138$ | $-0.0126 \pm 0.0128$ | — |
| SDSS 1.5–5 cMpc (full cov + Hartlap) | $+0.0120 \pm 0.0130$ | $-0.0236 \pm 0.0172$ | $-0.0045 \pm 0.0134$ | — |
| SDSS 1.5–5 cMpc (fixed $\alpha = 0$) | $+0.0106 \pm 0.0141$ | $-0.0103 \pm 0.0135$ | $-0.0099 \pm 0.0120$ | — |
| SDSS 1.5–5 cMpc ($\alpha = 0 \pm 1$) | $+0.0095 \pm 0.0151$ | $-0.0087 \pm 0.0156$ | $-0.0082 \pm 0.0126$ | — |
| SDSS 1.5–5 cMpc ($\alpha = 0 \pm 2.5$) | $+0.0103 \pm 0.0261$ | $+0.0045 \pm 0.0256$ | $-0.0031 \pm 0.0137$ | — |
| SDSS 1.5–5 cMpc (`exp_poly`, DES Y6) | $+0.0146 \pm 0.0314$ | $+0.0026 \pm 0.0261$ | $-0.0067 \pm 0.0188$ | — |
| SDSS 1.5–5 cMpc (no magnification) | $+0.0055 \pm 0.0151$ | $-0.0150 \pm 0.0135$ | $-0.0125 \pm 0.0128$ | — |
| SDSS 1.5–5 cMpc (linear $w_{mm}$, no mag) | $+0.0049 \pm 0.0152$ | $-0.0158 \pm 0.0133$ | $-0.0131 \pm 0.0128$ | — |
| SDSS 1.5–5 cMpc (omit $w_{mm}$, no mag) | $+0.0036 \pm 0.0155$ | $-0.0174 \pm 0.0130$ | $-0.0145 \pm 0.0128$ | — |
| SDSS 5–15 cMpc ($\alpha = 1 \pm 1$, mag, diag) | $-0.0004 \pm 0.0276$ | $-0.0387 \pm 0.0356$ | $+0.0132 \pm 0.0235$ | — |
| SDSS 5–15 cMpc (omit $w_{mm}$, no mag) | $-0.0029 \pm 0.0277$ | $-0.0417 \pm 0.0363$ | $+0.0115 \pm 0.0232$ | — |
| SDSS 1.5–5 cMpc (`fit_nz_modes`, 4 `WL-modes`) | $+0.0056 \pm 0.0151$ | $-0.0041 \pm 0.0102$ | $-0.0038 \pm 0.0148$ | — |
| DESI 1.5–5 cMpc ($\alpha = 1 \pm 1$, mag, diag) | $-0.0251 \pm 0.0386$ | $-0.0088 \pm 0.0562$ | $+0.0076 \pm 0.0271$ | $-0.0144 \pm 0.0894$ |
| DESI 1.5–5 cMpc (full cov + Hartlap) | $-0.0084 \pm 0.0448$ | $+0.0006 \pm 0.1261$ | $-0.0581 \pm 0.0457$ | $-0.0288 \pm 0.0892$ |
| DESI 1.5–5 cMpc (Davis–Peebles, diag) | $-0.0548 \pm 0.0428$ | $-0.0153 \pm 0.0741$ | $+0.0097 \pm 0.0284$ | $-0.0235 \pm 0.0816$ |
| DESI 1.5–5 cMpc (fixed $\alpha = 0$) | $-0.0108 \pm 0.0394$ | $+0.0030 \pm 0.0519$ | $+0.0112 \pm 0.0268$ | $-0.0049 \pm 0.0882$ |
| DESI 1.5–5 cMpc (no magnification) | $-0.0252 \pm 0.0383$ | $-0.0072 \pm 0.0546$ | $+0.0095 \pm 0.0292$ | $+0.0033 \pm 0.0956$ |
| DESI 1.5–5 cMpc (linear $w_{mm}$, no mag) | $-0.0268 \pm 0.0380$ | $-0.0088 \pm 0.0550$ | $+0.0090 \pm 0.0292$ | $+0.0022 \pm 0.0957$ |
| DESI 1.5–5 cMpc (omit $w_{mm}$, no mag) | $-0.0299 \pm 0.0376$ | $-0.0120 \pm 0.0559$ | $+0.0080 \pm 0.0292$ | $-0.0008 \pm 0.0960$ |
| DESI 5–15 cMpc ($\alpha = 1 \pm 1$, mag, diag) | $-0.0388 \pm 0.0574$ | $-0.0233 \pm 0.1164$ | $+0.0266 \pm 0.0749$ | $-0.0231 \pm 0.1135$ |
| DESI 1.5–5 cMpc (`fit_nz_modes`, 4 `WL-modes`) | $+0.0068 \pm 0.0153$ | $+0.0063 \pm 0.0117$ | $-0.0028 \pm 0.0148$ | $-0.0237 \pm 0.0162$ |

Five diagnostics emerge directly from the ablation matrix:

- **Consistency and calibrator-selection test.** Every fiducial WZ posterior sits within $1.1\sigma$ of the combined `zensus` SOM (`fit_nz_modes` sits within $0.4\sigma$ on SDSS and $1.5\sigma$ on DESI). In bin 2, SDSS WZ ($\langle z \rangle = 0.5287 \pm 0.0138$) matches EGS DEEP2/3 (0.5253) and rejects the DESI+SDSS-only SOM (0.5737) by $3.3\sigma$; in bin 3 ($\langle z \rangle = 0.7523 \pm 0.0128$), SDSS WZ lies $3.1\sigma$ above EGS DEEP2/3 (0.7122) and $2.7\sigma$ below DESI+SDSS-only (0.7863), directly confirming that neither calibrator subset alone is unbiased on this patch.
- **Bias-slope prior drives the apparent negative shift.** Under the fiducial $\alpha = 1 \pm 1$ prior, SDSS bins 2 and 3 sit low by $-0.0149$ and $-0.0126$, and DESI bins 1, 2, and 4 sit low by $-0.009$ to $-0.025$. Moving from $\alpha = 1 \pm 1$ to fixed $\alpha = 0$ shifts every bin positive by $+0.003$ to $+0.005$ on SDSS ($+0.004$ to $+0.014$ on DESI); freeing the slope to $\alpha = 0 \pm 2.5$ or `exp_poly` moves SDSS bins 2 and 3 to $+0.0045 \pm 0.0256$ and $-0.0031 \pm 0.0137$, removing the negative pull altogether at the cost of roughly doubling $\sigma_{\langle z \rangle}$.
- **Omitting $w_{mm}(z)$ biases every bin negative.** Replacing the nonlinear Halofit $w_{mm}(z)$ factor with a constant shifts every single bin negative by $-0.0019$ to $-0.0025$ on SDSS and $-0.0015$ to $-0.0048$ on DESI across both scale cuts, with linear $w_{mm}(z)$ falling midway between nonlinear and omitted.
- **Scale cut and magnification.** Widening the scale cut from 1.5–5 to 5–15 cMpc roughly doubles the jackknife errors without a consistent directional offset (moving SDSS bins 1–3 by $-0.006$, $-0.024$, and $+0.026$). Turning magnification off changes SDSS $\langle z \rangle$ by $\le 0.0001$ and DESI bin 4 by $+0.018$ (0.2$\sigma$).
- **Jackknife covariance rank stress.** With 40 patches and 16 SDSS slices ($p/N_{\rm patch} = 0.40$), full covariance with Hartlap agrees with the diagonal fit within 0.009; with 26 DESI slices ($p/N_{\rm patch} = 0.65$), inverting the noisy jackknife covariance shifts DESI bin 3 by $-0.066$ and doubles bin 2's uncertainty ($0.056 \to 0.126$), reproducing on real data the rank-stressed behaviour noted in [`redshift_clustering`](../tools/redshift_clustering.md).

![Clustering-redshift shift ablations relative to fiducial SOM across four bins](../figures/unions_wz_ablations.png)

*Posterior shift $\langle z \rangle_{\rm WZ} - \langle z \rangle_{\rm SOM}$ across SDSS DR17 (top block) and DESI DR1 (bottom block) scale-cut, covariance, bias-model, magnification, and $w_{mm}(z)$ ablations. Grey bands show the $\pm 1\sigma$ 2 deg² `3sDir` SOM uncertainty.*

## Reproduce

Stage the 856 UNIONS DR6 tiles and 93 `zensus/20261122` HATS partitions under `$SCRATCH/unions-nz/` with `python scratch/unions_nz/stage_unions_nz.py` (see `scratch/unions_nz/README.md` for CANFAR proxy setup and checksums), then run `python scripts/validate_unions_photometry.py --part all --threads 16 --n-patch 40` to write `results/unions_photometry_nz.json` and the three figures above.
