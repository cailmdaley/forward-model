# End-to-end 3×2pt closure to cosmology

Across 64 independent synthetic UNIONS-scale 3×2pt mock catalogues (3,626 deg², 7.85 million lensed and magnified lenses in three tomographic bins, and 104.4 million sheared and intrinsically aligned sources in four bins), `narcissus` recovers all seven fitted cosmological and nuisance parameters through an external pseudo-$C_\ell$ estimator (NaMaster 3.0.1) and the package's differentiable theory vector (`narcissus.cosmology.spectra`) with BlackJAX NUTS to within $0.13\sigma$ of the single-mock posterior width.
Every fitted parameter passes Simulation-Based Calibration (68% coverage 60.9%–79.7%, 95% coverage 92.2%–100.0%, probability-integral-transform Kolmogorov–Smirnov $p = 0.51\text{–}0.92$), and the ensemble-mean 190-element data vector matches continuous `spectra` theory with $\chi^2 = 186.7$ for 190 degrees of freedom ($\mathrm{PTE} = 0.554$).
Two deliberate mis-specifications run through the same script fail cleanly: omitting lens magnification biases $A_{\rm IA}$ by $-1.41 \pm 0.11\sigma$ and $\Omega_m$ by $-1.09 \pm 0.13\sigma$ ($p_{\rm KS} < 10^{-9}$), and substituting a uniform binary lens mask that ignores spatially varying depth drives $\bar{\chi}^2 / \mathrm{dof} = 19{,}889 / 183$ and slams $\Omega_m$ to the 0.15 prior boundary on every mock.

Two real package defects surfaced when closing the loop and were fixed in `src/narcissus/` with tests: triangular shell windows (`theory.linear_windows`) broadened lens bins by 1.0%–1.5% and lost lognormal positive-definiteness at 60 Mpc (fixed by adding `theory.tophat_windows`), and per-shell linear-bias clipping on thin $\ell_{\max} = 1536$ lognormal shells clipped 22%–29% of pixels and suppressed $C_\ell^{gg}$ by 25.0% and $C_\ell^{gE}$ by 13.7% (fixed by adding `clustering.project_shells`).
Two physical limits of the analytic Gaussian likelihood and weak-shear theory remain visible in the derived amplitude parameter $S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$: coherent cross-$\ell$ non-Gaussian covariance in the lognormal shear fields widens the empirical scatter of $S_8$ by 1.38× over the Gaussian analytic width (reducing its 68%/95% coverage to 56.2%/84.4%), and exact reduced shear $g = \gamma / (1 - \kappa)$ in `catalog.paint_sources` adds $+0.21\sigma$ to $S_8$ at $\ell_{\max, E} = 1250$ (observed NUTS bias $+0.17 \pm 0.17\sigma$).

## Setup and independent forward-model paths

The test avoids closing on its own prediction by separating the discrete catalogue simulation from the continuum theory evaluation.
Every mock runs through shell synthesis, discrete Poisson galaxy sampling, per-galaxy Born lensing deflection and flux magnification, spatially varying depth cuts, and off-grid shape painting, then hands raw sky coordinates and ellipticities to an external C-library pseudo-$C_\ell$ code (`pymaster` / NaMaster 3.0.1).
Inference never calls the simulation tools: it evaluates continuum angular power spectra with `narcissus.cosmology.spectra.angular_cls` convolved with NaMaster's exact mode-coupling bandpower window matrices.

- **Cosmology and matter power spectrum.** Flat $\Lambda$CDM with $\Omega_m = 0.315$, $\Omega_b = 0.049$, $h = 0.674$, $n_s = 0.965$, $\sigma_8 = 0.811$ ($S_8 = \sigma_8 \sqrt{\Omega_m / 0.3} = 0.8310$), $w_0 = -1$, and $\sum m_\nu = 0.06$ eV, using `theory.make_cloelib_pk` (`mead2020` nonlinear and `linear` total-matter power spectra) with exact non-Limber projection below $\ell_{\rm Limber} = 400$.
- **Footprint and spatially varying depth.** A synthetic UNIONS-like northern footprint at `nside = 1024` covering 3,625.8 deg² ($f_{\rm sky} = 0.0879$, $\delta > 35°$, $|b| > 28°$, $100° < \alpha < 275°$) with 180 bright-star holes of radius $0.25°$–$0.90°$. A synthetic $5\sigma$ $r$-band depth map combines a Galactic-latitude gradient and correlated low-$\ell$ observing-condition modes ($\bar{m}_5 = 24.20$, $\mathrm{rms} = 0.175$ mag, clipped to $[23.75, 24.65]$).
- **Matter shells and lensing.** Ninety-four 60-Mpc comoving top-hat shells (`theory.tophat_windows`) from $z = 0$ to $z = 2.2$ at $\ell_{\max} = 1536$, solved to Gaussian shell spectra with `lognormal.solve_gaussian_spectra` (`shifts = 1.0`, `ncorr = 3`, full correlation below $\ell = 40$, minimum positive-definiteness scaling `1.0000`). Each realisation draws Threefry white-noise latents, synthesises lognormal shells on an oversampled Gauss–Legendre grid (`gl_oversample = 1.25`), analyses them once to harmonic coefficients `delta_alm`, and builds Born convergence, shear, and nonlinear-alignment (NLA) intrinsic-shear harmonic fields (`lensing.born_weights`, `lensing.born_source_weights`, `alignments.intrinsic_shear_alm`).
- **Lens catalogues (3 bins, ~7.85 million galaxies per mock).** Gaussian redshift distributions centred at $z_0 = 0.28, 0.46, 0.65$ ($\sigma_z = 0.08, 0.09, 0.10$), linear galaxy bias $b_1 = (1.4, 1.7, 2.0)$, cumulative count slopes $s = {\rm d}\log_{10} N / {\rm d}m = (0.7, 0.9, 1.1)$ (flux power-law index $\alpha = 2.5 s$), and mean surface density $0.20\ \mathrm{arcmin}^{-2}$ per bin. For each bin, `clustering.project_shells` projects `delta_alm` onto the bin's radial window, `clustering.sample_galaxies` draws exact sub-pixel positions (no HEALPix pixel window) over a locally boosted padded footprint, `clustering.lens_galaxies` deflects positions and computes per-galaxy magnification $\mu$, and a local flux cut $F_{\rm true} \mu > F_{\rm lim}(\hat{n})$ at the observed pixel imprints both lensing magnification and the spatially varying lens visibility $S_i(\hat{n}) \propto 10^{s_i (m_5(\hat{n}) - 24.2)}$.
- **Source catalogues (4 bins, ~104.4 million galaxies per mock).** Gaussian redshift distributions at $z_0 = 0.35, 0.58, 0.82, 1.15$ ($\sigma_z = 0.12, 0.14, 0.16, 0.22$), $2.0\ \mathrm{arcmin}^{-2}$ per bin ($8.0\ \mathrm{arcmin}^{-2}$ total), modulated by the depth map via `selection.template_selection` (exponential form, coefficient $0.12$). Intrinsic ellipticities are Gaussian with $\sigma_e = 0.26$ per component (clipped at $|e| \le 0.95$). `catalog.paint_sources` evaluates convergence, shear, and NLA intrinsic shear ($A_{\rm IA} = 0.8$, $\eta_{\rm IA} = 1.0$, $z_{\rm pivot} = 0.62$) at exact galaxy coordinates and composes them with exact reduced shear $g = \gamma / (1 - \kappa)$ and Seitz–Schneider shape composition.
- **External estimator and data vector.** NaMaster's catalogue-based pseudo-$C_\ell$ estimators (`NmtFieldCatalogClustering` with each lens bin's exact depth visibility $S_i$ as its mask, and `NmtFieldCatalog` for spin-2 shear) measure all 3 lens auto-spectra ($gg$), 12 galaxy–galaxy lensing cross-spectra ($gE$, plus $gB$ null), and 10 cosmic-shear auto- and cross-spectra ($EE$, plus $BB$ null) in 11 bandpowers with edges `[30, 55, 90, 140, 200, 280, 380, 520, 700, 950, 1250, 1537]`. The fiducial scale cuts keep $\ell < 380$ for $gg$ and $gE$ (6 bins each) and $\ell < 1250$ for $EE$ (10 bins), leaving a 190-element data vector and a top buffer band ($1250 \le \ell \le 1536$) excluded from the fiducial fit.
- **Gradient-based inference: NUTS vs Laplace.** We fit seven parameters $\theta = (\Omega_m, \sigma_8, A_{\rm IA}, \eta_{\rm IA}, b_1^{(1)}, b_1^{(2)}, b_1^{(3)})$ under wide flat priors ($\Omega_m \in [0.15, 0.55]$, $\sigma_8 \in [0.55, 1.15]$, $A_{\rm IA} \in [-4, 4]$, $\eta_{\rm IA} \in [-5, 5]$, $b_1^{(i)} \in [0.5, 3.5]$) with a Gaussian likelihood using the NaMaster analytic covariance $C_{\rm ana}$. Every mock runs both L-BFGS-B maximum a posteriori (MAP) + Gauss–Newton Laplace covariance using `jax.value_and_grad` and `jax.jacfwd` (6.2 s/mock) and full Hamiltonian Monte Carlo with BlackJAX NUTS preconditioned by the MAP Cholesky factor (2 chains × 120 warmup + 500 draws, 657 s/mock on 4 CPU cores). Full NUTS is the primary estimator because the curved $(\Omega_m, \sigma_8)$ banana shifts the MAP estimate of $S_8$ upward by $+0.15\sigma$ relative to the posterior mean; across all 64 fiducial mocks, NUTS reaches $\max \hat{R} = 1.004$ (median $1.000$), $\min \mathrm{ESS} = 624$ (median $1000$), and 2 divergent transitions in 64,000 draws.

## Parameter recovery and failing controls

For each parameter $\theta$ across $N = 64$ independent mocks, we measure the mean bias in units of the mean single-mock posterior standard deviation, $(\bar{\hat{\theta}} - \theta_{\rm true}) / \bar{\sigma}_\theta$, together with its standard error on the mean, $\sigma_{\rm emp} / (\sqrt{N} \, \bar{\sigma}_\theta)$, where $\sigma_{\rm emp}$ is the empirical standard deviation of the 64 posterior means.
We define $\chi^2 = (d - d_{\rm th})^T C_{\rm ana}^{-1} (d - d_{\rm th})$ and its probability to exceed (PTE) under a $\chi^2$ distribution with $\mathrm{dof}$ degrees of freedom.
For calibration, we record the empirical coverage of the central 68% and 95% credible intervals and the probability integral transform (PIT) rank of $\theta_{\rm true}$ within each mock's NUTS posterior draws, tested for uniformity on $[0, 1]$ with a two-sided Kolmogorov–Smirnov (KS) $p$-value ($p_{\rm KS}$).

| Parameter | Truth | Fiducial NUTS mean | $\bar{\sigma}_\theta$ | $\sigma_{\rm emp}$ | Fiducial NUTS bias ($\bar{\sigma}_\theta$) | Fiducial MAP bias ($\bar{\sigma}_\theta$) | Control 1: no mag NUTS bias ($\bar{\sigma}_\theta$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| $\Omega_m$ | 0.3150 | 0.3154 | 0.0134 | 0.0138 | $+0.029 \pm 0.129$ | $-0.087 \pm 0.130$ | $-1.094 \pm 0.129$ |
| $\sigma_8$ | 0.8110 | 0.8125 | 0.0200 | 0.0205 | $+0.072 \pm 0.128$ | $+0.176 \pm 0.129$ | $+0.940 \pm 0.129$ |
| $S_8$ (derived) | 0.8310 | 0.8318 | 0.0045 | 0.0062 | $+0.167 \pm 0.172$ | $+0.322 \pm 0.174$ | $-0.178 \pm 0.181$ |
| $A_{\rm IA}$ | 0.8000 | 0.7922 | 0.0936 | 0.0867 | $-0.083 \pm 0.116$ | $-0.027 \pm 0.115$ | $-1.413 \pm 0.114$ |
| $\eta_{\rm IA}$ | 1.0000 | 0.9431 | 0.7328 | 0.6131 | $-0.078 \pm 0.105$ | $-0.105 \pm 0.105$ | $-0.580 \pm 0.106$ |
| $b_1^{(1)}$ | 1.4000 | 1.4017 | 0.0433 | 0.0482 | $+0.040 \pm 0.139$ | $-0.067 \pm 0.140$ | $-0.616 \pm 0.140$ |
| $b_1^{(2)}$ | 1.7000 | 1.6987 | 0.0482 | 0.0502 | $-0.026 \pm 0.130$ | $-0.132 \pm 0.131$ | $-0.822 \pm 0.131$ |
| $b_1^{(3)}$ | 2.0000 | 1.9930 | 0.0571 | 0.0567 | $-0.123 \pm 0.124$ | $-0.226 \pm 0.125$ | $-0.758 \pm 0.126$ |

![Parameter recovery across 64 mocks for fiducial NUTS, fiducial MAP, and the no-magnification control](../figures/closure_recovery.png)

*Left: ensemble mean parameter bias across 64 independent mocks in units of single-mock posterior width for fiducial BlackJAX NUTS (teal circles), fiducial MAP + Laplace (open purple squares), and Control 1 omitting lens magnification (orange diamonds). Right: single-mock posterior means in the $(\Omega_m, S_8)$ plane showing the fiducial ensemble centred on the input truth (black star) and the no-magnification control shifted along the degeneracy to lower $\Omega_m$; Control 2 (uniform lens mask) hits $\bar{\chi}^2 / \mathrm{dof} = 19{,}889 / 183$ and pins $\Omega_m$ to the $0.15$ prior edge.*

All seven fitted parameters in the fiducial NUTS ensemble sit within $0.13\sigma$ of the input values and within $1.0$ standard error of zero, with mean best-fit $\bar{\chi}^2_{\rm MAP} = 176.8$ for $183$ degrees of freedom.
Both mis-specification controls fail unambiguously on the exact same 64 catalogues:

- **Control 1 (lens magnification omitted in `spectra`).** Setting `magnification_slope = None` removes the $(5s - 2)\kappa$ contribution from $gg$ and $gE$ (particularly the lens-behind-source cross-pairs). Across 64 NUTS fits ($\max \hat{R} = 1.006$, $\min \mathrm{ESS} = 741$, 21 divergences, $\bar{\chi}^2_{\rm MAP} = 201.3 / 183$, $\Delta\bar{\chi}^2 = +24.5$), the fit absorbs the missing positive cross-correlation by pulling $A_{\rm IA}$ down by $-1.41 \pm 0.11\sigma$ ($p_{\rm KS} = 6.9 \times 10^{-19}$), $\Omega_m$ down by $-1.09 \pm 0.13\sigma$ ($p_{\rm KS} = 3.4 \times 10^{-10}$), $\sigma_8$ up by $+0.94 \pm 0.13\sigma$, and all three galaxy biases down by $-0.62\sigma$ to $-0.82\sigma$.
- **Control 2 (uniform binary lens mask ignoring depth variation).** Measuring the same lens catalogues with the binary footprint mask `mask_bin` instead of the depth-weighted visibility $S_i(\hat{n})$ leaves the unmodelled depth modes in $C_\ell^{gg}$, inflating the lowest bandpower ($\ell_{\rm eff} = 42$) by 3.5×, 6.9×, and 12.5× in lens bins 1, 2, and 3. Every one of the 64 Laplace fits lands on the lower prior boundary $\Omega_m = 0.150$ with $\chi^2 = 16{,}450\text{–}23{,}335$ (mean $19{,}889 / 183$) and $S_8 = 0.604$ ($-54.8\sigma$).

## Posterior calibration and non-Gaussian covariance

| Parameter | Fiducial 68% CI | Fiducial 95% CI | Fiducial PIT $p_{\rm KS}$ | Control 1 (no mag) 68% CI | Control 1 PIT $p_{\rm KS}$ |
|---|---:|---:|---:|---:|---:|
| $\Omega_m$ | 64.1% | 95.3% | 0.63 | 45.3% | $3.4 \times 10^{-10}$ |
| $\sigma_8$ | 67.2% | 93.8% | 0.92 | 53.1% | $4.4 \times 10^{-8}$ |
| $S_8$ (derived) | 56.2% | 84.4% | 0.30 | 51.6% | 0.17 |
| $A_{\rm IA}$ | 70.3% | 100.0% | 0.75 | 35.9% | $6.9 \times 10^{-19}$ |
| $\eta_{\rm IA}$ | 79.7% | 100.0% | 0.51 | 62.5% | $5.6 \times 10^{-5}$ |
| $b_1^{(1)}$ | 60.9% | 93.8% | 0.57 | 54.7% | $1.2 \times 10^{-3}$ |
| $b_1^{(2)}$ | 64.1% | 95.3% | 0.54 | 56.2% | $2.6 \times 10^{-6}$ |
| $b_1^{(3)}$ | 67.2% | 92.2% | 0.69 | 59.4% | $1.0 \times 10^{-6}$ |

![PIT rank histograms and 68%/95% empirical credible-interval coverage across 64 mocks](../figures/closure_calibration.png)

*Top two rows: Simulation-Based Calibration PIT rank histograms for all seven fitted parameters and derived $S_8$ across 64 fiducial NUTS posteriors (shaded: 95% binomial bands around uniform counts). Bottom: 68% (teal circles) and 95% (purple squares) credible-interval coverage for fiducial NUTS against 1$\sigma$ binomial bands around 68.3% and 95.4%, plus the degraded 68% coverage of the no-magnification control (orange diamonds).*

All seven fitted parameters show flat PIT histograms ($p_{\rm KS} = 0.51\text{–}0.92$) and calibrated 68%/95% coverage (the 1$\sigma$ binomial scatter for $N = 64$ is $\pm 5.8\%$ at 68.3% and $\pm 2.6\%$ at 95.4%).
The one exception is derived $S_8$, whose empirical scatter across the 64 mocks ($\sigma_{\rm emp} = 0.00619$) is 1.38× wider than its mean Gaussian posterior width ($\bar{\sigma}_{S_8} = 0.00449$), giving 56.2% coverage at 68% and 84.4% at 95% (and a mild U-shape in its PIT histogram).
The single-mock data $\chi^2$ against fiducial theory shows the same signature: its mean is $188.7$ (expected $190.0$), while its standard deviation is $27.8$ against the Gaussian expectation $\sqrt{2 \times 190} = 19.5$ (1.43× wider).

This widening comes from the connected non-Gaussian trispectrum of the lognormal matter fields, which the Gaussian NaMaster covariance omits.
Evaluating the linearised Fisher sandwich covariance $P C_{\rm emp} P^T$ with $P = (J^T C_{\rm ana}^{-1} J)^{-1} J^T C_{\rm ana}^{-1}$ reproduces $\sigma_{\rm emp}(S_8) / \sigma_{\rm ana}(S_8) = 1.417$ (`results/closure/diagnostics.json`).
Replacing only the diagonal of $C_{\rm ana}$ with $C_{\rm emp}$ raises that ratio to $1.055$, and replacing all same-$\ell$ cross-bin blocks raises it to $1.075$, whereas replacing only the off-diagonal cross-$\ell$ entries of the $EE$ block raises it to $1.274$.
Across the $EE$ block, the empirical cross-$\ell$ correlations exceed the Gaussian prediction by $+0.027$ on average and by $+0.060$ for $\ell \ge 280$: too small to stand out in any single off-diagonal element against $1/\sqrt{64} = 0.125$ sampling noise, yet adding coherently in phase when the fit compresses all 100 shear bandpowers into the overall amplitude $S_8$.
Individual parameters along the wider $(\Omega_m, \sigma_8)$ degeneracy direction are governed by spectral shape rather than coherent high-$\ell$ amplitude and therefore remain calibrated ($\sigma_{\rm emp} / \bar{\sigma}_\theta = 1.02\text{–}1.03$ for $\Omega_m$ and $\sigma_8$).

## Scale cuts and reduced-shear drift

We justify the fiducial cuts ($\ell_{\max, g} = 380$ for $gg$ and $gE$; $\ell_{\max, E} = 1250$ for $EE$) by scanning each cut across all 64 mocks with L-BFGS-B MAP fits (`results/closure/scalecuts.json`).

![Parameter bias and reduced chi-squared versus clustering/GGL and cosmic-shear maximum multipole](../figures/closure_scalecuts.png)

*Left: ensemble MAP bias (top) and mean $\chi^2 / \mathrm{dof}$ (bottom) across 64 mocks as $\ell_{\max, g}$ varies from 140 to 1250 at fixed $\ell_{\max, E} = 1250$. Right: the same scan as $\ell_{\max, E}$ varies from 280 to the band limit 1536 at fixed $\ell_{\max, g} = 380$, overlaid with the deterministic Fisher $\Delta S_8$ shift predicted from four paired noiseless skies with and without reduced shear (dashed grey curve). Dotted verticals mark the fiducial cuts.*

- **Clustering and galaxy–galaxy lensing cut ($\ell_{\max, g} = 380$).** From $\ell_{\max, g} = 140$ to $700$, every parameter stays flat within $0.15\sigma$ of its fiducial value and $\bar{\chi}^2 / \mathrm{dof} = 0.966\text{–}0.970$. Above $\ell_{\max, g} = 700$ (comoving scales $k \gtrsim 0.4\ \mathrm{Mpc}^{-1}$ in the lowest lens bin, where linear bias and 60-Mpc shell projection meet nonlinear clustering), $A_{\rm IA}$ drifts to $-0.30 \pm 0.12\sigma$ and $b_1^{(1)}$ to $+0.25 \pm 0.17\sigma$ by $\ell_{\max, g} = 1250$. Cutting at $\ell_{\max, g} = 380$ keeps $k_{\max} \lesssim 0.35\ \mathrm{Mpc}^{-1}$ in all three lens bins while retaining 18 $gg$ and 72 $gE$ bandpowers.
- **Cosmic-shear cut ($\ell_{\max, E} = 1250$) and reduced shear.** As $\ell_{\max, E}$ increases from $520$ to $1250$, the MAP bias in $S_8$ climbs smoothly from $+0.04 \pm 0.14\sigma$ to $+0.32 \pm 0.17\sigma$, and then rises to $+0.48 \pm 0.18\sigma$ when the final buffer band ($1250 \le \ell \le 1536$, right against the band limit $\ell_{\max} = 1536$) is included. Two separate effects account for the climb:
  1. **Reduced shear in the mocks vs weak shear in `spectra`.** `catalog.paint_sources` applies exact reduced shear $g = \gamma / (1 - \kappa)$, whereas `spectra.WeakLensing` models first-order shear $\gamma$. Evaluating four paired noiseless skies on an oversampled Gauss–Legendre grid (`gl_oversample = 1.5`) with and without the $1/(1 - \kappa)$ factor shows a positive boost $\Delta C_\ell^{EE} / C_\ell^{EE}$ growing monotonically from $+0.25\%$–$0.27\%$ at $\ell_{\rm eff} = 450$ to $+0.48\%$–$0.60\%$ at $\ell_{\rm eff} = 1100$ and $+0.53\%$–$0.69\%$ at $\ell_{\rm eff} = 1393$ (`results/closure/diagnostics.json`). Propagating this exact $\Delta C_\ell^{EE}$ through the Fisher matrix predicts $\Delta S_8 = +0.09\sigma$ at $\ell_{\max, E} = 520$, $+0.17\sigma$ at $950$, $+0.21\sigma$ at $1250$, and $+0.24\sigma$ at $1536$, matching the observed fiducial NUTS shift ($+0.17 \pm 0.17\sigma$) at $\ell_{\max, E} = 1250$.
  2. **MAP banana projection and band-limit buffer.** At $\ell_{\max, E} = 1250$, the curved $(\Omega_m, \sigma_8)$ posterior shifts the MAP point $+0.15\sigma$ above the NUTS mean ($+0.32\sigma$ vs $+0.17\sigma$). Pushing into the final bandpower ($1250 \le \ell \le 1536$) adds excess power in the highest-redshift shear auto-spectra (source bin 4 reaches $1.0265 \pm 0.0063$ at $\ell_{\rm eff} = 1393$ against $1.0175 \pm 0.0053$ at $\ell_{\rm eff} = 1100$), justifying exclusion of the top buffer band below $\ell_{\max}$.

## Spectra, null tests and covariance

Across the 190 fiducial data points, the ensemble-mean mock spectrum agrees with continuous `spectra` theory convolved with NaMaster's bandpower windows to $\chi^2 = 186.7 / 190$ ($\mathrm{PTE} = 0.554$), with single-mock mean $\chi^2 = 188.7$.
The analytic Gaussian covariance computed with NaMaster (`NmtCovarianceWorkspace`, 55 unique mask quartets, `l_toeplitz = 350`, `l_exact = 150`, `dl_band = 150`, accounting for the effective shape noise $\sigma_{e,{\rm eff}}$ after $|e| \le 0.95$ clipping and mask weight factors $\langle w \rangle / \langle w^2 \rangle$) matches the 64-mock empirical diagonal standard deviations to median ratio `0.9983` (`gg` `1.029`, `gE` `0.975`, `EE` `1.017`).
The off-diagonal correlation matrix matches to RMS difference `0.1285`, right at the $1/\sqrt{64} = 0.1250$ sampling floor of a 64-mock covariance (with the small $+0.060$ coherent non-Gaussian $EE$ cross-$\ell$ offset analysed above).

![Ensemble spectra over theory, per-shell clipping ablation, covariance comparison, and uniform-mask excess](../figures/closure_covariance.png)

*Top left: ensemble-mean bandpowers divided by `spectra` theory for representative $gg$, $gE$, and $EE$ pairs (solid), compared with the 8-mock unprojected per-shell clipping ablation on lens bin 2 (orange dashed, $-25.0\%$). Top right: ratio of 64-mock empirical to NaMaster analytic Gaussian standard deviations across all 190 data points (shaded: $\pm 1/\sqrt{2(N-1)}$ sampling band). Bottom left: combined 190×190 correlation matrix (upper triangle: analytic Gaussian; lower triangle: 64-mock empirical). Bottom right: lens clustering $C_\ell^{gg}$ over theory with the depth-weighted mask (solid) versus the uniform binary mask of Control 2 (dashed, 3.5×–12.5× low-$\ell$ excess).*

Two B-mode null tests check spin-2 sign conventions and mask decoupling across all 64 mocks (`results/closure/covariance.json`):

- **$gB$ cross-spectra (72 data points, $\ell < 380$):** $\chi^2 = 91.8 / 72$ ($\mathrm{PTE} = 0.058$), consistent with zero.
- **$BB$ shear spectra (100 data points, $\ell < 1250$):** raw decoupled $BB$ gives $\chi^2 = 291.1 / 100$ ($\mathrm{PTE} = 1.5 \times 10^{-20}$) because the cut-sky mask couples unbinned large-scale E modes ($\ell < 30$, outside the lowest `NmtBin` edge) into the lowest $BB$ bandpowers. Subtracting NaMaster's exact bandpower-window leakage prediction (`bpw[3, :, 0, :] @ C_ell^{EE}`) removes the signal completely, yielding $\chi^2 = 105.0 / 100$ ($\mathrm{PTE} = 0.347$).

## Defects found and fixed in the package

Closing the full chain caught two genuine defects in `src/narcissus/`, both fixed on this branch with regression tests (`tests/test_theory.py`, `tests/test_galaxies.py`, 23/23 passing):

1. **Triangular shell broadening and thin-shell positive-definiteness (`theory.tophat_windows`).** With `theory.linear_windows` (overlapping triangular windows), 80–100 Mpc shells broaden Gaussian lens bins ($\sigma_z = 0.08\text{–}0.10$) and suppress $C_\ell^{gg}$ by 1.0%–1.5% relative to continuous `spectra`, while thinning `linear_windows` to 60 Mpc breaks positive-definiteness of the solved lognormal Gaussian spectra (`min_pd_fac = 0.8675`). Adding non-overlapping top-hat windows (`theory.tophat_windows`) at 60 Mpc (94 shells) preserves positive-definiteness (`min_pd_fac = 1.0000`) and matches continuous `spectra` to 0.07%–0.22% in $gg$, 0.01%–0.03% in $gE$, and 0.01%–0.13% in $EE$ (`results/closure/shell_discretization.json`).
2. **Per-shell linear-bias clipping on thin nonlinear shells (`clustering.project_shells`).** Calling `clustering.sample_galaxies` with linear bias $b_1 = 1.4\text{–}2.0$ directly on 60-Mpc lognormal shells at $\ell_{\max} = 1536$ evaluates $\max(1 + b_1 \delta_s, 0)$ shell by shell. Thin nonlinear shells have much larger pixel variance than the projected lens bin, clipping 22%–29% of pixels at zero and suppressing the realised clustering auto-spectrum by $-25.0\%$ (`0.750` of theory) and galaxy–galaxy lensing by $-13.7\%$ (`0.863` of theory) in an 8-mock paired ablation (`results/closure/covariance.json`). Adding `clustering.project_shells(fields, shells, z_nz, nz)`, which is differentiable with respect to both `fields` and `nz` and tested against finite differences, projects the shells onto the lens bin before sampling, reducing pixel clipping to $< 0.1\%$ and restoring the 8-mock ratios to `1.007` ($gg$) and `1.0005` ($gE$).

## Shared components and blind spots

Because both the mock generator and the theory predictor live in `narcissus`, several components are shared and therefore untested by this closure run:

| Component | Shared between mocks and `spectra`? | What this test cannot detect |
|---|---|---|
| Matter power spectrum $P(k, z)$ (`cloelib` HMcode-2020 + linear) | Yes | Errors in `cloelib` $P(k, z)$, baryonic feedback modelling, or massive-neutrino suppression (tested separately against CAMB and hydro sims in [neutrinos](neutrinos.md) and [`baryons`](../tools/baryons.md)). |
| Background distances $\chi(z)$ and $H(z)$ | Yes (`theory.comoving_distance`, `theory.hubble_e`) | Background cosmology bugs common to both paths. |
| Redshift distributions $n(z)$ | Yes (exact input `Z_GRID`, `nz_lens`, `nz_src`) | Photo-$z$ calibration bias, $n(z)$ uncertainty propagation, or spatially varying $n(z\,|\,\hat{n})$ (the depth map modulates overall lens/source counts, not bin redshift shapes). |
| Lens magnification slopes $s_i$ and lens/source visibilities $S_i(\hat{n})$ | Yes (fixed to true values in fiducial fit; perturbed in Controls 1 and 2) | Errors in estimating $s_i$ or survey masks from real data. |
| Non-Limber projection & radial integration | Independent (94 discrete top-hat shells + Born sums vs FKEM FFTLog in `spectra`) | Tested directly by this closure. |
| Discrete galaxy sampling, lensing deflection, magnification, shape painting, spin-2 sign conventions, pseudo-$C_\ell$ decoupling | Independent (`galaxies`, `catalog`, `alignments`, NaMaster vs `spectra` + bandpower windows) | Tested directly by this closure. |

This test also does not include source clustering, source magnification bias, redshift-space distortions (radial shell thickness is 60 Mpc), multi-plane post-Born ray tracing, nonlinear/tidal galaxy bias ($b_2, b_{s^2}$), TATT quadratic alignments, or image-level PSF/blending shear bias.
Those individual physical stages are validated on their own tool pages ([`sources`](../tools/sources.md), [`raytrace`](../tools/raytrace.md), [`clustering`](../tools/clustering.md), [`alignments`](../tools/alignments.md), [`transfer`](../tools/transfer.md)).

## Runtime, memory and hardware

All runs executed on Narval CPU compute nodes (dual-socket AMD EPYC 7532, 32 cores per socket; Python 3.12.4, JAX 0.12.1, `ducc0` 0.42.0, `pymaster` 3.0.1, `blackjax` 1.5, float64).

| Stage | Scope | CPUs | Mean wall time | Peak RSS |
|---|---|---:|---:|---:|
| Setup (`setup`) | Lognormal solve (94 shells, $\ell_{\max}=1536$): 310.4 s; 12 NaMaster workspaces: 205.3 s | 8 | 515.7 s (excl. 6-grid scan) | 16.5 GiB |
| Analytic covariance (`covariance`) | 55 covariance workspaces, 308×308 Gaussian matrix | 16 | 281.0 s | 9.9 GB (11.1 GiB Slurm) |
| One mock + NaMaster measurement (`mocks`, 56 pure mocks) | Fields 30.7 s, 7.85M lenses 60.2 s, 104.4M sources 28.7 s, NaMaster 6.2 s | 8 | 125.8 s | 23.0 GB median / 28.2 GB max |
| One MAP + Laplace fit (`fit --laplace-only`) | 190 data points, 7 parameters (post-JIT steady state) | 4 | 6.2 s | 2.2 GiB |
| One BlackJAX NUTS fit (`fit`, fiducial) | 2 chains × (120 warmup + 500 draws), MAP-Cholesky preconditioned | 4 | 656.7 s | 2.2 GiB |
| One BlackJAX NUTS fit (`fit`, Control 1 no-mag) | 2 chains × (120 warmup + 500 draws) | 4 | 580.9 s | 1.8 GiB |

## Reproduce

Run from the repository root on Narval with `pymaster` and `blackjax` on `PYTHONPATH` (`results/closure/*.json` and the four figures above are committed on this branch):

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=0:20:00 slurm/run.sh \
    python scripts/validate_closure_3x2pt.py setup
sbatch --account=<account> --cpus-per-task=16 --mem=32G --time=0:20:00 slurm/run.sh \
    python scripts/validate_closure_3x2pt.py covariance
# 64 mocks (16 array tasks x 4 mocks each), then 64 NUTS fits per mode:
sbatch --account=<account> --array=0-15 --cpus-per-task=8 --mem=48G --time=0:30:00 slurm/run.sh \
    bash -c 'python scripts/validate_closure_3x2pt.py mocks --start $((SLURM_ARRAY_TASK_ID*4)) --count 4'
sbatch --account=<account> --array=0-15 --cpus-per-task=4 --mem=16G --time=1:15:00 slurm/run.sh \
    bash -c 'python scripts/validate_closure_3x2pt.py fit --mode fiducial --start $((SLURM_ARRAY_TASK_ID*4)) --count 4'
sbatch --account=<account> --array=0-15 --cpus-per-task=4 --mem=16G --time=1:00:00 slurm/run.sh \
    bash -c 'python scripts/validate_closure_3x2pt.py fit --mode nomag --start $((SLURM_ARRAY_TASK_ID*4)) --count 4'
sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=0:15:00 slurm/run.sh \
    python scripts/validate_closure_3x2pt.py fit --mode badmask --start 0 --count 64 --laplace-only
sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=1:15:00 slurm/run.sh \
    python scripts/validate_closure_3x2pt.py scalecuts --n-mocks 64 --which g
sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=0:50:00 slurm/run.sh \
    python scripts/validate_closure_3x2pt.py scalecuts --n-mocks 64 --which e
sbatch --account=<account> --cpus-per-task=2 --mem=16G --time=0:10:00 slurm/run.sh \
    python scripts/validate_closure_3x2pt.py summarize --n-mocks 64
sbatch --account=<account> --cpus-per-task=2 --mem=4G --time=0:05:00 slurm/run.sh \
    python scripts/plot_closure_3x2pt.py
```
