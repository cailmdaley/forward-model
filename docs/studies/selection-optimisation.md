# Selection optimization through an emulated detector

You can optimize a weak-lensing sample selection by gradient descent through Narcissus's learned detection-and-measurement emulator, and the gains survive a hard-cut closure check against the held-out Dark Energy Survey Year 6 (DES Y6) Balrog injection catalog.
Under selection-dependent calibration priors anchored to DES Y6, raising the signal-to-noise threshold from 10 to 14.8 reduces the marginalized cosmic-shear error $\sigma(S_8)$ from $0.00895 \pm 0.00019$ to $0.00838 \pm 0.00008$ on the held-out Balrog oracle (−6.4%).
Replacing hard cuts with a smooth 9-parameter per-object weight $w(i, \mathrm{S/N}, T/T_{\mathrm{PSF}})$ further lowers $\sigma(S_8)$ to $0.00770 \pm 0.00008$ (−14.0% over DES Y6 fiducial cuts with uniform weights, and −6.3% over DES Y6's tabulated inverse-variance weights at $0.00822 \pm 0.00014$).
When you remove the selection dependence from the nuisance priors, the optimizer walks straight to the faint, low-S/N, small-size boundary of the training table and degrades the true $\sigma(S_8)$ back to $0.00897 \pm 0.00018$.

## Setup

We evaluate the fitted DES Y6 transfer emulator `des_y6_metadetect.npz` ([`transfer`](../tools/transfer.md)) through [`narcissus.observe.selection.selected_sample`](../tools/selection.md) and feed its outputs into a 15-parameter cosmic-shear Fisher forecast built with [`narcissus.cosmology.spectra.angular_cls`](../tools/spectra.md).

- **Emulator and exact expectations.** `des_y6_metadetect.npz` models detection probability, a 16-component full-covariance mixture density network (MDN) over 10 measured quantities (`dmag_{g,r,i,z}`, `log_flux_err_{g,r,i,z}`, `log_s2n`, `log_T_ratio`), spin-2 shapes, and per-object shear response $R_\gamma$.
  `selection.selected_sample` integrates cuts and smooth per-object weights over the 3D marginal MDN for $(i, \mathrm{S/N}, T/T_{\mathrm{PSF}})$ with Genz's Cholesky transform and Gauss–Legendre quadrature (`transfer.measurement_box_prob` and `transfer.measurement_expectation`), so every cut is exact in expectation without sigmoid edge-width bias.
  It computes magnification slope $\mathrm{d}\ln N / \mathrm{d}\kappa$ and shear selection response $R_{\mathrm{sel}}$ per tomographic bin by exact forward-mode Jacobian–vector products (`jax.jvp`), transforming both intrinsic ellipticity modulus $|e|$ and quadrupole size $T$ under weak-lensing shear without refitting the emulator.
- **Populations and true redshifts.** Because the DES Y6 Balrog injection table omits true redshifts, we match every injection by its deep-field object ID (`deep_y3.npz`) to public spectroscopic redshifts (`specz_matched.npz`, 18,457 objects) and, where spectra are absent, to COSMOS2020 `z_best` point redshifts (`cosmos2020_matched.npz`, 100,560 objects).
  We weight each row by $1 / N_{\mathrm{inj}}(\mathrm{id})$ to undo Balrog's bright-tier over-injection; this reproduces the unweighted tier-0 sky population to 0.001 mag in median $i$ and 0.0002 in detection fraction.
  We run every optimization on 60,000 redshift-matched rows from the training sky (`train.npz`), and we run oracle closure on all 1,400,293 redshift-matched rows from the disjoint 20% held-out sky (`test.npz`, 99 `nside = 16` HEALPix regions) joined to all four metadetect sheared arms (`1p`, `1m`, `2p`, `2m`).
  We assign every galaxy to DES Y6's four tomographic bins through the recovered DES Y6 $32\times 32$ wide self-organizing map (`wide_som_des_rec.npy`, 100% pure cell-to-bin map from `pchat_des_wR`), averaging 8 MDN draws per object for emulator bin probabilities and using the real measured fluxes on the Balrog oracle.
- **Fisher forecast.** We compute tomographic E-mode cosmic-shear spectra (`spectra.WeakLensing` with nonlinear-alignment intrinsic alignments and Takahashi 2012 Halofit from `theory.nonlinear_matter_power`) in 20 log-spaced multipole bins over $30 \le \ell \le 1500$ for DES Y6's 4,031 deg² footprint ($f_{\mathrm{sky}} = 0.09771$, parent density scaled so fiducial cuts match DES Y6's 9.624 arcmin⁻²).
  The Gaussian covariance uses shape noise $N_\ell^{(b)} = (\sigma_{e, b} / R_{\mathrm{tot}, b})^2 / (n_{\mathrm{eff}, b} \cdot [180 \times 60 / \pi]^2)$.
  We take the Jacobian with `jax.jacfwd` over 15 parameters: $(S_8, \Omega_m, h, n_s, \Omega_b, A_{\mathrm{IA}}, \eta_{\mathrm{IA}}, \Delta z_{1..4}, m_{1..4})$ at fiducial $(0.785, 0.30, 0.69, 0.965, 0.048, 0.5, 0.0, \mathbf{0}, \mathbf{0})$ with wide priors $\sigma_h = 0.05$, $\sigma_{n_s} = 0.05$, $\sigma_{\Omega_b} = 0.005$, $\sigma_{A_{\mathrm{IA}}} = 2.0$, and $\sigma_{\eta_{\mathrm{IA}}} = 3.0$.
- **Selection-dependent nuisance priors (hand-set).** Spectroscopic completeness in the COSMOS deep field falls from 33.1% at $21 \le i < 22$ to 12.3% at $22 \le i < 23$, 2.0% at $23 \le i < 24$, and 0.45% at $24 \le i < 25$.
  To model the calibration costs that a detector emulator omits, we set hand-set prior widths per tomographic bin $b$ from smooth sample-averaged measured properties:

  $$\sigma_{\Delta z, b} = \sqrt{0.008^2 + \left(0.010\,\left\langle \exp\!\left(\frac{i - 23.0}{0.75}\right)\right\rangle_b\right)^2}, \qquad \sigma_{m, b} = \sqrt{0.003^2 + \left(0.010\,\left\langle \frac{0.5}{T / T_{\mathrm{PSF}}}\right\rangle_b\right)^2 + \left(0.016\,\left\langle \frac{10}{\mathrm{S/N}}\right\rangle_b\right)^2}.$$

  At DES Y6 fiducial cuts, this gives $\sigma_{\Delta z} = [0.0109, 0.0121, 0.0127, 0.0227]$ and $\sigma_m = [0.0066, 0.0078, 0.0085, 0.0112]$, close to DES Y6's published calibration uncertainties ($[0.0121, 0.0088, 0.0089, 0.0246]$ and $[0.0058, 0.0066, 0.0059, 0.0122]$).
  Because these priors depend on sample-averaged measured quantities rather than scalar threshold values, they apply identically to global cuts, per-object weights, and the held-out Balrog oracle.

## Gradient check

We scan `mag_i_max`, `s2n_min`, and `T_ratio_min` around $(23.6\;\mathrm{mag}, 14.0, 0.75)$ on 20,000 training-sky objects and compare the smooth expectation and `jax.grad` slope against 32 independent hard-cut draws (hard Bernoulli detection and hard MDN measurement cuts with common random numbers).

![Gradient check against hard-cut sampled scans](../figures/selection_optimise_grad_check.png)
*Marginalized $\sigma(S_8)$ (top) and its derivative $\mathrm{d}\sigma(S_8)/\mathrm{d}\phi$ (bottom) from exact MDN expectations and `jax.grad` (teal lines) against 32-draw hard-cut samples and their central finite-difference slopes (orange points).*

The exact-expectation curves track the hard-cut means to 0.00001–0.00008 in $\sigma(S_8)$ (0.1%–0.5%).
The relative $L_2$ difference between `jax.grad` and the hard-cut central finite-difference slopes is 2.38% along `s2n_min`, 2.37% along `T_ratio_min`, and 8.24% along `mag_i_max`.
The larger `mag_i_max` residual sits at $i_{\max} = 22.8\text{–}23.0$ mag, where cutting into the 20,000-object subset leaves few bin-4 galaxies and individual high-weight objects introduce narrow ($0.03$ mag) spikes in the instantaneous derivative that the 0.40 mag central difference smooths over.

## Optimization path and failure mode

We optimize the three global cuts with L-BFGS-B inside the emulator's valid domain ($i_{\max} \in [21.5, 24.7]\;\mathrm{mag}$, $(\mathrm{S/N})_{\min} \in [10.02, 50.0]$, $(T/T_{\mathrm{PSF}})_{\min} \in [0.505, 2.50]$) from two distant starts: near DES Y6 fiducial $(24.5, 10.5, 0.52)$ and from a conservative bright start $(22.8, 22.0, 1.10)$.
We also optimize a 9-parameter quadratic log-weight $\ln w(u) = \sum_a \alpha_a u_a + \sum_{a \le b} \beta_{ab} u_a u_b$ (with $u = [i - 23, \log_{10}(\mathrm{S/N}/20), \log_{10}(T/T_{\mathrm{PSF}})]$, softly bounded by $6\tanh(\cdot/6)$) over the fiducial base cuts, and we run the global-cut optimization once with fixed priors held at the DES Y6 fiducial values.

![Optimization paths for global cuts, per-object weights, and the fixed-prior failure](../figures/selection_optimise_path.png)
*Honest marginalized $\sigma(S_8)$ along accepted L-BFGS-B steps (left) and the global-cut paths in $(i_{\max}, \mathrm{S/N}_{\min})$ (middle) and $(i_{\max}, (T/T_{\mathrm{PSF}})_{\min})$ (right). Both selection-dependent starts converge to $(\mathrm{S/N})_{\min} = 14.7\text{–}14.8$ and $(T/T_{\mathrm{PSF}})_{\min} = 0.505$; the fixed-prior run walks to the faint edge and degrades the honest $\sigma(S_8)$.*

Three behaviors emerge from the optimization paths:

- **Global cuts find a sharp interior S/N optimum and a redundant magnitude cut.** Both starts converge in 17 evaluations to the same objective ($\sigma(S_8) = 0.00857$ from fiducial, $0.00856$ from the bright start, against $0.00904$ at DES Y6 fiducial) and the same signal-to-noise cut: $(\mathrm{S/N})_{\min} = 14.78$ vs $14.72$.
  Raising $(\mathrm{S/N})_{\min}$ from 10 to 14.8 removes the noisy bin-4 tail, lifting bin-4 shear response from 0.67 to 0.76 and cutting $\sigma_{\Delta z, 4}$ from 0.024 to 0.016 while retaining 88%–91% of galaxies in bins 1–3.
  Once $(\mathrm{S/N})_{\min} \approx 14.8$ is active, almost no galaxies fainter than $i = 24.1$ survive, so the objective is flat between $i_{\max} = 24.14$ and $24.65$ mag.
- **Size cut sits on the lower boundary for a physical reason.** Both runs drive $(T/T_{\mathrm{PSF}})_{\min}$ to the lower bound 0.505, because $\mathrm{d}\sigma(S_8)/\mathrm{d}(T/T_{\mathrm{PSF}})_{\min} > 0$ everywhere above 0.5 (Figure 1).
  Cutting compact galaxies sacrifices high-redshift lensing leverage faster than a 0.5% PSF-size error budget repays.
  DES Y6's $T/T_{\mathrm{PSF}} > 0.5$ threshold already sits at the optimum under this PSF budget.
- **Per-object weights beat hard cuts and DES Y6 inverse-variance weights.** In 44 L-BFGS-B evaluations, the 9-parameter weight lowers the training-sky emulator objective to $\sigma(S_8) = 0.00786$ (−13.1% over fiducial uniform weights).
  The learned coefficients ($\alpha = [-0.307, +2.265, +0.709]$, $\beta_{\mathrm{diag}} = [-0.002, -1.820, -0.229]$) peak near $\mathrm{S/N} \approx 80$ and $T/T_{\mathrm{PSF}} \approx 3$: they downweight low-S/N and compact objects (like inverse-variance shear weights), suppress faint $i > 23$ galaxies that inflate $\sigma_{\Delta z}$, and taper ultra-bright $\mathrm{S/N} > 200$ low-redshift galaxies.
- **Fixed priors walk to the faint edge.** Starting from $(23.2, 18.0, 0.90)$, the fixed-prior optimizer converges in 13 evaluations to $(24.687\;\mathrm{mag}, 10.035, 0.505)$ — all three parameters on the faint, low-S/N, small-size boundary of the training table.
  Its honest $\sigma(S_8)$ improves to $0.00881$ at step 4 as it crosses $\mathrm{S/N} \approx 12\text{–}15$, then turns upward to $0.00903$ as it adds low-S/N faint galaxies without paying their calibration cost.

## Oracle closure on held-out Balrog

We apply every selection as an exact hard cut or weight to the 1,400,293 held-out Balrog injections in `test.npz` and compute uncertainties by 20-region delete-one sky jackknife combined in quadrature with paired-arm influence-function errors on $R_\gamma$, $R_{\mathrm{sel}}$, and $R_{\mathrm{total}}$.

| Selection | Emulator $\sigma(S_8)$ | Held-out Balrog $\sigma(S_8)$ | Emulator − Balrog | Gain vs DES fid. (uniform) | Gain vs DES fid. (`w_grid_20`) | Balrog $n_{\mathrm{eff, tot}}$ [arcmin⁻²] |
|---|---:|---:|---:|---:|---:|---:|
| DES Y6 fiducial (uniform) | 0.00901 | $0.00895 \pm 0.00019$ | $+0.00006$ (+0.7%) | baseline | — | $9.68 \pm 0.06$ |
| DES Y6 fiducial (`w_grid_20` inv-var) | — | $0.00822 \pm 0.00014$ | — | −8.2% | baseline | $8.75 \pm 0.06$ |
| Optimized global cuts | 0.00859 | $0.00838 \pm 0.00008$ | $+0.00021$ (+2.6%) | **−6.4%** | +1.9% | $7.94 \pm 0.05$ |
| Optimized per-object weight | 0.00791 | $0.00770 \pm 0.00008$ | $+0.00021$ (+2.7%) | **−14.0%** | **−6.3%** | $6.74 \pm 0.04$ |
| Fixed-prior failure | 0.00901 | $0.00897 \pm 0.00018$ | $+0.00004$ (+0.5%) | +0.2% | +9.1% | $9.67 \pm 0.06$ |

![Oracle closure against held-out Balrog across bins and selections](../figures/selection_optimise_closure.png)
*Per-bin effective density, mean redshift, shear and selection response ($R_{\mathrm{tot}}$ upper, $R_{\mathrm{sel}}$ lower), and marginalized $\sigma(S_8)$ on held-out Balrog (circles with error bars) against the emulator (crosses and diamonds).*

![Learned per-object weight surface and redshift distribution closure](../figures/selection_optimise_weights_nz.png)
*Left: learned per-object weight $\log_{10}(w / w_{\mathrm{med}})$ in $(\mathrm{S/N}, T/T_{\mathrm{PSF}})$ at $i = 23$. Right: per-bin redshift distributions $n(z)$ at the optimized global cuts on held-out Balrog (solid) and from the emulator (dashed).*

Per-bin diagnostics show what closed and what didn't:

- **Density, shape noise, and $n(z)$ close across all four bins.** Total $n_{\mathrm{eff}}$ agrees to −0.6% at fiducial, +0.5% at the optimized cuts (per-bin −0.9% to +3.2%), and −0.16% at the optimized weight (per-bin −0.8% to +0.3%).
  Shape noise $\sigma_e$ agrees to 0.0002–0.0026 on cuts and 0.0007–0.0062 on weights, tracking the real drop in $\sigma_e$ from 0.244 to 0.208 / 0.221 / 0.197 / 0.242 under the learned weight (driven by lower measurement noise and rounder bright, bulge-rich galaxies).
  Mean redshifts $\langle z \rangle$ agree within 0.008 in every bin across all selections (0.0004–0.0041 at the optimized weight), with total variation distance 1.3%–5.2% on full $n(z)$ including COSMOS large-scale-structure peaks.
- **Bin-4 shear response doesn't fully close, making the emulator conservative.** In bins 1–3, $R_\gamma$, $R_{\mathrm{sel}}$, and $R_{\mathrm{total}}$ agree within 0.000–0.019.
  In bin 4 ($i_{\mathrm{mean}} = 23.1\text{–}23.4$), the emulator under-predicts $R_\gamma$ by −0.026 to −0.041 (because `des_y6_metadetect.npz`'s response layer was trained on unweighted, bright-tier-dominated Balrog) and under-predicts $R_{\mathrm{sel}}$ at the optimized weight by −0.046 ($+0.041$ vs $+0.087 \pm 0.023$, because the zero-parameter geometric shear JVP omits noise-coupled shape–size covariance).
  The combined −0.064 to −0.073 shortfall in bin-4 $R_{\mathrm{total}}$ explains the $+0.00021$ (+2.6%–2.7%) conservative offset in the emulator's $\sigma(S_8)$ prediction.
- **Magnification slopes move with the selection.** Along the held-out sky, the emulator returns $\mathrm{d}\ln N / \mathrm{d}\kappa = [1.10, 1.51, 1.58, 2.59]$ at fiducial cuts, rising to $[1.11, 1.57, 1.76, 3.38]$ at the optimized cuts and $[0.93, 1.80, 2.36, 3.52]$ under the optimized weight.

## Limitations and assumptions

- **Hand-set prior model.** The gain over DES Y6's cuts and inverse-variance weights depends directly on our hand-set $\sigma_{\Delta z, b}$ and $\sigma_{m, b}$ formulas.
  Re-running with different calibration-error slopes moves the optimal $(\mathrm{S/N})_{\min}$ and weight shape; the demonstration shows that gradients find the optimum of any honest objective and that the emulator's predictions close against Balrog there.
- **Deep-field redshifts.** True redshifts come from public spectra and COSMOS2020 `z_best` in a single 1.4 deg² deep field, so the $n(z)$ curves retain COSMOS large-scale-structure spikes and omit photometric-redshift PDF tails.
- **Sheared-arm flux approximation in oracle closure.** The staged DES Y6 sheared arms (`fiducial_arm_{1p,1m,2p,2m}`) store `g`, `s2n`, and `T_ratio` without per-arm fluxes, so oracle closure evaluates the `mag_i` threshold and weight term using noshear `meas_mag_i` (falling back to true `mag_i` for the ~4% of arm detections absent from noshear) while applying `s2n` and `T_ratio` per arm.
- **Fixed tomographic bins and single emulator.** Wide-SOM bin probabilities are held fixed across cuts, and we didn't train a multi-region emulator ensemble to penalize emulator epistemic variance directly during optimization.
  Refitting `model.response` with $1/N_{\mathrm{inj}}$ weights and calibrating `fit_shear_selection` on the DES Y6 sheared arms would tighten bin-4 response closure.

## Reproduce these numbers

Run `validation/validate_selection_optimise.py` on Narval from the repository root (the fitted emulator, Balrog tables, and public DES Y6 catalogs live under `$SCRATCH`):

```bash
sbatch --account=def-waerbeke_cpu --cpus-per-task=16 --mem=64G --time=01:30:00 \
  --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \
  validation/slurm/run.sh python validation/validate_selection_optimise.py all
```

Numerical outputs are stored in `validation/results/selection_optimisation.json`, and toy-size shape and gradient tests run via `pytest --jaxtyping-packages=narcissus.observe,beartype.beartype tests/test_selection_optimise.py`.
