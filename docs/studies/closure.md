# End-to-end 3×2pt closure to cosmology

Across 64 independent UNIONS-scale 3×2pt mock catalogues, measured with an external pseudo-$C_\ell$ estimator and fitted with the package's differentiable theory, every one of the seven fitted parameters comes back within $0.13\sigma$ of its input (mean over mocks, in units of the single-mock posterior width) with calibrated 68% and 95% intervals.
The derived amplitude $S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$ is the exception: its scatter across mocks is 1.38 times the quoted posterior width, because the Gaussian covariance used in the fit omits non-Gaussian correlations between shear multipoles.
Two deliberate mis-specifications fail cleanly: omitting lens magnification biases $A_{\rm IA}$ by $-1.41 \pm 0.11\sigma$ and $\Omega_m$ by $-1.09 \pm 0.13\sigma$, and ignoring spatially varying depth in the lens mask pins $\Omega_m$ to the prior boundary on every mock.

## Setup

The mocks and the theory share as little as possible.
Each mock runs through lognormal matter shells, Poisson galaxy sampling, per-galaxy Born lensing deflection and magnification, depth-dependent selection and shape painting, and hands sky coordinates and ellipticities to NaMaster 3.0.1, an external pseudo-$C_\ell$ code.
Inference never calls the simulation tools: it evaluates continuum spectra with `narcissus.cosmology.spectra.angular_cls`, convolved with NaMaster's bandpower windows.

- **Survey.** A UNIONS-like northern footprint of 3,625.8 deg² at `nside = 1024` with 180 bright-star holes and a synthetic $r$-band depth map (rms 0.175 mag); flat $\Lambda$CDM with $S_8 = 0.8310$ and $\sum m_\nu = 0.06$ eV, HMCode2020 power spectra from `theory.make_cloelib_pk`.
- **Galaxies.** About 7.85 million lenses per mock in three bins (linear bias 1.4, 1.7, 2.0, with magnification) and 104.4 million sources in four bins (8.0 arcmin$^{-2}$, $\sigma_e = 0.26$, nonlinear-alignment intrinsic shear with $A_{\rm IA} = 0.8$), drawn from ninety-four 60-Mpc shells to $z = 2.2$.
- **Data vector.** 3 lens auto-spectra, 12 galaxy–galaxy lensing and 10 cosmic-shear spectra, cut at $\ell < 380$ for clustering and galaxy–galaxy lensing and $\ell < 1250$ for shear: 190 bandpowers.
- **Inference.** Seven parameters $(\Omega_m, \sigma_8, A_{\rm IA}, \eta_{\rm IA}, b_1^{(1,2,3)})$ under wide flat priors, a Gaussian likelihood with NaMaster's analytic covariance, and BlackJAX NUTS (Hamiltonian Monte Carlo) preconditioned at the maximum a posteriori (MAP) point; one NUTS fit takes 657 s on 4 CPU cores.

## Results

| Parameter | Truth | NUTS bias ($\bar{\sigma}_\theta$) | 68% coverage | 95% coverage | No-magnification bias ($\bar{\sigma}_\theta$) |
|---|---:|---:|---:|---:|---:|
| $\Omega_m$ | 0.3150 | $+0.029 \pm 0.129$ | 64.1% | 95.3% | $-1.094 \pm 0.129$ |
| $\sigma_8$ | 0.8110 | $+0.072 \pm 0.128$ | 67.2% | 93.8% | $+0.940 \pm 0.129$ |
| $S_8$ (derived) | 0.8310 | $+0.167 \pm 0.172$ | 56.2% | 84.4% | $-0.178 \pm 0.181$ |
| $A_{\rm IA}$ | 0.8000 | $-0.083 \pm 0.116$ | 70.3% | 100.0% | $-1.413 \pm 0.114$ |
| $\eta_{\rm IA}$ | 1.0000 | $-0.078 \pm 0.105$ | 79.7% | 100.0% | $-0.580 \pm 0.106$ |
| $b_1^{(1)}$ | 1.4000 | $+0.040 \pm 0.139$ | 60.9% | 93.8% | $-0.616 \pm 0.140$ |
| $b_1^{(2)}$ | 1.7000 | $-0.026 \pm 0.130$ | 64.1% | 95.3% | $-0.822 \pm 0.131$ |
| $b_1^{(3)}$ | 2.0000 | $-0.123 \pm 0.124$ | 67.2% | 92.2% | $-0.758 \pm 0.126$ |

*Bias is the mean over 64 mocks of the posterior mean minus truth, in units of the mean posterior standard deviation, with its standard error. The binomial scatter of coverage for 64 mocks is $\pm 5.8\%$ at 68.3% and $\pm 2.6\%$ at 95.4%.*

![Parameter recovery across 64 mocks for fiducial NUTS, fiducial MAP, and the no-magnification control](../figures/closure_recovery.png)

*Left: the fiducial fits (teal) scatter around zero bias while the no-magnification control (orange) is pulled off by up to $1.41\sigma$. Right: per-mock posterior means in the $(\Omega_m, S_8)$ plane, the fiducial ensemble centred on the truth and the control shifted along the degeneracy.*

The mean best-fit $\chi^2$ is 176.8 for 183 degrees of freedom, and the ensemble-mean spectrum agrees with theory to $\chi^2 = 186.7 / 190$.
The analytic covariance matches the 64-mock empirical standard deviations to a median ratio of 0.9983, and B-mode null tests pass ($gB$: $\chi^2 = 91.8 / 72$; $BB$ after subtracting NaMaster's predicted E-to-B leakage: $\chi^2 = 105.0 / 100$).

**Controls.** Fitting without lens magnification, the fit absorbs the missing cross-correlation by pulling $A_{\rm IA}$, $\Omega_m$ and the biases down and $\sigma_8$ up (a Kolmogorov–Smirnov test of the rank of the truth within each posterior gives $p_{\rm KS} = 6.9 \times 10^{-19}$ for $A_{\rm IA}$).
Measuring the lenses with a uniform binary mask instead of the depth-weighted one inflates the lowest clustering bandpower by 3.5× to 12.5×, and every fit lands at $\Omega_m = 0.150$ with mean $\chi^2 = 19{,}889 / 183$.

**$S_8$ calibration.** The empirical scatter of $S_8$ ($\sigma_{\rm emp} = 0.00619$) is 1.38 times its mean posterior width ($\bar{\sigma}_{S_8} = 0.00449$).
The cause is the connected trispectrum of the lognormal fields: cross-$\ell$ correlations in the shear block exceed the Gaussian prediction by $+0.060$ for $\ell \ge 280$, too small to see in any single element but adding coherently when 100 shear bandpowers are compressed into one amplitude.
Propagating the empirical covariance through the Fisher matrix reproduces the ratio (1.417); $\Omega_m$ and $\sigma_8$ individually stay calibrated ($\sigma_{\rm emp} / \bar{\sigma}_\theta = 1.02$–1.03).

**Reduced shear.** The mean $S_8$ sits $+0.17 \pm 0.17\sigma$ high, which matches the $+0.21\sigma$ predicted from the reduced shear $g = \gamma / (1 - \kappa)$ the mocks apply and the theory leaves out.

## What it means for a user

- The forward model and the differentiable theory are consistent for 3×2pt at UNIONS scale, including magnification, depth-dependent selection and intrinsic alignments.
- A Gaussian covariance understates the $S_8$ error of a real survey by a similar factor; use a covariance that carries non-Gaussian shear correlations.
- Build lens shells with `theory.tophat_windows` and project them onto each lens bin with `clustering.project_shells` before applying bias: applying $\max(1 + b\delta, 0)$ shell by shell on thin shells clips 22%–29% of pixels and suppresses $C_\ell^{gg}$ by 25%.
- Not tested, because the mocks and theory share them: the matter power spectrum, background distances, the $n(z)$ and magnification slopes.
  Also absent: source clustering, redshift-space distortions, post-Born ray tracing, nonlinear bias and image-level shear bias, each checked on its own tool page.

Numbers from `scripts/validate_closure_3x2pt.py`.
