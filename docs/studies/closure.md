# End-to-end 3×2pt closure to cosmology

We generated 64 independent UNIONS-scale 3×2pt (galaxy clustering, galaxy–galaxy lensing, and cosmic shear) mock catalogs, measured them with an external pseudo-$C_\ell$ estimator, and fitted them with the `narcissus` differentiable theory.
The fits recover all seven parameters to within $0.13\sigma$ of their inputs (mean over mocks, in units of the single-mock posterior width), with calibrated 68% and 95% intervals.
The derived amplitude $S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$ is the exception: it scatters across mocks by 1.38 times its quoted posterior width, because the Gaussian covariance we use in the fit omits non-Gaussian correlations between shear multipoles.
Two deliberately mis-specified fits fail clearly.
Omitting lens magnification biases $A_{\rm IA}$ by $-1.41 \pm 0.11\sigma$ and $\Omega_m$ by $-1.09 \pm 0.13\sigma$.
Ignoring spatially varying depth in the lens mask drives $\Omega_m$ to the prior boundary on every mock.

## Setup

We kept the mocks and the theory as independent as possible.
To make each mock, we generate lognormal matter shells, Poisson-sample galaxies, apply per-galaxy Born lensing deflection and magnification, and apply depth-dependent selection and shape painting.
We then pass the sky coordinates and ellipticities to NaMaster 3.0.1, an external pseudo-$C_\ell$ code.
The inference code never calls the simulation tools.
It evaluates continuum spectra with `narcissus.cosmology.spectra.angular_cls` and convolves them with NaMaster's bandpower windows.

- **Survey.** A UNIONS-like northern footprint of 3,625.8 deg² at `nside = 1024` with 180 bright-star holes and a synthetic $r$-band depth map (rms 0.175 mag); flat $\Lambda$CDM with $S_8 = 0.8310$ and $\sum m_\nu = 0.06$ eV, HMCode2020 power spectra from `theory.make_cloelib_pk`.
- **Galaxies.** About 7.85 million lenses per mock in three bins (linear bias 1.4, 1.7, and 2.0, with magnification) and 104.4 million sources in four bins (8.0 arcmin$^{-2}$, $\sigma_e = 0.26$, nonlinear-alignment intrinsic shear with $A_{\rm IA} = 0.8$), drawn from ninety-four 60-Mpc shells to $z = 2.2$.
- **Data vector.** 3 lens auto-spectra, 12 galaxy–galaxy lensing spectra, and 10 cosmic-shear spectra, cut at $\ell < 380$ for clustering and galaxy–galaxy lensing and $\ell < 1250$ for shear: 190 bandpowers.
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

*Left: the fiducial fits (teal) scatter around zero bias, and the no-magnification control (orange) is biased by up to $1.41\sigma$. Right: per-mock posterior means in the $(\Omega_m, S_8)$ plane, with the fiducial ensemble centered on the truth and the control shifted along the degeneracy.*

The mean best-fit $\chi^2$ is 176.8 for 183 degrees of freedom, and the ensemble-mean spectrum agrees with theory to $\chi^2 = 186.7 / 190$.
The analytic covariance and the 64-mock empirical standard deviations agree to a median ratio of 0.9983.
The B-mode null tests pass ($gB$: $\chi^2 = 91.8 / 72$; $BB$ after subtracting NaMaster's predicted E-to-B leakage: $\chi^2 = 105.0 / 100$).

**Controls.** When we fit without lens magnification, $A_{\rm IA}$, $\Omega_m$, and the biases shift down and $\sigma_8$ shifts up to absorb the missing cross-correlation.
A Kolmogorov–Smirnov (KS) test of the rank of the truth within each posterior gives $p_{\rm KS} = 6.9 \times 10^{-19}$ for $A_{\rm IA}$.
Measuring the lenses with a uniform binary mask instead of the depth-weighted one inflates the lowest clustering bandpower by 3.5× to 12.5×.
Every fit then finds $\Omega_m = 0.150$, with mean $\chi^2 = 19{,}889 / 183$.

**$S_8$ calibration.** The empirical scatter of $S_8$ ($\sigma_{\rm emp} = 0.00619$) is 1.38 times its mean posterior width ($\bar{\sigma}_{S_8} = 0.00449$).
The connected trispectrum of the lognormal fields causes this excess.
In the shear block, cross-$\ell$ correlations exceed the Gaussian prediction by $+0.060$ for $\ell \ge 280$.
That excess is too small to see in any single element, but it adds coherently when the fit compresses 100 shear bandpowers into one amplitude.
Propagating the empirical covariance through the Fisher matrix reproduces the ratio (1.417).
$\Omega_m$ and $\sigma_8$ individually remain calibrated ($\sigma_{\rm emp} / \bar{\sigma}_\theta = 1.02$–1.03).

**Reduced shear.** The mean $S_8$ is $+0.17 \pm 0.17\sigma$ high.
That matches the $+0.21\sigma$ shift expected from the reduced shear $g = \gamma / (1 - \kappa)$, which the mocks apply and the theory omits.

## What it means for a user

- The forward model and the differentiable theory are consistent for 3×2pt at UNIONS scale, including magnification, depth-dependent selection, and intrinsic alignments.
- For a real survey, the $S_8$ error from a Gaussian covariance is too small by a similar factor.
  Use a covariance that includes non-Gaussian shear correlations.
- Build lens shells with `theory.tophat_windows`, and project them onto each lens bin with `clustering.project_shells` before you apply bias.
  If you apply $\max(1 + b\delta, 0)$ shell by shell on thin shells, you clip 22%–29% of pixels and suppress $C_\ell^{gg}$ by 25%.
- We didn't test what the mocks and theory share: the matter power spectrum, background distances, the $n(z)$, and the magnification slopes.
  The mocks also leave out source clustering, redshift-space distortions, post-Born ray tracing, nonlinear bias, and image-level shear bias; we check each of these on its own tool page.

`validation/validate_closure_3x2pt.py` produces these numbers.
