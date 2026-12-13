# Upstream candidates found while benchmarking full-sky lensing codes

Nothing here has been reported upstream. Each item says what was run, what was seen, and the evidence.
All runs use the first 16 matter shells of Takahashi et al. (2017) realisation r000 averaged to `nside` 2048, a source plane at 2400 Mpc/h ($z = 1.033$), on Narval with 32 threads (`scripts/bench_raytrace.py`).

## Dorian (`dorian-raytrace-mpi` 0.2.1 and `dorian-astro` 1.0.0, `dorian/raytracing.py`)

1. **East-west deflections are scaled by $\sin\theta$.**
   The ray positions are updated in coordinates, `beta[0][i] = (1 - fac1) * beta[0][i] + fac1 * beta[1][i] - fac2 * alpha[i]`, where `beta = (theta, phi)` and `alpha` holds the physical components $(\alpha_\theta, \alpha_\phi)$ returned by the spin-1 synthesis.
   The azimuthal update needs $\alpha_\phi / \sin\theta$; without it the east-west displacement shrinks by $\sin\theta$ and vanishes at the poles.
   Evidence: band-limited to $\ell < 2000$, the rms difference between Dorian and narcissus convergence is 0.66% of the convergence rms at the equator ($\theta \in [1.2, 1.94]$) and 7.1–7.6% within 6° of the poles, while the narcissus ray-traced-minus-Born difference is latitude-independent (11.6–13.4%) and Dorian's falls from 12.5% at the equator to 8.3% at the poles, as it would if deflections were damped there.
2. **Rays crossing the $\phi = 0$ meridian are corrupted.**
   Each plane's longitude is wrapped into $[0, 2\pi)$ separately (`beta[1][1] %= 2 * np.pi`), so for a ray that crosses $\phi = 0$ between planes the three-plane extrapolation `(1 - fac1) * beta[0] + fac1 * beta[1]` combines longitudes on either side of the cut and puts the ray off by $(\mathrm{fac1} - 1)\,2\pi$.
   Evidence: within 2 arcmin of $\phi = 0$, 5.0% of pixels differ from narcissus by more than one standard deviation of $\kappa$ (0.45% by more than three), against $3.7 \times 10^{-5}$ (and none beyond three) elsewhere.
3. **`interp="nufft"` fails with `ducc0` ≥ 0.42.**
   `get_val_nufft` calls `ducc0.sht.synthesis_general` without `epsilon`, which `ducc0` 0.42 requires (`TypeError: synthesis_general(): incompatible function arguments`).
   The benchmark passes `epsilon=1e-6`.

## BornRaytrace (`bornraytrace/lensing.py`, git HEAD December 2026)

- `from scipy.integrate import trapz, simps` fails with SciPy ≥ 1.14, where both were removed (`trapezoid`, `simpson` replace them). The benchmark aliases them.

## Takahashi et al. (2017) full-sky suite (data, not code)

- **The public density shells are in the image frame, which the data page does not say.** Each shell holds the density where each image-pixel ray crossed it, not the density at the true positions. Evaluating every plane along the undeflected direction while propagating the distortion matrix through the public shells reproduces the public convergence maps to residual power $2 \times 10^{-8}$; deflecting the rays through them (`narcissus` or Dorian) does not. An independent check on the suite's halo catalogue settles the cause: for the 20,000 most massive haloes on plane 16, the mean shell $1 + \delta$ is 6.99 at their image positions and 4.55 at their true positions (random-offset controls 4.09 and 4.24), and the catalogue's image-minus-true offsets grow with distance as ray deflections do (0.59, 0.73, 1.09 arcmin rms on planes 5, 9, 16). Anyone ray-tracing or painting galaxies through these shells as if they were true-frame density applies lensing twice.
- **Shear sign convention.** The published shear has the opposite sign to GLASS's convention: flip $\gamma_1, \gamma_2$. It is Eq. (1) of the paper in the $(e_\theta, e_\phi)$ basis, a convention rather than an error.
- **Excess shear B-mode power**, 3 to 16 times the rotation power at $z = 0.5$ and 1.0 where leading order predicts equality, which Takahashi et al. (2017, Appendix C) attribute to numerical E-to-B leakage.
