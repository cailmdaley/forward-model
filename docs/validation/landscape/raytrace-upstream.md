# Upstream candidates found while benchmarking full-sky lensing codes

Nothing here has been reported upstream. Each item says what was run, what was seen, and the evidence.
All runs use the first 16 matter shells of Takahashi et al. (2017) realisation r000 averaged to `nside` 2048, a source plane at 2400 Mpc/h ($z = 1.033$), on Narval with 32 threads (`scripts/bench_raytrace.py`).

## Dorian (`dorian-raytrace-mpi` 0.2.1 and `dorian-astro` 1.0.0, `dorian/raytracing.py`)

1. **East-west deflections are scaled by $\sin\theta$.**
   The ray positions are updated in coordinates, `beta[0][i] = (1 - fac1) * beta[0][i] + fac1 * beta[1][i] - fac2 * alpha[i]`, where `beta = (theta, phi)` and `alpha` holds the physical components $(\alpha_\theta, \alpha_\phi)$ returned by the spin-1 synthesis.
   The azimuthal update needs $\alpha_\phi / \sin\theta$; without it the east-west displacement shrinks by $\sin\theta$ and vanishes at the poles.
   Evidence: band-limited to $\ell < 2000$, the rms difference between Dorian and narcissus convergence is 0.66% of the convergence rms at the equator ($\theta \in [1.2, 1.94]$) and 7.1–7.6% within 6° of the poles, while the narcissus ray-traced-minus-Born difference is latitude-independent (11.6–13.4%) and Dorian's falls from 12.5% at the equator to 8.3% at the poles, as it would if deflections were damped there.
2. **Rays crossing the $\phi = 0$ meridian are scrambled.**
   `beta[1][1] %= 2 * np.pi` wraps only the current plane; the previous plane keeps its unwrapped value, so the three-plane combination mixes $\phi \approx 2\pi$ with $\phi \approx 0$ and sends the ray to an unrelated longitude.
   Evidence: within 2 arcmin of $\phi = 0$, 5.0% of pixels differ from narcissus by more than one standard deviation of $\kappa$ (0.45% by more than three), against $3.7 \times 10^{-5}$ (and none beyond three) elsewhere.
3. **`interp="nufft"` fails with `ducc0` ≥ 0.42.**
   `get_val_nufft` calls `ducc0.sht.synthesis_general` without `epsilon`, which `ducc0` 0.42 requires (`TypeError: synthesis_general(): incompatible function arguments`).
   The benchmark passes `epsilon=1e-6`.

## BornRaytrace (`bornraytrace/lensing.py`, git HEAD December 2026)

- `from scipy.integrate import trapz, simps` fails with SciPy ≥ 1.14, where both were removed (`trapezoid`, `simpson` replace them). The benchmark aliases them.

## Takahashi et al. (2017) full-sky suite (data, not code)

- **The published convergence maps match a Born sum of the published shells more closely than ray tracing through those shells can.**
  For the `zs16` source plane ($z = 1.033$) at `nside` 2048, the Born sum with plane-centre weights differs from the published convergence by residual power $C_\ell^{\Delta\kappa}/C_\ell^{\kappa} = 4 \times 10^{-5}$ to $8 \times 10^{-5}$ for $\ell \in [100, 3000)$.
  Rays deflected by the published shells (rms deflection 1.03 arcmin at this source) sample each plane away from the undeflected direction, and two independent ray tracers through the same shells differ from the published map by $5.3 \times 10^{-3}$, $3.4 \times 10^{-2}$, $9.7 \times 10^{-2}$ (`narcissus`) and $4.3 \times 10^{-3}$, $2.8 \times 10^{-2}$, $7.8 \times 10^{-2}$ (Dorian, its deflections damped towards the poles) in $\ell \in [100, 1000)$, $[1000, 2000)$, $[2000, 3000)$, while their convergence power agrees with the published map to $2 \times 10^{-4}$.
  Propagating the distortion matrix but evaluating every plane along the undeflected direction reproduces the published map to residual power $1.3 \times 10^{-6}$, $5 \times 10^{-6}$, $1.3 \times 10^{-5}$ at `nside` 2048, and at `nside` 4096 to $2 \times 10^{-8}$ for $\ell < 1000$, which is a uniform $1.2 \times 10^{-4}$ amplitude offset; the rotation maps then cross-correlate above 0.997 to $\ell = 6000$.
  So the public pair (shells, lensing maps) contains lens-lens coupling but not the Born correction: either the maps were made that way or the shells were stored after remapping to the ray positions.
  Power spectra are unaffected at the $10^{-4}$ level, which is why the suite's own power-spectrum checks would not reveal it.
- **The published shear B modes are not lensing B modes.** At leading order the shear B-mode spectrum equals the rotation spectrum. The published B-mode power exceeds the published rotation power by 3 to 16 times (rising with $\ell$, sources at $z = 0.5$ and $1.0$), and it is uncorrelated (cross-correlation coefficient below 0.04 in magnitude) with the B modes of lens-lens-only ray tracing through the published shells, which reproduces the published rotation. We infer that the excess is numerical, from the shear computation rather than from lensing; Takahashi et al. (2017, Appendix C) already note the excess and attribute it to numerical E-to-B leakage, stronger at `nside` 4096 than 8192. This is known, not new. Full ray tracing gives $C_\ell^{BB} / C_\ell^{\omega\omega} = 0.997$–$1.000$.
- The published shear has the opposite sign to the HEALPix spin-2 Kaiser-Squires convention used by GLASS and healpy (correlation coefficient −0.98 between the published $\gamma_{1,2}$ and `narcissus` ray-traced $\gamma_{1,2}$ for `zs4`); the published rotation $\omega$ has the sign of Eq. (1) of the paper.
