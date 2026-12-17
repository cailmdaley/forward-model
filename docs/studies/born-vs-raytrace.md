# Born approximation against ray tracing

For two-point statistics the Born approximation is enough: through particle-mesh lightcone shells, Born and full ray tracing agree on the convergence power to $7 \times 10^{-4}$ or better for $\ell \le 3000$ and source redshifts 1 and 2, a shift worth $\Delta\chi^2 \le 0.007$ for one Stage-IV tomographic bin.
The Born errors show up in higher-order statistics instead: on 2-arcmin maps of sources at $z = 2$ with Stage-IV shape noise, the Born skewness is high by 1.9 to 2.7 standard deviations and the convergence PDF moves by $\Delta\chi^2 = $ 6 to 11.
A larger error than either is painting galaxies with the shear of their true positions after moving them to where they are seen: $\Delta\chi^2 = $ 10 to 15 for one bin at $z = 2$.

## Setup

The Born sum in [`lensing`](../tools/lensing.md) adds up matter shells along straight lines of sight; [`raytrace`](../tools/raytrace.md) follows the deflected rays through the same shells.

- **Particle-mesh shells.** `narcissus.fields.nbody.pm_shells`: $512^3$ particles in a 1000 $h^{-1}$Mpc box tiled around the observer, 25 shells of 150 $h^{-1}$Mpc to $z = 2.05$ at `nside` 2048, in the Takahashi cosmology ($\Omega_m = 0.279$, $h = 0.7$, $\sigma_8 = 0.82$, $n_s = 0.97$); two seeds.
  The particle spacing removes power above $\ell \approx 1000$ (about 9% at $\ell = 1000$; see [`nbody`](../tools/nbody.md)), so small-scale effects are underestimated here.
- **Lognormal shells** from [`lognormal`](../tools/lognormal.md) on the same edges: realistic power to small scales, lognormal non-Gaussianity.
- **Born** places each shell's matter on its central plane, as the ray tracer does (`lensing.born_weights(..., quadrature=False)`), so the comparison isolates the Born approximation from the shell-thickness effect.
- **Stage-IV errors.** One tomographic bin of a Euclid-like survey: $f_{\rm sky} = 0.36$, $n_{\rm eff} = 3$ arcmin$^{-2}$, $\sigma_e = 0.26$ per component.
  Power-spectrum shifts use Gaussian errors to $\ell = 3000$; one-point statistics (the PDF, skewness and peak counts after Gaussian smoothing) use the scatter between 192 equal-area sky patches scaled to $f_{\rm sky}$.

## Results

| Shells | $z_s$ | Born / traced power, $\ell \le 3000$ | $\Delta\chi^2$ power | Skewness shift | PDF $\Delta\chi^2$ | Painting mismatch $\Delta\chi^2$ |
|---|---:|---:|---:|---:|---:|---:|
| PM, seed 100 | 1.03 | within $7.1 \times 10^{-4}$ | 0.002 | $+0.44\sigma$ | 2.6 | 2.7 |
| PM, seed 101 | 1.03 | within $3.9 \times 10^{-4}$ | 0.001 | $+0.42\sigma$ | 3.3 | 2.7 |
| lognormal | 1.03 | within $3.4 \times 10^{-4}$ | 0.001 | $+0.69\sigma$ | 1.4 | 2.5 |
| PM, seed 100 | 2.05 | within $4.6 \times 10^{-4}$ | 0.005 | $+2.12\sigma$ | 6.4 | 14.7 |
| PM, seed 101 | 2.05 | within $5.3 \times 10^{-4}$ | 0.002 | $+1.91\sigma$ | 6.2 | 14.7 |
| lognormal | 2.05 | within $6.0 \times 10^{-4}$ | 0.007 | $+2.68\sigma$ | 11.3 | 9.8 |

*All $\Delta\chi^2$ are for one Stage-IV bin; skewness and PDF are on 2-arcmin maps with shape noise, the skewness shift being Born minus ray traced in Stage-IV standard deviations. The painting mismatch paints the Born shear of each galaxy's true position at its observed position.*

![Born against ray tracing through particle-mesh shells](../figures/raytrace_trueframe.png)

*Left: Born over ray-traced convergence power for sources at $z = 1.03$ and 2.05, within $7.1 \times 10^{-4}$ for $\ell \le 3000$. Middle: PDF and peak-count differences at $z = 2.05$ per bin, in Stage-IV standard deviations. Right: painting the true-position shear at observed positions raises the shear E-mode power by 1–2% at $\ell \approx 1000$–3000.*

Born overestimates the skewness, and the bias grows with source redshift and shrinks with smoothing and noise: with 5-arcmin smoothing at $z_s = 2.05$ it falls to $+1.2\sigma$ to $+1.4\sigma$, and without noise at 2 arcmin it rises to $+3.49\sigma$ to $+4.84\sigma$.

Positions and the field painted at them must refer to the same point.
[`clustering`](../tools/clustering.md) draws sources at their true positions; Born shear evaluated where each galaxy is placed reproduces the ray-traced shear power ($\Delta\chi^2 \le 0.002$ and $\le 0.007$ per bin at $z = 1$ and 2).
Painting the shear of the true position and then moving the galaxy to where it is seen raises the E-mode power by up to 0.6% at $\ell < 100$ and 1–2% at $\ell \approx 1000$–3000.

## The Takahashi shells are in the image frame

The Takahashi et al. (2017) full-sky suite is the public reference with both density shells and ray-traced maps.
Its shells turn out to be stored in the image frame: each holds the density the observed rays met, not the density at true positions.
Propagating the distortion matrix through them along undeflected rays (`raytrace(..., deflect_rays=False)`) reproduces the published GRayTrix convergence to $2 \times 10^{-8}$ ($\ell < 1000$) to $7 \times 10^{-6}$ ($\ell = 6000$) for sources from $z = 0.21$ to 2.05, which validates the ray tracer's distortion-matrix propagation against GRayTrix.
Ray tracing or painting galaxies through them as if they were true-frame density applies lensing twice, which is why the numbers above use true-frame shells.
The suite's halo catalogue confirms the frame: for the 20,000 most massive haloes on plane 16, the mean shell $1 + \delta$ is 6.99 at their image positions and 4.55 at their true positions.

On these shells, Born and full tracing still agree to $7.2 \times 10^{-4}$ in convergence power for $\ell \le 6000$, and for a Euclid-like ten-bin tomographic vector the shift is $\Delta\chi^2 = 0.054$ to $\ell = 5000$.
For CMB lensing, tracing the shells to $z = 7.1$ changes the convergence power by less than $2.4 \times 10^{-3}$ for $\ell \le 3000$, in line with the $\lesssim 0.2\%$ Pratten & Lewis (2016) predict.

## What it means for a user

- **Two-point statistics:** the Born sum is accurate to $\Delta\chi^2 \le 0.007$ per Stage-IV bin and about 0.05 for a Euclid-like ten-bin vector; it stays the default.
- **Higher-order statistics** (PDF, skewness, peaks) of sources at $z \gtrsim 1.5$ on arcminute scales differ from ray tracing by one to a few Stage-IV standard deviations: use `raytrace`.
- **Source positions:** deflection changes nothing measurable if fields and positions refer to the same point, and a great deal if they do not; `catalog.paint_sources` documents this.
- **Reference simulations:** know which frame the shells are in before ray tracing or painting through them, and compare thin-plane simulations with `quadrature=False`.
  Thin-plane simulations with 150 $h^{-1}$Mpc shells need the shell-thickness correction before Euclid-precision comparisons: against the default 16-node Born weights the Euclid-like vector shifts by $\Delta\chi^2 = 10.07$ to $\ell = 5000$.

Numbers from `scripts/validate_raytrace.py`; the Takahashi realisations are public at `http://cosmo.phys.hirosaki-u.ac.jp/takahasi/allsky_raytracing/`.
