# Born approximation against ray tracing

For two-point statistics, the Born approximation is enough.
Through particle-mesh (PM) lightcone shells, Born and full ray tracing agree on the convergence power to $7 \times 10^{-4}$ or better for $\ell \le 3000$ and source redshifts 1 and 2.
That difference is worth $\Delta\chi^2 \le 0.007$ for one Stage-IV tomographic bin.
The Born errors appear in higher-order statistics instead.
On 2-arcmin maps of sources at $z = 2$ with Stage-IV shape noise, the Born skewness is high by 1.9 to 2.7 standard deviations, and the convergence probability distribution function (PDF) shifts by $\Delta\chi^2 = $ 6 to 11.
Painting galaxies with the shear of their true positions after moving them to where they're seen causes a larger error than either: $\Delta\chi^2 = $ 10 to 15 for one bin at $z = 2$.

## Setup

The Born sum in [`lensing`](../tools/lensing.md) adds up matter shells along straight lines of sight.
[`raytrace`](../tools/raytrace.md) follows the deflected rays through the same shells.

- **Particle-mesh shells.** `narcissus.fields.nbody.pm_shells`: $512^3$ particles in a 1000 $h^{-1}$Mpc box tiled around the observer, 25 shells of 150 $h^{-1}$Mpc to $z = 2.05$ at `nside` 2048, in the Takahashi cosmology ($\Omega_m = 0.279$, $h = 0.7$, $\sigma_8 = 0.82$, $n_s = 0.97$); two seeds.
  The particle spacing removes power above $\ell \approx 1000$ (about 9% at $\ell = 1000$; see [`nbody`](../tools/nbody.md)), so we underestimate small-scale effects here.
- **Lognormal shells** from [`lognormal`](../tools/lognormal.md) on the same edges: realistic power to small scales, lognormal non-Gaussianity.
- **Born.** We place each shell's matter on its central plane, as the ray tracer does (`lensing.born_weights(..., quadrature=False)`), so the comparison measures the Born approximation alone, without the shell-thickness effect.
- **Stage-IV errors.** One tomographic bin of a Euclid-like survey: $f_{\rm sky} = 0.36$, $n_{\rm eff} = 3$ arcmin$^{-2}$, $\sigma_e = 0.26$ per component.
  For power-spectrum shifts, we use Gaussian errors to $\ell = 3000$.
  For one-point statistics (the PDF, skewness, and peak counts after Gaussian smoothing), we use the scatter between 192 equal-area sky patches, scaled to $f_{\rm sky}$.

## Results

| Shells | $z_s$ | Born / traced power, $\ell \le 3000$ | $\Delta\chi^2$ power | Skewness shift | PDF $\Delta\chi^2$ | Painting mismatch $\Delta\chi^2$ |
|---|---:|---:|---:|---:|---:|---:|
| PM, seed 100 | 1.03 | within $7.1 \times 10^{-4}$ | 0.002 | $+0.44\sigma$ | 2.6 | 2.7 |
| PM, seed 101 | 1.03 | within $3.9 \times 10^{-4}$ | 0.001 | $+0.42\sigma$ | 3.3 | 2.7 |
| lognormal | 1.03 | within $3.4 \times 10^{-4}$ | 0.001 | $+0.69\sigma$ | 1.4 | 2.5 |
| PM, seed 100 | 2.05 | within $4.6 \times 10^{-4}$ | 0.005 | $+2.12\sigma$ | 6.4 | 14.7 |
| PM, seed 101 | 2.05 | within $5.3 \times 10^{-4}$ | 0.002 | $+1.91\sigma$ | 6.2 | 14.7 |
| lognormal | 2.05 | within $6.0 \times 10^{-4}$ | 0.007 | $+2.68\sigma$ | 11.3 | 9.8 |

*All $\Delta\chi^2$ values are for one Stage-IV bin. Skewness and PDF are on 2-arcmin maps with shape noise, and the skewness shift is Born minus ray traced in Stage-IV standard deviations. For the painting mismatch, we paint the Born shear of each galaxy's true position at its observed position.*

![Born against ray tracing through particle-mesh shells](../figures/raytrace_trueframe.png)

*Left: Born over ray-traced convergence power for sources at $z = 1.03$ and 2.05, within $7.1 \times 10^{-4}$ for $\ell \le 3000$. Middle: PDF and peak-count differences at $z = 2.05$ per bin, in Stage-IV standard deviations. Right: painting the true-position shear at observed positions raises the shear E-mode power by 1–2% at $\ell \approx 1000$–3000.*

Born overestimates the skewness.
The bias grows with source redshift and shrinks with smoothing and noise.
With 5-arcmin smoothing at $z_s = 2.05$, it falls to $+1.2\sigma$ to $+1.4\sigma$.
Without noise at 2 arcmin, it rises to $+3.49\sigma$ to $+4.84\sigma$.

Positions and the field painted at them must refer to the same point.
[`clustering`](../tools/clustering.md) draws sources at their true positions.
When we evaluate the Born shear where each galaxy is placed, it reproduces the ray-traced shear power ($\Delta\chi^2 \le 0.002$ and $\le 0.007$ per bin at $z = 1$ and 2).
Painting the shear of the true position and then moving the galaxy to where it's seen raises the E-mode power by up to 0.6% at $\ell < 100$ and 1–2% at $\ell \approx 1000$–3000.

## The Takahashi shells are in the image frame

The Takahashi et al. (2017) full-sky suite is the public reference with both density shells and ray-traced maps.
We found that its shells are stored in the image frame.
Each shell stores the density the observed rays passed through, not the density at true positions.
When we propagate the distortion matrix through them along undeflected rays (`raytrace(..., deflect_rays=False)`), we reproduce the published GRayTrix convergence to $2 \times 10^{-8}$ ($\ell < 1000$) to $7 \times 10^{-6}$ ($\ell = 6000$) for sources from $z = 0.21$ to 2.05.
That agreement validates the ray tracer's distortion-matrix propagation against GRayTrix.
If you ray trace or paint galaxies through these shells as if they were true-frame density, you apply lensing twice.
That's why we use true-frame shells for the numbers above.
The suite's halo catalog confirms the frame: for the 20,000 most massive halos on plane 16, the mean shell $1 + \delta$ is 6.99 at their image positions and 4.55 at their true positions.

On these shells, Born and full tracing still agree to $7.2 \times 10^{-4}$ in convergence power for $\ell \le 6000$.
For a Euclid-like ten-bin tomographic vector, the shift is $\Delta\chi^2 = 0.054$ to $\ell = 5000$.
For cosmic microwave background (CMB) lensing, tracing the shells to $z = 7.1$ changes the convergence power by less than $2.4 \times 10^{-3}$ for $\ell \le 3000$, consistent with the $\lesssim 0.2\%$ that Pratten & Lewis (2016) predict.

## What it means for a user

- **Two-point statistics:** the Born sum is accurate to $\Delta\chi^2 \le 0.007$ per Stage-IV bin and about 0.05 for a Euclid-like ten-bin vector, so it remains the default.
- **Higher-order statistics** (PDF, skewness, peaks) of sources at $z \gtrsim 1.5$ on arcminute scales differ from ray tracing by one to a few Stage-IV standard deviations.
  For these, use `raytrace`.
- **Source positions:** if fields and positions refer to the same point, deflection changes nothing measurable; if they don't, it changes a great deal.
  See `catalog.paint_sources` for details.
- **Reference simulations:** before you ray trace or paint through a simulation's shells, find out which frame they're in, and compare thin-plane simulations with `quadrature=False`.
  For Euclid-precision comparisons with thin-plane simulations that use 150 $h^{-1}$Mpc shells, apply the shell-thickness correction: against the default 16-node Born weights, the Euclid-like vector shifts by $\Delta\chi^2 = 10.07$ to $\ell = 5000$.

`validation/validate_raytrace.py` produces these numbers.
The Takahashi realizations are public at `http://cosmo.phys.hirosaki-u.ac.jp/takahasi/allsky_raytracing/`.
