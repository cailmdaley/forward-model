# `raytrace`: lensing beyond the Born approximation

`raytrace` follows light rays back from the observer through the matter shells of a lightcone, treating each shell as a thin lens plane.
It returns the convergence $\kappa$, shear $\gamma$, field rotation $\omega$, and unlensed source position of every ray at any set of source distances.
So it includes what the Born sum of [`lensing`](lensing.md) leaves out: lens-lens coupling, the Born correction, and the rotation with its matching shear B modes.
`raytrace` evaluates plane fields exactly at each ray's position with `ducc0` off-grid transforms, so there's no interpolation error.
It transports rays in a parallel-transported frame, so the poles need no special care.
Everything is differentiable with respect to the shells, $\Omega_m$, and the ray positions.

## Usage

```python
import numpy as np
from narcissus.fields import raytrace

# shells as for lensing.born_lensing: delta (S, npix), z_eff, w_lens, chi, h_over_h0
res = raytrace.raytrace(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                        chi_sources=np.array([chi_1, chi_2]),
                        lmax=2 * nside, epsilon=1e-6, nthreads=32)
res.kappa, res.gamma1, res.gamma2, res.omega    # (2, npix)
res.ra, res.dec                                 # source positions, degrees

ra_src, dec_src = raytrace.deflect(ra_obs, dec_obs, kappa_alm)         # observed -> source
ra_obs, dec_obs = raytrace.lens_positions(ra_src, dec_src, kappa_alm)  # source -> observed
```

Rays start at the shells' pixel centers, or at any `ra, dec` you pass, such as a catalog's observed positions.
To get bin-averaged maps, pass `nz_weights`.
To stream one shell at a time, pass the shells as a NumPy memmap.
For shells already stored in the image frame, such as the published Takahashi et al. (2017) shells, pass `deflect_rays=False` to evaluate every plane along the undeflected ray.
Paint shear where the galaxy is: Born shear at a drawn true position, or ray-traced shear at the observed position.

## Validation

- A single plane matches exact single-plane lensing to $10^{-9}$ in $\kappa$, $\omega$, and source positions; position derivatives and gradients agree with finite differences to $10^{-6}$ relative.
- On 25 Takahashi image-frame shells at `nside` 4096 with `deflect_rays=False`, residual power against the published GRayTrix maps is $2 \times 10^{-8}$ ($\ell < 1000$) to $7 \times 10^{-6}$ ($\ell = 6000$) of the signal.
- The rotation spectrum is within 5% of the leading-order prediction of Pratten & Lewis (2016) for $\ell = 50$–$1500$, and the shear B modes equal it to 0.997–1.000.
- On 16 Takahashi shells at `nside` 2048 (32 threads), `raytrace` takes 63.9 s against 280.9 s for Dorian's exact (`nufft`) mode, with convergence power within $10^{-4}$ of it; Dorian's bilinear mode loses 20% of the power by $\ell = 2500$.
- `raytrace` agrees with Dorian to 0.66% rms of $\sigma_\kappa$ at the equator; away from it, Dorian scales east-west deflections incorrectly and scrambles rays that cross $\phi = 0$.

Numbers from `validation/validate_raytrace.py` and `validation/bench_raytrace.py`.
For the size of post-Born effects, see [Born against ray tracing](../studies/born-vs-raytrace.md).

![Wall time of each code and its convergence power relative to narcissus ray tracing](../figures/raytrace_landscape.png)

*Dorian's exact mode agrees with `raytrace` at a quarter of the speed, and the Born codes split into plane-center and cell-integrated families.*

## Limitations

- `raytrace` treats each shell as one thin plane at its distance, so its Born limit is point-sampled Born weights, not the 16-node quadrature of `lensing`.
- `chi` and `chi_sources` must be concrete; gradients don't flow through the distances.
- The forward pass uses about 380 bytes per ray, against about 270 for Dorian; reverse mode keeps every plane's ray state (41 GB for 16 shells at `nside` 1024).
- Plane potentials are band-limited at `lmax` (default `3 nside - 1`).
- `raytrace` doesn't model time delay, emission-angle, or polarization-rotation effects, or lensing of source redshift or size.
