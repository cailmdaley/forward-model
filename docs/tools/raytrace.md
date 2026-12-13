# `raytrace`: lensing beyond the Born approximation

## What it does

`raytrace` follows light rays back from the observer through the matter shells of a lightcone, treating each shell as a thin lens plane, and returns the convergence $\kappa$, shear $\gamma$, field rotation $\omega$ and unlensed (source) position of every ray at any set of source distances.
At each plane a ray is deflected by the angular gradient of that plane's lensing potential, and the distortion matrix $A = \partial\boldsymbol\beta / \partial\boldsymbol\theta$ (source position $\boldsymbol\beta$ against observed position $\boldsymbol\theta$) is updated with the plane's tidal field, so the result contains what the Born sum of [`lensing`](lensing.md) leaves out: lens-lens coupling, the Born correction (each plane seen along the deflected rather than the straight ray) and the rotation $\omega$, with its matching shear B modes.
`deflect` and `lens_positions` apply the deflection of a single convergence field to positions: observed to source, and source to observed.
Everything is differentiable with respect to the shells, $\Omega_m$ and the ray positions.

**How.** The plane fields (deflection, convergence, shear) are evaluated exactly at each ray's off-grid position with `ducc0.sht.synthesis_general`, so there is no interpolation error and no pixel window beyond the shells' own.
Rays are unit vectors and the distortion matrix is carried in a frame parallel-transported along each ray, so the poles and the $\phi = 0$ meridian need no special care and no rotation is introduced by the coordinates.
The plane-to-plane step is the standard multi-plane recurrence (Hilbert et al. 2009; Becker 2013), taken in the tangent plane of the current ray position.
Reverse-mode gradients through the ray positions use a custom derivative of the off-grid synthesis: the position derivative of a spin-$s$ field is assembled from its spin-raised and spin-lowered transforms.

## Use it

```python
import numpy as np
from narcissus import lensing, raytrace

# Shells as for lensing.born_lensing: delta (S, npix), z_eff, w_lens, chi (D_M / D_H), h_over_h0
res = raytrace.raytrace(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                        chi_sources=np.array([chi_1, chi_2]),     # source distances, D_M / D_H
                        lmax=2 * nside, epsilon=1e-6, nthreads=32)
res.kappa, res.gamma1, res.gamma2, res.omega                      # (2, npix), rays at the pixel centres
res.ra, res.dec                                                    # (2, npix) source positions, degrees

bins = raytrace.raytrace(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                         chi_sources=chi_planes, nz_weights=nz)   # (B, M) weights: B bin-averaged maps

ra_src, dec_src = raytrace.deflect(ra_obs, dec_obs, kappa_alm)        # observed -> source position
ra_obs, dec_obs = raytrace.lens_positions(ra_src, dec_src, kappa_alm) # source -> observed position
```

Rays start at the HEALPix pixel centres of the shells by default, or at any `ra, dec` you pass (a galaxy catalogue's observed positions, for instance).
Shells are HEALPix `(S, npix)` or Gauss-Legendre `(S, ntheta, nphi)`; any array indexable along its first axis works, so a NumPy memmap streams one shell at a time.
The shear follows `lensing.kappa_to_shear` (HEALPix spin-2 convention), so the Born limit of `raytrace` is `kappa_to_shear` of the Born convergence; the distortion matrix is $A = \begin{pmatrix} 1 - \kappa + \gamma_1 & \gamma_2 - \omega \\ \gamma_2 + \omega & 1 - \kappa - \gamma_1 \end{pmatrix}$.
`deflect_rays=False` propagates the distortion matrix but evaluates every plane along the undeflected direction. Use it for shells that are already in the image frame, holding the density each observed ray met rather than the true-space density: the published Takahashi et al. (2017) shells are of that kind ([validation](../validation/raytrace.md)), and deflecting rays through them applies the remapping twice. On true-frame shells it isolates lens-lens coupling.

**Which positions to paint shear at.** A source drawn at its true position $\boldsymbol\beta$ (as [`galaxies`](galaxies.md) draws them from the shells) and an observer's catalogue at $\boldsymbol\theta$ describe the same galaxy.
Paint the field at the position you place the galaxy: Born shear at the drawn position, or ray-traced shear at the observed position.
Painting the shear of $\boldsymbol\beta$ and then moving the galaxy to $\boldsymbol\theta$ (`lens_positions`) raises the shear power by up to 0.6% on large scales and 1–2% at $\ell \approx 1000$–3000, $\Delta\chi^2 = 2.5$–2.7 for one Stage-IV bin at $z = 1$ and 10–15 at $z = 2$ (true-frame particle-mesh and lognormal shells); evaluating the shear where the galaxy sits matches the ray-traced spectrum to $\Delta\chi^2 \le 0.007$ ([validation](../validation/raytrace.md#which-positions-to-paint-shear-at)).

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Position derivatives of spin-0, 1, 2 fields | central finite differences | $< 10^{-6}$ relative | `tests/test_raytrace.py` |
| Weak-field limit (shells scaled by $10^{-6}$) | Born point weights, `kappa_to_shear` | $< 10^{-4}$ relative; $\omega \to 0$ | same |
| A dipole plane, $\kappa = A\cos\theta$ | analytic: source at $\theta - \xi A \sin\theta$ | $10^{-6}$ of the deflection; pins the deflection sign |
| One plane, $\sigma_\kappa > 0.02$ | exact single-plane lensing; `deflect` | $10^{-9}$ in $\kappa$, $\omega$ and source positions | same |
| Rotating sky and rays together, $\sigma_\kappa > 0.02$ | the unrotated run | $10^{-5}$ of $\sigma_\kappa$, $10^{-4}$ of $\sigma_\omega$; the test fails when the frame is not parallel-transported | same |
| Gradients through ray positions with respect to $\Omega_m$ and shell amplitude | central finite differences | $10^{-6}$ relative | same |
| Jacobian propagation, 25 Takahashi image-frame shells at `nside` 4096, $z_s = 0.21$–$2.05$ (`deflect_rays=False`) | published GRayTrix maps | residual power $2 \times 10^{-8}$ ($\ell < 1000$) to $7 \times 10^{-6}$ ($\ell = 6000$), a uniform $1.2 \times 10^{-4}$ amplitude offset; rotation cross-correlation $> 0.997$ to $\ell = 6000$ | [validation](../validation/raytrace.md) |
| Full ray tracing, 16 Takahashi shells at `nside` 2048 | Dorian, `interp="nufft"` | power within $10^{-4}$; residual power $3 \times 10^{-4}$ ($\ell < 1000$) and $5 \times 10^{-3}$ ($\ell = 2000$–3000); 0.66% rms of $\sigma_\kappa$ at the equator for $\ell < 2000$, Dorian departing towards the poles and at $\phi = 0$ (its bugs, [notes](../validation/landscape/raytrace-upstream.md)) | [landscape](../validation/landscape/raytrace.md) |
| Rotation spectrum $C_\ell^{\omega\omega}$, $z_s = 0.5$–$2.05$ | Pratten & Lewis (2016) leading order | within 5% for $\ell = 50$–$1500$ | [validation](../validation/raytrace.md) |
| Shear B modes | $C_\ell^{BB} = C_\ell^{\omega\omega}$ at leading order | ratio 0.997–1.000 | same |

At `nside` 4096 with `lmax = 8192`, tracing 25 shells to six source planes takes 564 s on 32 cores with 118 GB peak memory, the shells streamed from a memmap (`scripts/validate_raytrace.py trace`); 16 shells to one source plane at `nside` 2048 take 64 s and 26 GB, against 281 s and 23 GB for Dorian's exact (`nufft`) mode ([landscape](../validation/landscape/raytrace.md)).

## Limits

- **Thin planes.** Each shell is one plane at its distance `chi`; matter is not spread across the shell as in the 16-node Born quadrature of `lensing`. The Born limit of `raytrace` is `lensing.born_weights(..., quadrature=False)`.
- **Distances are fixed.** `chi` and `chi_sources` must be concrete: they decide which source lies behind which plane. Gradients flow through $\Omega_m$, the plane weights, the shells and the ray positions, not the distances.
- **Memory.** About 380 bytes per ray in the forward pass (`float32` shells, `float64` rays), plus 28 bytes per ray per source for the outputs; Dorian needs about 270. Reverse mode keeps the ray state of every plane: 41 GB for 16 shells at `nside` 1024.
- **Band limit.** Plane potentials are band-limited at `lmax` (default `3 nside - 1`); structure above it is absent from the ray-traced fields though present in pixel-space Born sums.
- **No time delay, emission-angle or polarisation-rotation effects**, and no lensing of the source redshift or size.
