# `clustering`: clustered galaxy catalogues from matter shells

`narcissus.galaxies.clustering` turns the HEALPix matter shells of a `narcissus` lightcone into galaxy samples: the lens sample for galaxy clustering and galaxy-galaxy lensing, and the source sample that carries the shear.
`expected_counts` returns the expected number of galaxies per pixel in each shell, given a redshift distribution $n(z)$, a bias model, a surface density and a visibility mask; it is a JAX function, differentiable with respect to all of them.
`sample_galaxies` draws a discrete Poisson catalogue from those counts, with positions either uniform within each pixel (as in GLASS and FLASK) or at exact sub-pixel positions drawn from the band-limited field, which removes the HEALPix pixel window.
The same module adds quadratic and tidal bias, a halo-occupation distribution (HOD) draw, linear redshift-space distortions computed from the shells, and per-galaxy lensing deflection and magnification.

## Usage

```python
import jax
from narcissus.galaxies import clustering

bias = lambda z: 1.0 + 0.8 * z
lam = clustering.expected_counts(deltas, shells, z, nz, ngal=0.3, bias=bias)  # differentiable

cat = clustering.sample_galaxies(
    deltas, shells, z, nz, ngal=0.3, key=jax.random.key(0), bias=bias,
    visibility=mask,
    delta_alm=delta_alm,   # exact positions; omit for uniform-in-pixel
    nthreads=32,           # or device=jax.devices("gpu")[0]
)                          # GalaxyCatalog: ra, dec (deg), z, shell, shell_counts

v_alm = clustering.shell_velocities(delta_alm, shells, cosmo, lmax=256)
z_obs = clustering.observed_redshifts(cat.z, cat.ra, cat.dec, v_alm, shells, nthreads=32)
lensed = clustering.lens_galaxies(cat.ra, cat.dec, cat.z, kappa_alm, shells, nthreads=32)
```

`bias_model` selects `linear`, `loglinear`, `quadratic` ($b_1$, $b_2$, $b_{s^2}$) or any function of $\delta$; each parameter may be a number, a per-shell array or a function of redshift.
`sample_halo_galaxies` replaces the bias model with haloes filled by central and NFW satellite galaxies, and `lens_galaxies` returns the magnification that, applied to fluxes before a flux cut, reproduces magnification bias.
Full options are in the [API reference](../api/galaxies.md).

## Validation

Numbers from `scripts/validate_galaxies.py`.

- **Angular spectra** (`nside=256`, $\ell = 400$–$512$, 10 skies): with exact positions, $C_\ell^{g\delta}/(b C_\ell^{\delta\delta}) = 1.000 \pm 0.002$ and $(C_\ell^{gg} - 1/\bar n)/(b^2 C_\ell^{\delta\delta}) = 1.001$; uniform-in-pixel matches GLASS and the pixel window ($0.859 \pm 0.002$ vs $w_\ell = 0.860$).
- **Real-space $w(\theta)$** (`nside=256`, pixel $13.74\ \text{arcmin}$): exact positions stay within $\sim 1\%$ of the input field from $2.5$ to $30\ \text{arcmin}$; uniform-in-pixel is $\sim 10\%$ low at $6$–$10\ \text{arcmin}$.
- **Non-linear and tidal bias** (`nside=512`, $\ell = 300$–$600$): field-level spectra over exact predictions are $0.9995 \pm 0.0006$ ($b_2$), $0.9998 \pm 0.0006$ ($b_{s^2}$) and $1.0001 \pm 0.0006$ (both).
- **HOD draw** ($0.3 < z < 0.5$): number density $+0.03\%$ from the analytic halo model; one-halo spectrum ratio $1.003$ ($\ell = 100$–$300$) to $0.998$ ($\ell = 1000$–$3000$).
- **Redshift-space distortions** (20 Mpc shells, $\ell = 20$–$100$): $C_\ell(z_{\rm obs})/C_\ell(z_{\rm true})$ matches the discrete-shell linear prediction within $0.4$–$1.5\%$ in all three bins.
- **Magnification** ($\alpha=2.5$, $2.23 \times 10^7$ galaxies): cross-spectrum response with deflection and flux cut $3.002 \pm 0.008$ (expected $3.0$).

Against GLASS (`2026.5`, one thread) on full-sky draws of 10 shells, `narcissus` draws $10^8$ galaxies at `nside = 4096` in 3.01 s on an A100 GPU and 13.7 s on 32 CPU threads, against 81.1 s for GLASS.
With exact positions it draws $10^9$ galaxies at `nside = 4096` in 101.5 s on 64 threads, against 212.2 s for GLASS's uniform-in-pixel draw.
Speed and memory for the full pipeline are in [benchmarks](../benchmarks.md).

![Angular correlation function with exact vs uniform-in-pixel positions](../figures/galaxies_wtheta.png)
*Exact sub-pixel positions track the input field across the pixel scale; uniform-in-pixel positions lose power below it.*

## Limits

- Discrete draws are not differentiable; `expected_counts` is the differentiable path.
- Exact positions evaluate only $\delta$ at the galaxy's position ($\kappa$, visibility and tidal field stay at the pixel) and run on the CPU only.
- True redshifts within a shell are independent of position, so line-of-sight clustering is resolved only at the shell spacing.
- Velocities are linear theory; fingers of god come only from HOD satellites or a user-supplied `v_los`.
- The tidal term uses each shell's angular tidal field, not the three-dimensional tidal tensor; haloes have no exclusion.
- Galaxy deflection is single-plane Born; for multi-plane ray tracing see [`raytrace`](raytrace.md).
- The GPU draw supports uniform-in-pixel positions only, and gives a different realisation from the CPU draw for the same key.
