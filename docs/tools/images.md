# `images`: rendering, injection into real exposures, coaddition

`narcissus.images` turns catalogue rows into pixels.
`render` draws PSF-convolved, pixel-integrated postage stamps with either C++ GalSim (the default) or JAX-GalSim, which is differentiable and runs batched on a GPU but supports fewer profiles.
`inject` renders a [`TruthCatalog`](contracts.md) into real single-epoch CCD exposures (Balrog-style) or synthetic backgrounds, one exposure at a time, with shot noise, saturation and the paired shear arms from [`sampling`](sampling.md) sharing their random numbers.
`coadd` runs SWarp onto the UNIONS tile grid, and `coadd_psf_stamps` gives the matching coadd PSF, including the size change that SWarp's resampling causes.

## Usage

```python
from narcissus.images import GalaxyParams, PsfSpec, render_stamp, render_batch, inject_arms, coadd
from narcissus.survey.surveys import load_tile_conditions

psf = PsfSpec(kind="moffat", fwhm=0.65, beta=3.5)
gal = GalaxyParams(profile="exponential", flux=100.0, hlr=0.5, g1=0.02, g2=0.0, mu=1.02)
stamp = render_stamp(gal, psf, nx=48, ny=48, scale=0.187)                   # C++ GalSim
stamps = render_batch("exponential", columns, psf, nx=48, ny=48, scale=0.187,
                      backend="jax", fft_size=128)                         # vmap; jit/grad-able

cond = load_tile_conditions("253.246", root=image_sims_root)               # real exposures + PSFEx
images = inject_arms({"noshear": t0, "1p": tp, "1m": tm}, cond, bg="real")  # dict of ImageSet
tile = coadd(images["noshear"], cond, outdir="coadds/", container=sif)    # science + weight FITS
```

`bg="synthetic"` injects into a simulated sky instead of the real one, and `dark=True` runs every step while injecting nothing, as a null.
Objects that cannot be rendered are flagged, never dropped.
On the JAX backend `fft_size` must be a fixed power of two; use at least 128 for galaxies with half-light radius above 1 arcsec.

## Validation

- **JAX against C++ GalSim**, MegaCam-like stamps in `float64` at matched FFT size: pixels agree to $2.1$ to $4.7\times10^{-10}$ of peak, with no difference in adaptive-moment shape; shear responses by autodiff match finite differences to $8.0\times10^{-10}$ rms per galaxy.
- **Injection off, and `dark=True`**: bit-identical to the real exposures.
- **Noiseless injection** on a blank CCD: centroid rms 0.00488 px, maximum flux error 0.0313%.
- **Against `MultiBand_ImSim`**, the UNIONS image-simulation code, on 20 blended SKiLLS tiles with matched physics: isolated-galaxy shear bias $m_{\mathrm{iso}} = -16.96\pm3.84$ against $-16.57\pm3.82\times10^{-3}$, a paired difference of $-0.40\pm1.60\times10^{-3}$ ($-0.25\sigma$).
- **Full ShapePipe on tile 253.246** against `MultiBand_ImSim`: 99.43% of weak-lensing galaxies matched within 0.3″, $\Delta F/F = -3.0\times10^{-5}$.
- **`coadd_psf_stamps`** against analytic moments of five elliptical Gaussians: size and ellipticity within $5\times10^{-10}$.

Numbers from `scripts/validate_render.py` and `scripts/validate_coadd_psf.py`; unit checks in `tests/test_slice1_inject.py`.

![Pixel and shape agreement between JAX-GalSim and C++ GalSim across galaxy size, FFT size and precision](../figures/render_agreement.png)

*At matched FFT size the two backends agree to $10^{-10}$ of peak; FFT size 64 fails for half-light radii of 1 arcsec and above.*

## Limits

- JAX-GalSim has no general `Sersic`, `DeVaucouleurs`, `Kolmogorov`, `Airy`, optical or phase-screen PSFs, chromatic objects or correlated noise; use C++ GalSim for those.
- On the JAX backend the gradient of `Moffat` with respect to `beta` is silently wrong, and `PoissonNoise` fails under `jit` and `vmap`.
- `inject` and `coadd` use C++ GalSim and SWarp and are not differentiable. On CPU, C++ GalSim is 4.4× faster per core on matched 48×48 stamps.
- `inject` reads UNIONS MegaCam exposures and PSFEx models through [`surveys`](surveys.md); other surveys need their own loader.
- `coadd` supports SWarp only, and `coadd_psf_stamps` has not been compared with stars on a real SWarp coadd.
