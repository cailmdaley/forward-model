# `pixel`: rendering, injection into real exposures, coaddition

## What it does

`narcissus.pixel` turns catalogue rows into pixels, in three steps.

- **`render`** draws one PSF-convolved, pixel-integrated postage stamp, or a batch of them, with either of two backends written against the same GalSim API: C++ GalSim (`backend="galsim"`, the default) or JAX-GalSim (`backend="jax"`). The JAX backend is differentiable and runs batched on a GPU, but supports fewer profiles.
- **`inject`** renders a [`TruthCatalog`](contracts.md) into real single-epoch CCD exposures with C++ GalSim, Balrog-style (fake sources added to real images, so the measurement codes see real noise, real neighbours and real artefacts). It injects into each exposure separately, never into a coadd. Noise is handled in a fixed order: render onto an empty buffer, add Poisson shot noise with the per-amplifier gain, then add the real image; the variance and weight planes are updated and injected pixels clip at the saturation level. Paired arms (`noshear`, `1p`, `1m`, `mag_p`, from [`sampling`](sampling.md)) are injected together: objects identical across arms, such as stars, are rendered once and shared, and every arm uses the same random numbers. Objects that cannot be rendered are flagged with an `InjectionFlag` bit, never silently dropped.
- **`coadd`** runs SWarp on the injected exposures onto the UNIONS tile grid, inside an Apptainer image you pass as `container=` when SWarp is not on `PATH`, staging intermediates in `$SLURM_TMPDIR`.

## Use it

```python
from narcissus.pixel import GalaxyParams, PsfSpec, render_stamp, render_batch, inject_arms, coadd
from narcissus.surveys import load_tile_conditions

psf = PsfSpec(kind="moffat", fwhm=0.65, beta=3.5)
gal = GalaxyParams(profile="exponential", flux=100.0, hlr=0.5, g1=0.02, g2=0.0, mu=1.02)
stamp = render_stamp(gal, psf, nx=48, ny=48, scale=0.187)                   # C++ GalSim
stamps = render_batch("exponential", columns, psf, nx=48, ny=48, scale=0.187,
                      backend="jax", fft_size=128)                         # vmap; jit/grad-able

cond = load_tile_conditions("253.246", root=image_sims_root)               # real exposures + PSFEx
images = inject_arms({"noshear": t0, "1p": tp, "1m": tm}, cond, bg="real")  # dict of ImageSet
tile = coadd(images["noshear"], cond, outdir="coadds/", container=sif)    # CoaddSet: science + weight FITS
```

`inject(truth, cond, ...)` is the one-arm form of `inject_arms`.
`dark=True` injects nothing but runs every step, as the null to compare against.
On the JAX backend, `fft_size` must be a fixed power of two for `jit`, `vmap` and `grad`; use at least 128 for galaxies with half-light radius above 1 arcsec, since 64 wraps their wings.

## Checked against

Rendering was compared with C++ GalSim on MegaCam-like stamps (0.187 arcsec pixels; a sheared, magnified, sub-pixel-offset galaxy convolved with an oversampled `InterpolatedImage` PSF), with GalSim 2.6.1, JAX-GalSim commit `ed86608`, and `jax` 0.11.1 on CPU or 0.10.2 on GPU (`scripts/validate_render.py`, `scripts/validate_render_traps.py`, `scripts/bench_render_gpu.py`; `results/render_audit_*.json`, `results/render_traps.json`).
Reproduce the rendering numbers with

```bash
sbatch --account=<account> --cpus-per-task=16 --mem=32G --time=00:30:00 slurm/run.sh python scripts/validate_render.py
sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=00:15:00 slurm/run.sh python scripts/validate_render_traps.py
sbatch --account=<gpu account> --cpus-per-task=4 --mem=16G --time=00:25:00 --gpus=a100_1g.5gb:1 \
       --export=ALL,MODULES="python/3.12.4 cuda/12.6",VENV=<gpu venv> slurm/run.sh python scripts/bench_render_gpu.py
```

The injection numbers were measured on real UNIONS tile 253.246 (8 exposures, 58 CCDs) on the Nibi cluster and are reported by the implementing worker; the synthetic versions of the same checks are in `tests/test_slice1_inject.py`.
`inject` sets each stamp's integer bounds and sub-pixel offset explicitly, because GalSim 2.6.1 as installed on Narval (the Alliance wheel) draws an even-sized stamp with `drawImage(nx, ny, center=pos)` exactly one pixel high along any axis whose fractional position is below 0.5.
With explicit bounds, positions on a blank image are recovered to $3\times10^{-6}$ px on Narval; the real-tile numbers below were measured on Nibi, where the same blank-image test passed, before this change, and have not been re-run.

| What | Reference | Agreement |
|---|---|---|
| JAX stamps: `Exponential`, `Spergel`, bulge plus disc, `float64`, same FFT size | C++ GalSim | $2.1$ to $4.7\times10^{-10}$ of peak; adaptive-moment $\lvert\Delta e\rvert = 0$ |
| JAX stamps, `float32` or `float64`, FFT size 128 or 256 | C++ GalSim | $5\times10^{-8}$ to $2.8\times10^{-6}$ of peak; $\lvert\Delta e\rvert \le 6.9\times10^{-7}$ |
| Pixel Jacobians in $g_1, g_2$, flux, $r_e$, $\Delta x, \Delta y$ | C++ GalSim central finite differences | $5.2\times10^{-10}$ to $2.3\times10^{-9}$ relative |
| Shear response by autodiff through render and adaptive moments, 200 galaxies | finite differences, $\Delta g = 10^{-4}$ | $8.0\times10^{-10}$ rms per galaxy (noiseless) |
| Injection off, and `dark=True` | the real exposures | bit-identical, all 8 exposures |
| Noiseless injection of bright galaxies on a blank canvas | input truth | centroid rms 0.0122 px; flux error at most 0.184%; shear bias from the `Lanczos(15)` PSF interpolant $\lvert\Delta m_1\rvert = 2.57\times10^{-5}$, $\lvert\Delta m_2\rvert = 8.52\times10^{-7}$ |
| Injected minus baseline SWarp coadd, bright sources | input positions | centroid rms 0.0265 px (0.0049 arcsec) |
| SWarp coadd of the un-injected exposures | the UNIONS tile | median 0.0864 ADU; weight coverage 0.99992 |

![Pixel and shape agreement between JAX-GalSim and C++ GalSim across galaxy size, FFT size and precision](../figures/render_agreement.png)

*Maximum pixel difference relative to peak, and adaptive-moment shape difference, between the two backends. At matched FFT size the backends agree to $10^{-10}$; FFT size 64 fails for half-light radii of 1 arcsec and above.*

![Rendering throughput against batch size on CPU and GPU](../figures/render_throughput.png)

*Stamps per second for 48×48 stamps. C++ GalSim renders 16,479 stamps/s on 16 CPU cores with an `InterpolatedImage` PSF; JAX-GalSim manages 191 stamps/s on the same cores (FFT size 128, `float32`) and 3,902 stamps/s on a 1/8 A100 slice (`a100_1g.5gb`), rising to 29,356 stamps/s with an analytic Moffat PSF. The `InterpolatedImage` PSF is the JAX bottleneck.*

## Limits

- JAX-GalSim has no `Sersic` (other than $n = 0.5$ and 1 through `Gaussian` and `Exponential`), `DeVaucouleurs`, `Kolmogorov`, `Airy`, optical or phase-screen PSFs, chromatic objects, correlated noise or silicon-sensor effects. The best-fit `Spergel` stand-in for a Sérsic $n = 1.5$ to 4 leaves 1.05% to 2.56% peak pixel residuals and $\lvert\Delta e\rvert$ up to $7.5\times10^{-3}$; use C++ GalSim for those profiles.
- Two traps on the JAX backend: the gradient of `Moffat` with respect to `beta` is silently wrong (sign and size), and `PoissonNoise` fails under `jit` and `vmap`.
- `inject` and `coadd` use C++ GalSim and SWarp and are not differentiable. On CPU, C++ GalSim is about 86 times faster than JAX-GalSim for this work.
- `inject` reads UNIONS MegaCam exposures and PSFEx models through [`surveys`](surveys.md); other surveys need their own conditions loader.
- `coadd` supports SWarp only.
