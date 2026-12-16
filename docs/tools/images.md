# `images`: rendering, injection into real exposures, coaddition

## What it does

`narcissus.images` turns catalogue rows into pixels, in three steps.

- **`render`** draws one PSF-convolved, pixel-integrated postage stamp, or a batch of them, with either of two backends written against the same GalSim API: C++ GalSim (`backend="galsim"`, the default) or JAX-GalSim (`backend="jax"`). The JAX backend is differentiable and runs batched on a GPU, but supports fewer profiles.
- **`inject`** renders a [`TruthCatalog`](contracts.md) into real single-epoch CCD exposures (`bg="real"`, Balrog-style) or synthetic sky backgrounds (`bg="synthetic"`, optionally inheriting real weight and flag maps via `use_real_masks=True`) with C++ GalSim, streaming PSFEx evaluations in chunks of 256 objects to keep per-worker RAM bounded. It injects into each exposure separately, never into a coadd. Noise is handled in a fixed order: render onto an empty buffer, add Poisson shot noise with the per-amplifier gain, then add the real or synthetic background; injected pixels clip at the saturation level (each physics toggle is configurable for cross-code parity). The weight plane keeps the survey's own weight by default, as UNIONS weights carry sky variance only: `update_variance_plane=True` adds each object's Poisson variance to it, which caps the S/N SExtractor assigns bright injected stars (median reserve-star S/N 77 against 145 on the real exposures of 20 g2-253-246 tiles) and weights injected objects unlike real ones. Paired arms (`noshear`, `1p`, `1m`, optional `2p`/`2m`, `mag_p`, from [`sampling`](sampling.md)) are injected together: objects identical across arms, such as stars, are rendered once and shared, and every arm uses the same random numbers. Objects that cannot be rendered are flagged with an `InjectionFlag` bit, never silently dropped.
- **`coadd`** runs SWarp on the injected exposures onto the UNIONS tile grid, inside an Apptainer image you pass as `container=` when SWarp is not on `PATH`, staging intermediates in `$SLURM_TMPDIR`, with `shapepipe_naming=True` and `exp_outdir=` to emit ShapePipe `input_type=image_sims` exposure and tile FITS directly.
- **`coadd_psf_stamps`** gives the PSF of a coadd at one position: the weighted mean of the exposures' PSF stamps, with weight 0 for an exposure that misses the position. With `shifts_px` it also resamples each stamp from where the star fell within a pixel, as SWarp does with Lanczos-3, so the result carries the size change that resampling causes.

## Use it

```python
from narcissus.images import GalaxyParams, PsfSpec, render_stamp, render_batch, inject_arms, coadd, coadd_psf_stamps
from narcissus.survey.surveys import load_tile_conditions

psf = PsfSpec(kind="moffat", fwhm=0.65, beta=3.5)
gal = GalaxyParams(profile="exponential", flux=100.0, hlr=0.5, g1=0.02, g2=0.0, mu=1.02)
stamp = render_stamp(gal, psf, nx=48, ny=48, scale=0.187)                   # C++ GalSim
stamps = render_batch("exponential", columns, psf, nx=48, ny=48, scale=0.187,
                      backend="jax", fft_size=128)                         # vmap; jit/grad-able

cond = load_tile_conditions("253.246", root=image_sims_root)               # real exposures + PSFEx
images = inject_arms({"noshear": t0, "1p": tp, "1m": tm}, cond, bg="real")  # dict of ImageSet
tile = coadd(images["noshear"], cond, outdir="coadds/", container=sif)    # CoaddSet: science + weight FITS
psf_coadd = coadd_psf_stamps(exp_psfs, exp_weights, shifts_px=-subpixel_offsets)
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

The single-tile and 20-tile injection benchmarks were run on real UNIONS `g2-253-246` exposures (up to 41 exposures, 1,640 CCDs) on Nibi under GalSim 2.8.5 and ShapePipe v2 (`sp_validation-3013c6ee.sif`), cross-checked head-to-head against `UNIONS-WL/MultiBand_ImSim` (`g2-blended-fitted` and `g2-grid-fitted`) with `sp_validation.response` DES-weighted metacalibration and leave-one-tile-out jackknife; the synthetic unit checks are in `tests/test_slice1_inject.py`.

| What | Reference | Agreement |
|---|---|---|
| JAX stamps: `Exponential`, `Spergel`, bulge plus disc, `float64`, same FFT size | C++ GalSim | $2.1$ to $4.7\times10^{-10}$ of peak; adaptive-moment $\lvert\Delta e\rvert = 0$ |
| JAX stamps, `float32` or `float64`, FFT size 128 or 256 | C++ GalSim | $5\times10^{-8}$ to $2.8\times10^{-6}$ of peak; $\lvert\Delta e\rvert \le 6.9\times10^{-7}$ |
| Pixel Jacobians in $g_1, g_2$, flux, $r_e$, $\Delta x, \Delta y$ | C++ GalSim central finite differences | $5.2\times10^{-10}$ to $2.3\times10^{-9}$ relative |
| Shear response by autodiff through render and adaptive moments, 200 galaxies | finite differences, $\Delta g = 10^{-4}$ | $8.0\times10^{-10}$ rms per galaxy (noiseless) |
| Injection off, and `dark=True` | the real exposures | bit-identical, all 8 exposures |
| Noiseless injection on blank CCD `(2362102, 0)` (GalSim 2.8.5) | input truth | centroid rms 0.00488 px (max 0.00777 px); max flux error 0.0313%; `Lanczos(15)` shear bias $\lvert\Delta m_1\rvert = 2.57\times10^{-5}$, $\lvert\Delta m_2\rvert = 8.52\times10^{-7}$ |
| Single-CCD dense scene `(2362102, 0)`, 12,053 galaxies + 202 stars, matched physics | `MultiBand_ImSim` (`twin.py`) | total flux diff $-2.5\times10^{-5}$; exact weight/flag match; walltime 62.4 s vs 64.8 s |
| Tile `253.246` full ShapePipe (`1z2z`, matched physics) | `MultiBand_ImSim` | 99.43% WL match `<0.3"`; median offset 0.013 mas; $\Delta F/F = -3.0\times10^{-5}$; $\Delta g$ MAD $3.9\times10^{-4}$ |
| 20-tile blended SKiLLS (`bg="synthetic"`, matched physics, 169,270 WL galaxies) | `MultiBand_ImSim` (169,307 WL galaxies) | $m_{\mathrm{iso}} = -16.96\pm3.84$ vs $-16.57\pm3.82\times10^{-3}$; paired $\Delta m_{\mathrm{iso}} = -0.40\pm1.60\times10^{-3}$ ($-0.25\sigma$; $\chi^2/4 = 1.07$ across 4 true-$z$ bins) |
| 20-tile blended SKiLLS (`bg="synthetic"`, native physics: shot noise, untruncated Sérsic, `folding_threshold=1e-4`, dynamic weights, $\mu$) | matched physics & `MultiBand_ImSim` | $m_{\mathrm{iso}} = -16.92\pm3.22\times10^{-3}$; paired native − matched $= +0.04\pm4.39\times10^{-3}$ ($+0.01\sigma$), at $5.3\times$ higher injection walltime |
| 20-tile grid (`bg="synthetic"`, matched physics, 59,099 WL galaxies) | `MultiBand_ImSim` (59,100 WL galaxies) | $m_{\mathrm{iso}} = +0.07\pm4.38$ vs $+3.57\pm5.34\times10^{-3}$; paired $\Delta m_{\mathrm{iso}} = -3.50\pm2.20\times10^{-3}$ ($-1.59\sigma$) |
| Injected minus baseline SWarp coadd, bright sources | input positions | centroid rms 0.0265 px (0.0049 arcsec) |
| SWarp coadd of the un-injected exposures | the UNIONS tile | median 0.0864 ADU; weight coverage 0.99992 |
| `coadd_psf_stamps`, no shift | analytic moments of five elliptical Gaussians | size and ellipticity within $5\times10^{-10}$ |
| `coadd_psf_stamps`, shifted | a separate NumPy Lanczos-3 | equal to rounding error |

![Size error of a coadd PSF from resampling, against PSF sampling and sub-pixel offset](../figures/coadd_psf_validation.png)

*Size change from resampling, measured with HSM (`scripts/validate_coadd_psf.py`, `results/coadd_psf_validation.json`). Left: a coadd of five dithered Moffat PSFs, against the same profiles summed without resampling. Lanczos-3, SWarp's kernel, makes the coadd PSF 0.6% smaller at MegaCam's sampling (3.74 pixels FWHM), an effect absent if one simply averages the exposures' PSF models. Right: the change for one exposure against its sub-pixel offset.*

![Pixel and shape agreement between JAX-GalSim and C++ GalSim across galaxy size, FFT size and precision](../figures/render_agreement.png)

*Maximum pixel difference relative to peak, and adaptive-moment shape difference, between the two backends. At matched FFT size the backends agree to $10^{-10}$; FFT size 64 fails for half-light radii of 1 arcsec and above.*

![Rendering throughput against batch size on CPU and GPU](../figures/render_throughput.png)

*Stamps per second for 48×48 stamps. C++ GalSim renders 16,479 stamps/s on 16 CPU cores with an `InterpolatedImage` PSF; JAX-GalSim manages 191 stamps/s on the same cores (FFT size 128, `float32`) and 3,902 stamps/s on a 1/8 A100 slice (`a100_1g.5gb`), rising to 29,356 stamps/s with an analytic Moffat PSF. The `InterpolatedImage` PSF is the JAX bottleneck.*

## Limits

- JAX-GalSim has no `Sersic` (other than $n = 0.5$ and 1 through `Gaussian` and `Exponential`), `DeVaucouleurs`, `Kolmogorov`, `Airy`, optical or phase-screen PSFs, chromatic objects, correlated noise or silicon-sensor effects. The best-fit `Spergel` stand-in for a Sérsic $n = 1.5$ to 4 leaves 1.05% to 2.56% peak pixel residuals and $\lvert\Delta e\rvert$ up to $7.5\times10^{-3}$; use C++ GalSim for those profiles.
- Two traps on the JAX backend: the gradient of `Moffat` with respect to `beta` is silently wrong (sign and size), and `PoissonNoise` fails under `jit` and `vmap`.
- `inject` and `coadd` use C++ GalSim and SWarp and are not differentiable. On CPU, C++ GalSim is 4.4× faster per core on matched 48×48 stamps (up to 86× on 16 cores). For dense full-scene synthetic catalogues, `default_gsparams(folding_threshold=5e-3)` with `trunc_hlr=5.0` cuts injection time 5.3× (1.06 h vs 5.62 h per 20-tile arm on 48 cores) with no shift in $m_{\mathrm{iso}}$; for sparse real-sky Balrog (~9k objects/tile), injection is only ~21 min (8% of ShapePipe walltime) even at `folding_threshold=1e-4`.
- `inject` reads UNIONS MegaCam exposures and PSFEx models through [`surveys`](surveys.md); other surveys need their own conditions loader.
- `coadd` supports SWarp only. `coadd_psf_stamps` expects stamps already on the coadd's pixel grid (no rotation or scale change), and has not been compared with stars on a real SWarp coadd.
