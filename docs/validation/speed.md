# Speed against the field

On a 32-core node, `narcissus` makes a five-shell lensing realisation, from a random seed to a full-sky HEALPix shear map, 7.9× (`nside` 1024), 8.0× (`nside` 2048) and 6.6× (`nside` 4096) faster than GLASS; stopping at the shear harmonic coefficients in `float32` makes it 13.1×, 14.3× and 11.6× faster, and streaming the shells one at a time does that in 26% to 46% of GLASS's memory.
Against the other full-sky mock makers, GL → HPX in `float64` is 5.6× to 7.0× faster than a hand-built `healpy` pipeline, and 3.6× to 5.9× faster than FLASK when both write shear at all five planes; codes that build the lightcone in a 3D box (CoLoRe, `jax-fli`) take hundreds of times longer for the same map and keep the convergence power only up to $\ell \approx 350$ to 700.
The fast modes cost no accuracy that matters: the Gauss-Legendre internal grid recovers shear to $2 \times 10^{-13}$.

This is the speed headline for the repository; other pages link here rather than quote their own.
The [landscape page](landscape/engine.md) has every code, the transform libraries and the GPU measurements in full.

## The modes

A realisation draws white-noise latents, correlates them across shells, synthesises each matter shell, applies the lognormal transform, sums Born lensing, and converts convergence to shear.
The modes differ in where the shells live, where the chain stops, and whether the shells are held together:

| Mode | Matter shells on | Output | Shear analysis |
|---|---|---|---|
| HPX `pix1` | HEALPix | HEALPix shear map | pixel weights, `niter = 1` (3 transforms) |
| GL → HPX | Gauss-Legendre grid, `ntheta ≈ lmax + 1` | HEALPix shear map | exact, 1 transform |
| GL → `alm` | Gauss-Legendre grid | shear $a_{\ell m}$, for [painting at galaxy positions](../tools/catalog.md) | exact, 1 transform |
| streamed | Gauss-Legendre grid, one shell at a time ([`lensing.stream_born_lensing_from_key`](../tools/lensing.md)) | either of the above | exact, 1 transform |

Each mode runs in `float64` or `float32`.
GLASS runs its default: HEALPix shells, `healpy` shear with pixel weights and one pass.
In code, the internal grid is `lognormal_shells(..., grid="GL")` (the default is `grid="healpix"`); see [`lognormal`](../tools/lognormal.md) and [`lensing`](../tools/lensing.md).

## Head to head

Five correlated shells (`ncorr = 3`), `lmax = 2 nside`, spectra solved beforehand; one Narval AMD EPYC 7532 node per resolution, every code in the same job so the ratios do not mix nodes (GLASS's own time varies by up to 1.8× between nodes of the same model).
Times are steady-state seconds per realisation after one compilation, each case in a fresh process, from a random seed: every code draws its own random numbers.

| `nside` | Code, mode | Time (s) | vs GLASS | Peak memory (GiB) |
|---:|---|---:|---:|---:|
| 1024 | GLASS | 2.35 | 1.00× | 1.34 |
| 1024 | `healpy` pipeline | 1.81 | 1.30× | 1.06 |
| 1024 | FLASK (all five planes) | 4.31 | 0.55× | 1.09 |
| 1024 | GL → HPX, `f64` | 0.297 | 7.9× | 1.36 |
| 1024 | GL → HPX, `f32` | 0.254 | 9.2× | 0.91 |
| 1024 | GL → `alm`, `f32` | 0.180 | 13.1× | 0.81 |
| 1024 | streamed → `alm`, `f32` | 0.206 | 11.4× | 0.61 |
| 2048 | GLASS | 10.46 | 1.00× | 4.85 |
| 2048 | `healpy` pipeline | 9.12 | 1.15× | 3.44 |
| 2048 | FLASK (all five planes) | 16.10 | 0.65× | 4.20 |
| 2048 | GL → HPX, `f64` | 1.311 | 8.0× | 4.34 |
| 2048 | GL → HPX, `f32` | 1.086 | 9.6× | 2.56 |
| 2048 | GL → `alm`, `f32` | 0.731 | 14.3× | 2.18 |
| 2048 | streamed → `alm`, `f32` | 0.773 | 13.5× | 1.47 |
| 4096 | GLASS | 50.71 | 1.00× | 18.77 |
| 4096 | `healpy` pipeline | 42.86 | 1.18× | 12.86 |
| 4096 | FLASK (all five planes) | 79.80 | 0.64× | 16.61 |
| 4096 | GL → HPX, `f64` | 7.70 | 6.6× | 16.29 |
| 4096 | GL → HPX, `f32` | 6.84 | 7.4× | 9.19 |
| 4096 | GL → `alm`, `f32` | 4.36 | 11.6× | 7.66 |
| 4096 | streamed → `alm`, `f32` | 4.17 | 12.2× | 4.93 |

FLASK computes and writes shear at all five planes; `narcissus` doing the same takes 0.73 s, 3.32 s and 22.1 s (5.9×, 4.8× and 3.6× faster than FLASK).
Reverse-mode gradients with respect to all latents (`value_and_grad` of a mean-square shear loss, 32 threads) take 0.50 s, 2.6 s and 15.0 s for GL → HPX `f64`, about twice a forward pass (`results/bench_speed_*.jsonl`).

![Wall time per realisation of each mode against GLASS at nside 1024 and 2048, 32 threads](../figures/speed_modes.png)

*Each bar is one realisation, split into the engine given the latents (solid) and drawing the latents (pale); the dashed line is GLASS. Each label gives the speedup given the latents and then including drawing them; drawing them costs 2% to 10% of a realisation.*

![Wall time and peak memory per realisation against GLASS, nside 1024 to 4096, 8 and 32 threads](../figures/speed_head_to_head.png)

*Top: wall time per realisation, including random numbers, at 8 and 32 threads; every `narcissus` mode sits below GLASS (grey) at every resolution. Bottom left: reverse-mode gradient time. Bottom right: peak memory at 32 threads.*

### Where the time goes

At `nside = 4096` on 32 threads, GL → HPX `f64` spends 3.61 s synthesising shells and applying the lognormal transform, 2.59 s on the final spin-2 HEALPix synthesis, 0.62 s on the convergence analysis, 0.54 s correlating latents, 0.31 s drawing random numbers and 0.27 s on Born summation; the final synthesis disappears when you paint shear at galaxy positions instead.
Drawing the latents with `lognormal.white_noise_latents` (XLA's counter-based generator) takes 0.31 s of that, against 1.58 s with `jax.random.normal`'s threefry generator, which would make a realisation at `nside = 1024` twice as long (0.59 s against 0.30 s); and the per-multipole Cholesky factors are computed column by column, because batched LAPACK calls on Narval's BLIS backend make the streamed path nine times slower.

### Threads

At `nside = 2048`, each process pinned to 8, 32 or 64 cores of one node, GL → HPX `f64` takes 3.73 s, 1.35 s and 0.90 s (6.8× and 10.1× faster than GLASS at 32 and 64 threads), and GL → `alm` `f32` 2.07 s, 0.77 s and 0.53 s (17× faster than GLASS at 64).
GLASS and the `healpy` pipeline gain only 1.45× and 1.55× from 8 to 64 threads, because their random numbers, correlation, exponential and Born sum run in single-threaded NumPy.
`narcissus` gains 4×: its transforms scale 5× to 6×, but the same four stages, which it runs in XLA, are memory-bound and scale 2.5× to 3.6×.

### Where GLASS or another code is still ahead

- **Memory in `float64`.** GL → HPX `f64` holds every shell and peaks level with GLASS at `nside = 1024` (1.36 against 1.34 GiB) and 1.27× above the `healpy` pipeline at 4096 (16.3 against 12.9 GiB); HPX `pix1` adds the expanded pixel-weight buffer. `float32` or the streamed path is the lean choice.
- **Shear at every plane.** Holding five shear maps peaks at 35.5 GiB at `nside = 4096`, 2.1× FLASK, which writes each plane to disk.
- **First realisation and the spectrum solve at small `lmax`.** Compilation plus the first realisation takes 0.8 s, 1.8 s and 8.2 s at `nside` 1024, 2048 and 4096 (GL → HPX `f64`, 32 threads), less than one GLASS realisation. On 4 threads the parallel `solve_gaussian_spectra` takes 2.5 s at `nside = 256` against GLASS's 1.1 s (mostly compilation), and 3.3 s at `nside = 1024` against GLASS's 17.2 s.
- **A GPU node.** With 12 cores and an A100, `sht_backend="shtns"` makes `narcissus` 1.5× to 2.8× faster than on those 12 cores alone, and as fast as a 32-core CPU node for shear $a_{\ell m}$ at `nside = 4096` (4.3 s), but not faster ([landscape](landscape/engine.md#on-a-gpu-node)).

## Accuracy of the fast modes

Relative RMS error of shear recovered from a bandlimited convergence map, against the exact spin-2 answer (`lmax = 2 nside`, cosmological convergence spectrum; `ducc0 0.42.0`):

| Shear analysis | Transforms | `nside = 64` | `nside = 256` | `nside = 1024` | `nside = 1024`, within 10° of a pole |
|---|---:|---:|---:|---:|---:|
| HEALPix, pixel weights, `niter = 0` (GLASS) | 1 | 7.29e-4 | 1.06e-4 | 2.27e-5 | 1.83e-4 |
| HEALPix, pixel weights, `niter = 1` (default) | 3 | 2.93e-5 | 4.28e-6 | 9.29e-7 | 7.50e-6 |
| HEALPix, uniform weights, `niter = 3` | 7 | 1.34e-6 | 1.76e-7 | 6.00e-8 | 4.85e-7 |
| Gauss-Legendre, exact | 1 | 1.32e-14 | 5.18e-14 | 2.07e-13 | 8.56e-13 |

Other checks from the same environment (`results/speed_validation.json` and `results/thin_shells.json`):

- **Aliasing on the GL grid.** The lognormal transform creates power above `lmax`, which aliases onto the smaller GL grid. Over $\ell \in [20, 0.8\,\ell_{\max}]$ the GL convergence spectrum sits +0.04% (`nside = 256`) and +0.10% (`nside = 1024`) above HEALPix; in the top 10% of multipoles, +0.33% and +0.90%. `gl_oversample = 1.25` cuts the top-decile excess to +0.03% and +0.09% for about 10% more wall time (`results/bench_speed_1024.jsonl`).
- **Thin shells.** For UNIONS-like shells (54 shells 120 Mpc thick to $z = 3$, `lmax = 8192`, four source bins at $z = 0.5, 0.7, 0.9, 1.2$, 32 threads, `scripts/validate_thin_shells.py`), the convergence excess over HEALPix (`nside = 4096`) at $\ell \in [7500, 8192]$ is +6.76% to +8.63% at `gl_oversample = 1.0` (117.0 s), +0.66% to +0.72% at 1.25 (165.3 s), and −0.058% to −0.065% at 1.5 (204.6 s, against 219.3 s on HEALPix). For shells 150 Mpc thick or thinner at `lmax ≥ 4096`, use `gl_oversample = 1.5`.
- **Skewness.** Area-weighted GL shell and convergence skewness matches HEALPix within 0.0005 on all five shells at `nside = 256` and `1024`.
- **`float32`.** Convergence $a_{\ell m}$ match `float64` to $9.3 \times 10^{-8}$ relative L2 at `nside = 1024`; latent gradients to $1.3 \times 10^{-7}$.
- **Gradients.** At `nside = 256`, forward- and reverse-mode derivatives of a masked shear bandpower agree to $4.1 \times 10^{-14}$ (GL → HPX), and the amplitude derivative matches central finite differences to $9.0 \times 10^{-11}$.

![Shear quadrature error against nside, and Born convergence spectra on GL and HEALPix grids](../figures/speed_validation_accuracy.png)

*Left: shear error for each analysis against `nside`; the exact GL analysis sits at machine precision, ten orders of magnitude below GLASS's. Right: Born convergence spectrum on the GL grid relative to HEALPix at `nside = 1024`; the excess climbing to 1% near the band limit is lognormal aliasing, and `gl_oversample = 1.25` (gold) flattens it.*

![Convergence spectrum excess on Gauss-Legendre grids against HEALPix for 54 thin shells at lmax 8192](../figures/thin_shell_aliasing.png)

*54 shells 120 Mpc thick to $z = 3$ at `lmax = 8192`, lowest ($z = 0.5$, solid) and highest ($z = 1.2$, dashed) source bins. `gl_oversample = 1.0` aliases up to 9% in the top band (shaded, $\ell \in [7500, 8192]$); `gl_oversample = 1.5` removes it.*

For partial-sky output, `sht.alm2map_rings` synthesises only the rings a footprint needs, with less than $1.9 \times 10^{-12}$ error against full-sky synthesis.
At 8 threads it is 1.99× to 2.02× faster on a UNIONS-like northern cap ($\theta \le 60°$) and 1.48× to 1.53× on a Euclid-like Galactic cut ($|b| \ge 23°$), `nside` 1024 to 2048; at 32 threads the gains are 1.90× to 2.03× and 1.39× to 1.53×.

## Reproduce

From the repository root:

```bash
sbatch --account=<account> --cpus-per-task=32 --mem=128G --time=1:00:00 slurm/run.sh bash scripts/bench_speed.sh main   # results/bench_main_*.jsonl
sbatch --account=<account> --cpus-per-task=32 --mem=64G  --time=0:45:00 slurm/run.sh bash scripts/bench_speed.sh 1024   # also 2048, 4core
sbatch --account=<account> --cpus-per-task=32 --mem=160G --time=1:15:00 slurm/run.sh bash scripts/bench_speed.sh 4096
sbatch --account=<account> --cpus-per-task=32 --mem=180G --time=3:00:00 --export=ALL,FLASK_BIN=<flask> slurm/run.sh bash scripts/bench_speed.sh field_4096  # the field; also field_1024, field_2048
sbatch --account=<account> --cpus-per-task=64 --mem=200G --time=3:00:00 --export=ALL,FLASK_BIN=<flask> slurm/run.sh bash scripts/bench_speed.sh field_threads
sbatch --account=<account> --cpus-per-task=32 --mem=32G  --time=0:25:00 slurm/run.sh python scripts/validate_speed.py   # results/speed_validation.json
sbatch --account=<account> --cpus-per-task=32 --mem=128G --time=0:45:00 slurm/run.sh python scripts/validate_thin_shells.py  # results/thin_shells.json
sbatch --account=<account> --cpus-per-task=1  --mem=4G   --time=0:10:00 slurm/run.sh python scripts/plot_speed.py
```

Every case is pinned with `taskset` to as many cores as it has threads, so XLA's thread pool matches too; the `4core` set and the 4-thread part of `main` run inside a 32-core allocation.
