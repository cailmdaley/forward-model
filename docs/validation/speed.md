# Speed against GLASS

On 32 cores, `narcissus` makes a five-shell lensing realisation, from a random seed to a full-sky HEALPix shear map, 4.3× (`nside` 1024), 5.4× (`nside` 2048) and 4.5× (`nside` 4096) faster than GLASS; stopping at the shear harmonic coefficients in `float32` makes it 5.9×, 8.2× and 7.5× faster.
These ratios include drawing the random latents, which both codes must do; the fast modes cost no accuracy that matters, since the Gauss-Legendre internal grid recovers shear to $2 \times 10^{-13}$.

This is the speed headline for the repository; other pages link here rather than quote their own.

## The modes

A realisation draws white-noise latents, correlates them across shells, synthesises each matter shell, applies the lognormal transform, sums Born lensing, and converts convergence to shear.
The modes differ in where the shells live and where the chain stops:

| Mode | Matter shells on | Output | Shear analysis |
|---|---|---|---|
| HPX `pix1` | HEALPix | HEALPix shear map | pixel weights, `niter = 1` (3 transforms) |
| GL → HPX | Gauss-Legendre grid, `ntheta = lmax + 1` | HEALPix shear map | exact, 1 transform |
| GL → `alm` | Gauss-Legendre grid | shear $a_{\ell m}$, for [painting at galaxy positions](../tools/catalog.md) | exact, 1 transform |

Each mode runs in `float64` or `float32`.
GLASS runs its default: HEALPix shells, `healpy` shear with pixel weights and one pass.
In code, the internal grid is `lognormal_shells(..., grid="GL")` (the default is `grid="healpix"`); see [`lognormal`](../tools/lognormal.md) and [`lensing`](../tools/lensing.md).

## Head to head

Five correlated shells (`ncorr = 3`), `lmax = 2 nside`, spectra solved beforehand; one Narval AMD EPYC 7532 node; `ducc0 0.42.0` (built natively), `jax 0.12.1`, `jaxbind 1.3.1`, `glass 2026.5`, `healpy 1.19.0`.
Times are steady-state seconds per realisation (mean of 5 at `nside` 256 and 1024, 3 at 2048, 2 at 4096) after one compilation, each case in a fresh process.
"Given latents" starts from the white-noise latents; "with RNG" adds drawing them with `jax.random.normal`, so both codes start from a seed.
The "vs GLASS" column, and the headline, use "with RNG".

| `nside` | Threads | Mode | Given latents (s) | With RNG (s) | vs GLASS | `value_and_grad` (s) | Forward peak RSS (GiB) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 32 | GLASS | — | 2.378 | 1.00× | — | 1.33 |
| 1024 | 32 | HPX `pix1`, `f64` | 0.456 | 0.750 | 3.17× | 0.900 | 2.08 |
| 1024 | 32 | GL → HPX, `f64` | 0.253 | 0.556 | 4.27× | 0.493 | 1.86 |
| 1024 | 32 | GL → HPX, `f32` | 0.199 | 0.463 | 5.13× | 0.392 | 1.25 |
| 1024 | 32 | GL → `alm`, `f64` | 0.185 | 0.476 | 5.00× | 0.368 | 1.70 |
| 1024 | 32 | GL → `alm`, `f32` | 0.141 | 0.406 | 5.85× | 0.270 | 1.15 |
| 2048 | 32 | GLASS | — | 9.405 | 1.00× | — | 4.84 |
| 2048 | 32 | HPX `pix1`, `f64` | 2.241 | 2.859 | 3.29× | 4.870 | 7.11 |
| 2048 | 32 | GL → HPX, `f64` | 1.244 | 1.745 | 5.39× | 2.518 | 6.35 |
| 2048 | 32 | GL → HPX, `f32` | 1.091 | 1.501 | 6.27× | 2.091 | 3.92 |
| 2048 | 32 | GL → `alm`, `f64` | 0.898 | 1.368 | 6.88× | 1.810 | 5.74 |
| 2048 | 32 | GL → `alm`, `f32` | 0.707 | 1.144 | 8.22× | 1.388 | 3.58 |
| 4096 | 32 | GLASS | — | 44.821 | 1.00× | — | 18.76 |
| 4096 | 32 | HPX `pix1`, `f64` | 14.196 | 16.283 | 2.75× | 29.817 | 27.27 |
| 4096 | 32 | GL → HPX, `f64` | 7.616 | 10.042 | 4.46× | 14.921 | 24.26 |
| 4096 | 32 | GL → HPX, `f32` | 6.753 | 8.180 | 5.48× | 13.281 | 14.51 |
| 4096 | 32 | GL → `alm`, `f64` | 4.973 | 6.931 | 6.47× | 10.155 | 22.05 |
| 4096 | 32 | GL → `alm`, `f32` | 4.262 | 5.953 | 7.53× | 8.443 | 13.24 |
| 256 | 4 | GLASS | — | 0.164 | 1.00× | — | 0.21 |
| 256 | 4 | GL → HPX, `f64` | 0.045 | 0.064 | 2.56× | 0.089 | 0.83 |
| 1024 | 4 | GLASS | — | 3.799 | 1.00× | — | 1.31 |
| 1024 | 4 | GL → HPX, `f64` | 1.030 | 1.295 | 2.93× | 1.928 | 1.96 |

Drawing the latents is a large share of a realisation: 0.26 s to 0.30 s at `nside = 1024` (39% to 65% of the total), 0.41 s to 0.62 s at `nside = 2048` (22% to 38%) and 1.43 s to 2.43 s at `nside = 4096` (13% to 28%) on 32 threads.
Given the latents, the engine alone is 5.9× (GL → HPX `f64`, `nside = 4096`) to 16.9× (GL → `alm` `f32`, `nside = 1024`) faster than GLASS.
GLASS's own time varies between nodes of the same model (at `nside = 2048` on 32 threads, a second run measured 11.115 s against 9.405 s above), so read the ratios as ±15%.
Every case, including 8 threads and all 4-thread modes, is in `results/bench_main_*.jsonl` and `results/bench_speed_*.jsonl`.

![Wall time per realisation of each mode against GLASS at nside 1024 and 2048, 32 threads](../figures/speed_modes.png)

*Each bar is one realisation, split into the engine (solid) and drawing the latents (pale); the dashed line is GLASS. Each label gives the speedup given the latents and then including drawing them; the headline quotes the second.*

On 8 threads, the modes run 1.80× (HPX `pix1` `f64`, `nside = 2048`) to 6.70× (GL → `alm` `f32`, `nside = 4096`) faster than GLASS including RNG.
At `nside = 4096` on 32 threads, GL → HPX `f64` spends 3.62 s synthesising shells and applying the lognormal transform, 2.57 s on the final spin-2 HEALPix synthesis, 1.58 s drawing random numbers, 0.65 s on the convergence analysis, 0.52 s on Born summation and 0.50 s correlating latents; the final synthesis disappears when you paint shear at galaxy positions instead.
For streamed gradients at `nside = 4096` and beyond, see [scaling](scaling.md#gradients-and-shell-count).

![Wall time and peak memory per realisation against GLASS, nside 1024 to 4096, 8 and 32 threads](../figures/speed_head_to_head.png)

*Top: wall time per realisation, including random numbers, at 8 and 32 threads; every `narcissus` mode sits below GLASS (grey) at every resolution. Bottom left: reverse-mode gradient time. Bottom right: peak memory at 32 threads.*

Where GLASS is still ahead or close:

- **First realisation and spectrum solve at small `lmax`.** Cold compilation plus the first forward pass takes 0.53 s to 0.88 s at `nside = 1024`, 1.17 s to 2.77 s at `nside = 2048`, and 5.03 s to 14.94 s at `nside = 4096` (32 threads), so `narcissus` is ahead of GLASS from the first realisation at all three resolutions. On 4 threads the parallel `solve_gaussian_spectra` takes 1.63 s at `nside = 256` against GLASS's 1.13 s (mostly setup), and 2.31 s at `nside = 1024` against GLASS's 17.40 s (7.5× faster).
- **Forward memory in `float64`.** GL → HPX peaks at 1.86 GiB against GLASS's 1.33 GiB at `nside = 1024` (6.35 against 4.84 GiB at 2048; 24.26 against 18.76 GiB at 4096), and HPX `pix1` adds the expanded pixel-weight buffer (2.08, 7.11 and 27.27 GiB). In `float32`, both GL modes sit below GLASS at every resolution (1.25, 3.92 and 14.51 GiB for GL → HPX `f32`).

## Accuracy of the fast modes

Relative RMS error of shear recovered from a bandlimited convergence map, against the exact spin-2 answer (`lmax = 2 nside`, cosmological convergence spectrum; `ducc0 0.42.0`):

| Shear analysis | Transforms | `nside = 64` | `nside = 256` | `nside = 1024` | `nside = 1024`, within 10° of a pole |
|---|---:|---:|---:|---:|---:|
| HEALPix, pixel weights, `niter = 0` (GLASS) | 1 | 7.29e-4 | 1.06e-4 | 2.27e-5 | 1.83e-4 |
| HEALPix, pixel weights, `niter = 1` (default) | 3 | 2.93e-5 | 4.28e-6 | 9.29e-7 | 7.50e-6 |
| HEALPix, uniform weights, `niter = 3` | 7 | 1.34e-6 | 1.76e-7 | 6.00e-8 | 4.85e-7 |
| Gauss-Legendre, exact | 1 | 1.36e-14 | 5.04e-14 | 2.08e-13 | 9.24e-13 |

Other checks from the same environment (`results/speed_validation.json` and `results/thin_shells.json`):

- **Aliasing on the GL grid.** The lognormal transform creates power above `lmax`, which aliases onto the smaller GL grid. Over $\ell \in [20, 0.8\,\ell_{\max}]$ the GL convergence spectrum sits +0.04% (`nside = 256`) and +0.10% (`nside = 1024`) above HEALPix; in the top 10% of multipoles, +0.37% and +0.93%. `gl_oversample = 1.25` cuts the top-decile excess to +0.03% and +0.10% for 7% (32 threads) to 10% (8 threads) more wall time including RNG (`results/bench_speed_1024.jsonl`).
- **Thin shells.** For UNIONS-like shells (54 shells 120 Mpc thick to $z = 3$, `lmax = 8192`, four source bins at $z = 0.5, 0.7, 0.9, 1.2$, 32 threads, `scripts/validate_thin_shells.py`), the convergence excess over HEALPix (`nside = 4096`) at $\ell \in [7500, 8192]$ is +7.09% to +9.04% at `gl_oversample = 1.0` (118.6 s), +0.65% to +0.71% at 1.25 (146.3 s), and −0.059% to −0.066% at 1.5 (159.9 s, against 176.6 s on HEALPix). For shells 150 Mpc thick or thinner at `lmax ≥ 4096`, use `gl_oversample = 1.5`.
- **Skewness.** Area-weighted GL shell and convergence skewness matches HEALPix within 0.0006 on all five shells at `nside = 256` and `1024`.
- **`float32`.** Convergence $a_{\ell m}$ match `float64` to $9.3 \times 10^{-8}$ relative L2 at `nside = 1024`; latent gradients to $1.3 \times 10^{-7}$.
- **Gradients.** At `nside = 256`, forward- and reverse-mode derivatives of a masked shear bandpower agree to $5.0 \times 10^{-15}$ (GL → HPX), and the amplitude derivative matches central finite differences to $5.6 \times 10^{-11}$.

![Shear quadrature error against nside, and Born convergence spectra on GL and HEALPix grids](../figures/speed_validation_accuracy.png)

*Left: shear error for each analysis against `nside`; the exact GL analysis sits at machine precision, ten orders of magnitude below GLASS's. Right: Born convergence spectrum on the GL grid relative to HEALPix at `nside = 1024`; the excess climbing to 1% near the band limit is lognormal aliasing, and `gl_oversample = 1.25` (gold) flattens it.*

![Convergence spectrum excess on Gauss-Legendre grids against HEALPix for 54 thin shells at lmax 8192](../figures/thin_shell_aliasing.png)

*54 shells 120 Mpc thick to $z = 3$ at `lmax = 8192`, lowest ($z = 0.5$, solid) and highest ($z = 1.2$, dashed) source bins. `gl_oversample = 1.0` aliases up to 9% in the top band (shaded, $\ell \in [7500, 8192]$); `gl_oversample = 1.5` removes it.*

For partial-sky output, `sht.alm2map_rings` synthesises only the rings a footprint needs, with less than $1.9 \times 10^{-12}$ error against full-sky synthesis.
At 8 threads it is 1.98× to 2.00× faster on a UNIONS-like northern cap ($\theta \le 60°$) and 1.47× to 1.51× on a Euclid-like Galactic cut ($|b| \ge 23°$), `nside` 1024 to 2048; at 32 threads the gains are 1.92× to 1.99× and 1.34× to 1.41×.

## Reproduce

From the repository root:

```bash
sbatch --account=<account> --cpus-per-task=32 --mem=128G --time=1:00:00 slurm/run.sh bash scripts/bench_speed.sh main   # results/bench_main_*.jsonl
sbatch --account=<account> --cpus-per-task=32 --mem=64G  --time=0:45:00 slurm/run.sh bash scripts/bench_speed.sh 1024   # also 2048, 4core
sbatch --account=<account> --cpus-per-task=32 --mem=160G --time=1:15:00 slurm/run.sh bash scripts/bench_speed.sh 4096
sbatch --account=<account> --cpus-per-task=32 --mem=32G  --time=0:25:00 slurm/run.sh python scripts/validate_speed.py   # results/speed_validation.json
sbatch --account=<account> --cpus-per-task=32 --mem=128G --time=0:45:00 slurm/run.sh python scripts/validate_thin_shells.py  # results/thin_shells.json
sbatch --account=<account> --cpus-per-task=1  --mem=4G   --time=0:10:00 slurm/run.sh python scripts/plot_speed.py
```

The `4core` set and the 4-thread part of `main` pin 4 threads inside a 32-core allocation.
