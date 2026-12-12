# Speed against GLASS

On 32 cores, `narcissus` makes a five-shell lensing realisation, from a random seed to a full-sky HEALPix shear map, 6.5× (`nside` 1024) and 5.7× (`nside` 2048) faster than GLASS; stopping at the shear harmonic coefficients in `float32` makes it 9.2× and 10.2× faster.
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

Five correlated shells (`ncorr = 3`), `lmax = 2 nside`, spectra solved beforehand; one Narval AMD EPYC 7532 node; `ducc0 0.41.0` (Alliance wheel), `jax 0.11.1`, `jaxbind 1.3.1`, `glass 2026.5`, `healpy 1.19.0`.
Times are steady-state seconds per realisation (mean of 5, or 3 at `nside = 2048`) after one compilation, each case in a fresh process.
"Given latents" starts from the white-noise latents; "with RNG" adds drawing them with `jax.random.normal`, so both codes start from a seed.
The "vs GLASS" column, and the headline, use "with RNG".

| `nside` | Threads | Mode | Given latents (s) | With RNG (s) | vs GLASS | `value_and_grad` (s) | Forward peak RSS (GiB) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 32 | GLASS | — | 2.871 | 1.00× | — | 1.33 |
| 1024 | 32 | HPX `pix1`, `f64` | 0.424 | 0.644 | 4.46× | 0.994 | 2.26 |
| 1024 | 32 | GL → HPX, `f64` | 0.245 | 0.440 | 6.53× | 0.589 | 1.80 |
| 1024 | 32 | GL → HPX, `f32` | 0.189 | 0.371 | 7.74× | 0.445 | 1.33 |
| 1024 | 32 | GL → `alm`, `f64` | 0.176 | 0.364 | 7.89× | 0.448 | 1.59 |
| 1024 | 32 | GL → `alm`, `f32` | 0.146 | 0.314 | 9.15× | 0.348 | 1.23 |
| 2048 | 32 | GLASS | — | 10.026 | 1.00× | — | 4.85 |
| 2048 | 32 | HPX `pix1`, `f64` | 2.091 | 2.704 | 3.71× | 5.137 | 7.13 |
| 2048 | 32 | GL → HPX, `f64` | 1.156 | 1.756 | 5.71× | 2.804 | 5.24 |
| 2048 | 32 | GL → HPX, `f32` | 0.929 | 1.384 | 7.25× | 2.250 | 3.43 |
| 2048 | 32 | GL → `alm`, `f64` | 0.747 | 1.337 | 7.50× | 1.896 | 4.47 |
| 2048 | 32 | GL → `alm`, `f32` | 0.578 | 0.980 | 10.23× | 1.511 | 3.03 |
| 256 | 4 | GLASS | — | 0.185 | 1.00× | — | 0.21 |
| 256 | 4 | GL → HPX, `f64` | 0.047 | 0.065 | 2.84× | 0.102 | 0.77 |
| 1024 | 4 | GLASS | — | 3.698 | 1.00× | — | 1.31 |
| 1024 | 4 | GL → HPX, `f64` | 0.952 | 1.160 | 3.19× | 2.087 | 1.86 |

Drawing the latents is now a large part of a realisation: 0.17 s to 0.22 s at `nside = 1024` and 0.40 s to 0.61 s at `nside = 2048` on 32 threads, 23% to 54% of the total.
Given the latents, the engine alone is 8.7× (GL → HPX `f64`, `nside = 2048`) to 19.7× (GL → `alm` `f32`, `nside = 1024`) faster than GLASS.
GLASS's own time varies between runs on the same hardware (a separate 32-thread run measured 2.461 s at `nside = 1024`), so read the ratios as ±15%.
Every case, including the other 4-thread modes, is in `results/bench_main_4core.jsonl` and `results/bench_main_32core.jsonl`.

![Wall time per realisation of each mode against GLASS at nside 1024 and 2048, 32 threads](../figures/speed_modes.png)

*Each bar is one realisation, split into the engine (solid) and drawing the latents (pale); the dashed line is GLASS. Each label gives the speedup given the latents and then including drawing them; the headline quotes the second.*

Where GLASS is still ahead:

- **One realisation.** XLA compilation costs 3.5 s to 4.2 s at `nside = 1024` and 12.6 s to 15.7 s at `nside = 2048` (32 threads). A single GL → HPX `f64` realisation at `nside = 2048` takes 14.8 s (13.06 s + 1.76 s) against GLASS's 10.03 s; `narcissus` is ahead from the second realisation.
- **Forward memory in `float64`.** GL → HPX peaks at 1.80 GiB against GLASS's 1.33 GiB at `nside = 1024` (5.24 against 4.85 GiB at 2048), and HPX `pix1` adds the expanded pixel-weight buffer (7.13 GiB at 2048). In `float32`, GL → HPX matches GLASS at 1024 and is below it at 2048; GL → `alm` `f32` is below it at both.
- **Spectrum solve at small `lmax`.** On 4 threads `solve_gaussian_spectra` took 3.84 s at `nside = 256`, mostly compilation, against GLASS's 1.37 s; at `nside = 1024` it took 5.71 s against 17.36 s. These solves were serial; the eager solve now runs shell pairs in parallel threads ([`lognormal`](../tools/lognormal.md)).

## Larger maps and fewer threads

`nside = 4096` and 8 threads were measured in a separate sweep (`results/bench_speed_*.jsonl`) with `ducc0 0.42.0` built natively and an SHT binding that packed complex $a_{\ell m}$ into real arrays; at `nside` 1024 and 2048 on 32 threads its `narcissus` times with RNG are 1.0× to 1.5× those in the table above, so read its numbers as upper bounds on the current code.
At `nside = 4096` on 32 threads, GL → HPX `f64` was 5.04× and GL → `alm` `f32` 8.26× faster than GLASS's 50.48 s, including RNG, and ahead from the first realisation (43.0 s with compilation).
On 8 threads the modes gave 1.69× (HPX `pix1`, `nside = 4096`) to 7.32× (GL → `alm` `f32`, `nside = 2048`).
GL → HPX `f64` at `nside = 4096` spent 4.51 s synthesising shells and applying the lognormal transform, 3.12 s on the final spin-2 HEALPix synthesis, 1.31 s drawing random numbers and 0.79 s on the convergence analysis; the final synthesis disappears when you paint shear at galaxy positions instead.
For streamed gradients at `nside = 4096` and beyond, see [scaling](scaling.md#gradients-and-shell-count).

![Wall time and peak memory per realisation against GLASS, nside 1024 to 4096, 8 and 32 threads](../figures/speed_head_to_head.png)

*The separate sweep. Top: wall time per realisation, including random numbers, at 8 and 32 threads; every `narcissus` mode sits below GLASS (grey) at every resolution. Bottom left: reverse-mode gradient time. Bottom right: peak memory at 32 threads.*

## Accuracy of the fast modes

Relative RMS error of shear recovered from a bandlimited convergence map, against the exact spin-2 answer (`lmax = 2 nside`, cosmological convergence spectrum; `ducc0 0.42.0`):

| Shear analysis | Transforms | `nside = 64` | `nside = 256` | `nside = 1024` | `nside = 1024`, within 10° of a pole |
|---|---:|---:|---:|---:|---:|
| HEALPix, pixel weights, `niter = 0` (GLASS) | 1 | 7.29e-4 | 1.06e-4 | 2.27e-5 | 1.83e-4 |
| HEALPix, pixel weights, `niter = 1` (default) | 3 | 2.93e-5 | 4.28e-6 | 9.29e-7 | 7.50e-6 |
| HEALPix, uniform weights, `niter = 3` | 7 | 1.34e-6 | 1.76e-7 | 6.00e-8 | 4.85e-7 |
| Gauss-Legendre, exact | 1 | 1.36e-14 | 5.04e-14 | 2.08e-13 | 9.24e-13 |

Other checks from the same run:

- **Aliasing on the GL grid.** The lognormal transform creates power above `lmax`, which aliases onto the smaller GL grid. Over $\ell \in [20, 0.8\,\ell_{\max}]$ the GL convergence spectrum sits +0.04% (`nside = 256`) and +0.10% (`nside = 1024`) above HEALPix; in the top 10% of multipoles, +0.37% and +0.93%. `gl_oversample = 1.25` cuts the top-decile excess to +0.03% and +0.10% for 7% (8 threads) to 13% (32 threads) more forward time.
- **Thin shells.** For UNIONS-like shells (54 shells 120 Mpc thick, `lmax = 8192`, Nibi, 32 threads) the excess at $\ell \in [7500, 8192]$ is +7.6% to +9.5% at `gl_oversample = 1.0`, +0.61% to +0.70% at 1.25, and −0.055% at 1.5 (34.7 s of transforms against 537.4 s for GLASS). Reported, not re-derived: no file in `results/` holds this run. For shells 150 Mpc thick or thinner at `lmax ≥ 4096`, use `gl_oversample = 1.5`.
- **Skewness.** Area-weighted GL shell and convergence skewness matches HEALPix within 0.0006 on all five shells at `nside = 256` and `1024`.
- **`float32`.** Convergence $a_{\ell m}$ match `float64` to $1.6 \times 10^{-7}$ relative L2 at `nside = 1024`; latent gradients to $2.7 \times 10^{-7}$.
- **Gradients.** At `nside = 256`, forward- and reverse-mode derivatives of a masked shear bandpower agree to $1.3 \times 10^{-14}$ (GL → HPX), and the amplitude derivative matches central finite differences to $4.1 \times 10^{-11}$.

![Shear quadrature error against nside, and Born convergence spectra on GL and HEALPix grids](../figures/speed_validation_accuracy.png)

*Left: shear error for each analysis against `nside`; the exact GL analysis sits at machine precision, ten orders of magnitude below GLASS's. Right: Born convergence spectrum on the GL grid relative to HEALPix at `nside = 1024`; the excess climbing to 1% near the band limit is lognormal aliasing, and `gl_oversample = 1.25` (green) flattens it.*

For partial-sky output, `sht.alm2map_rings` synthesises only the rings a footprint needs, with less than $2 \times 10^{-12}$ error against full-sky synthesis.
At 8 threads it is 1.71× to 1.82× faster on a UNIONS-like northern cap ($\theta \le 60°$) and 1.36× to 1.46× on a Euclid-like Galactic cut ($|b| \ge 23°$), `nside` 1024 to 2048; at 32 threads the gains are 1.37× to 1.60× and 1.18× to 1.35×.

## Reproduce

From the repository root:

```bash
sbatch --account=<account> --cpus-per-task=32 --mem=128G --time=1:00:00 slurm/run.sh bash scripts/bench_speed.sh main   # results/bench_main_*.jsonl
sbatch --account=<account> --cpus-per-task=32 --mem=64G  --time=0:45:00 slurm/run.sh bash scripts/bench_speed.sh 1024   # also 2048, 4core
sbatch --account=<account> --cpus-per-task=32 --mem=160G --time=0:45:00 slurm/run.sh bash scripts/bench_speed.sh 4096
sbatch --account=<account> --cpus-per-task=32 --mem=32G  --time=0:25:00 slurm/run.sh python scripts/validate_speed.py   # results/speed_validation.json
sbatch --account=<account> --cpus-per-task=1  --mem=4G   --time=0:10:00 slurm/run.sh python scripts/plot_speed.py
```

The `4core` set and the 4-thread part of `main` pin 4 threads inside a 32-core allocation.
