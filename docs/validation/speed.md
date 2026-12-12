# Speed against GLASS

On 32 cores, `narcissus` makes a five-shell lensing realisation, from random numbers to a full-sky HEALPix shear map, 4.4× to 5.0× faster than GLASS at `nside` 1024 to 4096; stopping at the shear harmonic coefficients in `float32` makes it 6.9× to 8.3× faster.
The fast modes cost no accuracy that matters: the Gauss-Legendre internal grid recovers shear to $2 \times 10^{-13}$, and its one approximation, aliasing of lognormal power near the band limit, is controlled by one oversampling parameter.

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

Five correlated shells (`ncorr = 3`), `lmax = 2 nside`, spectra solved beforehand, Narval AMD EPYC 7532 nodes, `ducc0 0.42.0` built natively, `jax 0.11.1`, `glass 2026.5`, `healpy 1.19.0`.
Times are steady-state seconds per realisation after one compilation, each case in a fresh process.
"Fwd + RNG" includes drawing the latents with `jax.random.normal`, so both codes start from a seed; speedups use it.

| `nside` | Threads | Mode | Fwd + RNG (s) | vs GLASS | `value_and_grad` (s) | Fwd peak RSS (GiB) |
|---:|---:|---|---:|---:|---:|---:|
| 1024 | 32 | GLASS | 2.461 | 1.00× | — | 1.33 |
| 1024 | 32 | HPX `pix1`, `f64` | 0.797 | 3.09× | 1.506 | 2.33 |
| 1024 | 32 | GL → HPX, `f64` | 0.563 | 4.37× | 0.915 | 1.86 |
| 1024 | 32 | GL → `alm`, `f32` | 0.355 | 6.93× | 0.413 | 1.55 |
| 2048 | 32 | GLASS | 9.790 | 1.00× | — | 4.84 |
| 2048 | 32 | HPX `pix1`, `f64` | 3.358 | 2.92× | 7.655 | 7.43 |
| 2048 | 32 | GL → HPX, `f64` | 2.230 | 4.39× | 3.732 | 5.55 |
| 2048 | 32 | GL → `alm`, `f32` | 1.259 | 7.78× | 2.009 | 3.07 |
| 4096 | 32 | GLASS | 50.480 | 1.00× | — | 18.76 |
| 4096 | 32 | HPX `pix1`, `f64` | 17.838 | 2.83× | 38.393 | 28.26 |
| 4096 | 32 | GL → HPX, `f64` | 10.011 | 5.04× | 20.322 | 20.53 |
| 4096 | 32 | GL → `alm`, `f32` | 6.112 | 8.26× | 10.020 | 10.86 |

On 8 threads the same modes give 1.69× (HPX `pix1`, `nside = 4096`) to 7.32× (GL → `alm` `f32`, `nside = 2048`).
On 4 threads, GL → HPX `f64` is 2.9× faster than GLASS at `nside = 256` (0.067 s against 0.193 s) and 2.8× at `nside = 1024` (1.313 s against 3.732 s).
Every case, including `f64` `alm` output and `f32` HEALPix output, is in `results/bench_speed_*.jsonl`.

![Wall time and peak memory per realisation against GLASS, nside 1024 to 4096, 8 and 32 threads](../figures/speed_head_to_head.png)

*Top: wall time per realisation, including random numbers, at 8 and 32 threads; every `narcissus` mode sits below GLASS (grey) at every resolution. Bottom left: reverse-mode gradient time. Bottom right: peak memory at 32 threads; GL → HPX sits slightly above GLASS in `float64` and below it in `float32`. (The figure labels `narcissus` by its former name, `fwdmodel`.)*

Where GLASS is still ahead:

- **One realisation at `nside ≤ 2048`.** XLA compilation costs 3.5 s to 4.4 s at `nside = 1024` and 13 s to 16 s at `nside = 2048` (32 threads). A single realisation at `nside = 2048` takes 15.7 s (13.45 s + 2.23 s) against GLASS's 9.79 s; `narcissus` is ahead from the second realisation. At `nside = 4096` it is ahead from the first (43.0 s against 50.5 s).
- **Forward memory in `float64` with HEALPix output.** GL → HPX peaks at 1.86 GiB against 1.33 GiB at `nside = 1024`, and HPX `pix1` adds the expanded pixel-weight buffer (28.26 GiB at `nside = 4096`). `float32` or `alm` output drops below GLASS.
- **Spectrum solve at small `lmax`.** `solve_gaussian_spectra` takes 3.74 s at `nside = 256` (4 threads, mostly compilation) against GLASS's 1.14 s; at `nside = 1024` it takes 5.47 s against 17.42 s.

At `nside = 4096` and 32 threads, GL → HPX `f64` spends 4.51 s synthesising shells and applying the lognormal transform, 3.12 s on the final spin-2 HEALPix synthesis, 1.31 s drawing random numbers, and 0.79 s on the convergence analysis (`stages` in `results/bench_speed_4096_nt32.jsonl`).
The final synthesis disappears when you paint shear at galaxy positions instead of making a map.

## Accuracy of the fast modes

Relative RMS error of shear recovered from a bandlimited convergence map, against the exact spin-2 answer (`lmax = 2 nside`, cosmological convergence spectrum):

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

From the repository root; the sweeps write `results/bench_speed_<set>.jsonl`:

```bash
sbatch --account=<account> --cpus-per-task=32 --mem=64G  --time=0:45:00 slurm/run.sh bash scripts/bench_speed.sh 1024   # also 2048, 4core
sbatch --account=<account> --cpus-per-task=32 --mem=160G --time=0:45:00 slurm/run.sh bash scripts/bench_speed.sh 4096
sbatch --account=<account> --cpus-per-task=32 --mem=32G  --time=0:25:00 slurm/run.sh python scripts/validate_speed.py   # results/speed_validation.json
sbatch --account=<account> --cpus-per-task=1  --mem=4G   --time=0:10:00 slurm/run.sh python scripts/plot_speed.py
```

The `4core` set pins 4 threads inside a 32-core allocation.
