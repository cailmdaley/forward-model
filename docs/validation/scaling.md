# Scaling to `nside` 8192

`ducc0` transforms are 1.4× to 2.5× faster than `healpy`'s at 64 threads, but most of what separates the two lightcone codes at high thread counts is elsewhere: GLASS generates harmonic coefficients, applies the lognormal transform and sums Born lensing in single-threaded NumPy, which takes 46% to 69% of its realisation time at 64 threads, while `narcissus` runs those stages in XLA at 7% to 21% of its time.
Reverse mode fits on one node up to `nside` 8192: with checkpointed streaming Born lensing, a 20-shell gradient at `nside` 8192, `lmax` 16384 peaks at 410 GiB in `float64` and 209 GiB in `float32`, and a 50-shell gradient in `float32` peaks at 509 GiB.

The [speed page](speed.md) holds the current wall-time headline against GLASS.
This page measures how cost grows with resolution, thread count and shell count.

## Conditions

Narval AMD EPYC 7532 nodes (64 cores), one fresh process per measurement for clean peak memory (`VmHWM`); `ducc0 0.42.0` (built natively), `healpy 1.19.0`, `glass 2026.5`, `jax 0.12.1`, `jaxbind 1.3.1`.
`narcissus` runs with HEALPix matter shells and its default shear analysis: pixel weights with `niter = 1` (3 transforms) up to `nside` 4096, and uniform weights with `niter = 3` at `nside` 8192 where no pixel-weight file exists.
`nside` 8192 uses `lmax` 8192 or 16384; all other rows use `lmax = 2 nside`.

## Isolated transforms

Seconds per transform at 64 threads (peak memory in GiB):

| `nside` | `lmax` | spin-0 synthesis, `healpy` | spin-0 synthesis, `ducc0` | spin-2 synthesis, `healpy` | spin-2 synthesis, `ducc0` |
|---:|---:|---:|---:|---:|---:|
| 1024 | 2048 | 0.058 (0.4) | 0.028 (0.4) | 0.101 (0.6) | 0.053 (0.8) |
| 2048 | 4096 | 0.275 (1.2) | 0.116 (1.5) | 0.536 (2.1) | 0.245 (2.8) |
| 4096 | 8192 | 1.233 (4.1) | 0.726 (5.7) | 3.128 (7.8) | 1.460 (11.2) |
| 8192 | 8192 | 3.259 (13.4) | 1.530 (16.8) | 7.842 (26.4) | 3.080 (33.3) |
| 8192 | 16384 | 7.150 (15.4) | 5.194 (22.3) | 20.380 (30.2) | 10.626 (44.4) |

The adjoint transforms show the same pattern (spin-2 at `nside` 8192, `lmax` 16384: 10.38 s against 22.89 s).
`ducc0` holds about 1.4× more workspace memory.
`healpy`'s pixel-weight files stop at `nside` 4096: at `nside` 8192 both codes fall back to ring or uniform weights with iteration.

![Isolated transform times and thread scaling, healpy against ducc0](../figures/scaling_sht_and_threads.png)

*Isolated spherical harmonic transforms and their thread scaling. `ducc0` is below `healpy` at every resolution, by the largest factor for spin-2.*

## Where a realisation spends its time

Five correlated shells (`ncorr = 3`) on $z \in [0, 1.5]$, Born convergence, then shear; seconds per realisation at 64 threads.
"Non-SHT" is coefficient generation and correlation, the lognormal transform and Born summation.
`narcissus` times exclude drawing the latents on the host with NumPy, which adds 0.33 s, 1.24 s, 4.94 s, 4.94 s and 21.26 s down the rows.

| `nside` / `lmax` | GLASS total | GLASS non-SHT share | `narcissus` total | `narcissus` non-SHT share |
|---|---:|---:|---:|---:|
| 1024 / 2048 | 2.03 | 69.2% | 0.34 | 21.4% |
| 2048 / 4096 | 9.06 | 66.1% | 1.41 | 18.7% |
| 4096 / 8192 | 37.47 | 62.9% | 8.02 | 14.7% |
| 8192 / 8192 | 131.69 | 57.8% | 23.49 | 14.5% |
| 8192 / 16384 | 204.79 | 45.9% | 76.89 | 6.8% |

The single-threaded stages also set how each code scales.
From 8 to 64 threads, `narcissus` speeds up 3.6× at `nside` 1024, 4.6× at 2048, 5.4× at 4096 and 6.2× at 8192 (`lmax` 16384); GLASS speeds up 1.38× at 1024, 1.53× at 2048, 1.95× at 4096 and 3.22× at 8192.
The one-time parallel Gaussian-spectrum solve for 14 shell pairs takes `narcissus` 2.20 s, 2.30 s, 3.99 s and 22.52 s at `lmax` 2048, 4096, 8192 and 16384 (64 threads); GLASS's solver is single-threaded (17.56 s at `lmax` 2048).

![Share of realisation time per stage, and absolute SHT against non-SHT time, at 64 threads](../figures/scaling_stage_breakdown.png)

*Left: share of realisation time per stage, GLASS hatched, `narcissus` solid; GLASS's non-SHT stages take most of its time, `narcissus`'s a small fraction. Right: absolute SHT and non-SHT wall times side by side at 64 threads, with total speedup above each group.*

## Gradients and shell count

The loss is `0.5 * mean(gamma**2)` on the final shear map, differentiated with respect to all `(S, n_real)` latents at 64 threads.
"Streamed" is `lensing.stream_born_lensing`: Born summation inside a checkpointed `jax.lax.scan` over shells, which avoids holding all `(S, npix)` shell maps in the forward pass.

| `nside` / `lmax` | Shells | Mode | Forward (s) | `value_and_grad` (s) | Forward RSS (GiB) | Gradient RSS (GiB) |
|---|---:|---|---:|---:|---:|---:|
| 1024 / 2048 | 50 | streamed, `f64` | 2.33 | 7.40 | 5.9 | 16.6 |
| 2048 / 4096 | 50 | streamed, `f64` | 10.12 | 27.60 | 22.3 | 64.6 |
| 2048 / 4096 | 50 | streamed, `f32` | 7.76 | 19.69 | 11.8 | 33.0 |
| 4096 / 8192 | 5 | all shells held, `f64` | 8.40 | 17.65 | 22.5 | 32.8 |
| 4096 / 8192 | 5 | streamed, `f64` | 7.60 | 18.18 | 18.3 | 30.8 |
| 4096 / 8192 | 20 | all shells held, `f64` | 24.03 | 46.39 | 60.6 | 95.8 |
| 4096 / 8192 | 20 | streamed, `f64` | 23.54 | 57.97 | 42.1 | 105.9 |
| 4096 / 8192 | 20 | streamed, `f32` | 19.42 | 43.80 | 22.9 | 54.8 |
| 4096 / 8192 | 50 | streamed, `f64` | 52.39 | 130.09 | 87.5 | 256.4 |
| 4096 / 8192 | 50 | streamed, `f32` | 44.38 | 102.06 | 45.7 | 130.2 |
| 8192 / 16384 | 5 | all shells held, `f64` | 78.42 | 159.30 | 70.8 | 102.8 |
| 8192 / 16384 | 5 | streamed, `f64` | 72.40 | 156.02 | 59.7 | 110.3 |
| 8192 / 16384 | 5 | streamed, `f32` | 67.24 | 139.94 | 32.7 | 58.8 |
| 8192 / 16384 | 20 | streamed, `f64` | 169.44 | 379.01 | 154.9 | 410.0 |
| 8192 / 16384 | 20 | streamed, `f32` | 148.83 | 316.83 | 80.8 | 208.9 |
| 8192 / 16384 | 50 | streamed, `f32` | 317.96 | 673.68 | 171.7 | 508.9 |

A gradient costs 2.1× to 2.7× a forward pass (3.2× at 50 shells, `nside` 1024).
Streaming cuts forward peak memory substantially (42.1 GiB against 60.6 GiB at 20 shells, `nside` 4096).
In reverse mode, `jax.lax.scan` saves the running convergence carry at every shell step, so streamed and all-shells-held gradient memory are close (105.9 GiB against 95.8 GiB at 20 shells, `nside` 4096) while checkpointing adds roughly 25% wall time for re-synthesis.
On 32 threads, the 20-shell streamed gradient at `nside` 4096 takes 102.6 s and 105.9 GiB on HEALPix shells in `float64`, and 64.1 s and 93.4 GiB (`float64`) or 43.2 s and 47.8 GiB (`float32`) on the Gauss-Legendre grid (`results/bench_main_stream_4096.jsonl`, reproduced by `bash scripts/bench_speed.sh main`).
Streamed gradient memory grows linearly with shell count: 5.7 GiB + 5.01 GiB per shell at `nside` 4096 (`lmax` 8192) and 10.4 GiB + 19.98 GiB per shell at `nside` 8192 (`lmax` 16384) in `float64`; `float32` halves the slope (2.51 GiB and 10.00 GiB per shell).
At 50 shells, `nside` 8192 fits on a 512 GiB allocation in `float32` (508.9 GiB measured) and extrapolates to about 1010 GiB in `float64` (within a 2 TiB `cpularge` node).

![Reverse-mode peak memory against shell count, and forward against gradient time](../figures/scaling_grad_memory.png)

*Left: reverse-mode peak memory against shell count for current code. Streamed `float32` stays under a standard Narval node (249 GiB) up to 50 shells at `nside` 4096 and 20 shells at `nside` 8192. Right: forward and reverse-mode wall time at five shells; the streamed `float64` gradient costs 2.15× to 2.59× the forward pass.*

## Reproduce

From the repository root; the sweeps write `results/scale_*.jsonl`, and the plot script collects them into `results/scaling_summary.json`:

```bash
sbatch --account=<account> --cpus-per-task=64 --mem=240G --time=2:00:00 slurm/run.sh bash scripts/bench_scaling.sh base
sbatch --account=<account> --cpus-per-task=64 --mem=480G --time=3:00:00 slurm/run.sh bash scripts/bench_scaling.sh 8192_stages
sbatch --account=<account> --cpus-per-task=64 --mem=1400G --time=2:00:00 slurm/run.sh bash scripts/bench_scaling.sh 8192_grad
sbatch --account=<account> --cpus-per-task=1  --mem=4G   --time=0:10:00 slurm/run.sh python scripts/plot_scaling.py
```
