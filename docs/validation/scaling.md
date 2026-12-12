# Scaling to `nside = 8192`

`ducc0` transforms are 1.4× to 2.3× faster than `healpy`'s at 64 threads, but most of what separates the two lightcone codes at high thread counts is elsewhere: GLASS generates harmonic coefficients, applies the lognormal transform and sums Born lensing in single-threaded NumPy, which takes 47% to 70% of its realisation time at 64 threads, while `narcissus` runs those stages in XLA at 6% to 14% of its time.
Reverse mode fits on one node up to `nside = 8192`: with checkpointed streaming Born lensing, a 20-shell gradient at `nside = 8192`, `lmax = 16384` peaks at 303 GiB.

The [speed page](speed.md) holds the current wall-time headline against GLASS.
This page measures how cost grows with resolution, thread count and shell count.

## Conditions

Narval AMD EPYC 7532 nodes (64 cores), one fresh process per measurement for clean peak memory (`VmHWM`); `ducc0 0.41.0`, `healpy 1.19.0`, `glass 2026.5`, `jax 0.11.1`, `jaxbind 1.3.1`.
`narcissus` ran with HEALPix matter shells and uniform-weight `niter = 3` shear analysis (7 transforms), which is slower than the current default (pixel weights, `niter = 1`, 3 transforms) and than the Gauss-Legendre grid.
Its end-to-end times below are therefore upper bounds on the current code.
`nside = 8192` uses `lmax = 8192` or `16384`; all other rows use `lmax = 2 nside`.

## Isolated transforms

Seconds per transform at 64 threads (peak memory in GiB):

| `nside` | `lmax` | spin-0 synthesis, `healpy` | spin-0 synthesis, `ducc0` | spin-2 synthesis, `healpy` | spin-2 synthesis, `ducc0` |
|---:|---:|---:|---:|---:|---:|
| 1024 | 2048 | 0.057 (0.4) | 0.034 (0.4) | 0.100 (0.7) | 0.053 (0.8) |
| 2048 | 4096 | 0.279 (1.2) | 0.119 (1.5) | 0.551 (2.1) | 0.241 (2.9) |
| 4096 | 8192 | 1.382 (4.1) | 0.706 (5.7) | 3.270 (7.8) | 1.450 (11.2) |
| 8192 | 8192 | 3.136 (11.3) | 1.612 (14.4) | 7.317 (22.3) | 3.310 (28.3) |
| 8192 | 16384 | 7.331 (15.4) | 5.312 (22.3) | 21.306 (30.2) | 10.773 (44.3) |

The adjoint transforms show the same pattern (spin-2 at `nside = 8192`, `lmax = 16384`: 10.63 s against 23.83 s).
`ducc0` holds about 1.4× more workspace memory.
`healpy`'s pixel-weight files stop at `nside = 4096`: at `nside = 8192` both codes must use ring or uniform weights with iteration, which is what `narcissus` falls back to when no pixel-weight file exists.

![Isolated transform times and thread scaling, healpy against ducc0](../figures/scaling_sht_and_threads.png)

*Isolated spherical harmonic transforms and their thread scaling. `ducc0` is below `healpy` at every resolution, by the largest factor for spin-2.*

## Where a realisation spends its time

Five correlated shells (`ncorr = 3`) on $z \in [0, 1.5]$, Born convergence, then shear; seconds per realisation at 64 threads.
"Non-SHT" is coefficient generation and correlation, the lognormal transform and Born summation.
`narcissus` times exclude drawing the latents on the host with NumPy, which adds 0.32 s, 1.26 s, 4.96 s, 4.90 s and 19.56 s down the rows.

| `nside` / `lmax` | GLASS total | GLASS non-SHT share | `narcissus` total | `narcissus` non-SHT share |
|---|---:|---:|---:|---:|
| 1024 / 2048 | 2.06 | 69.8% | 0.63 | 12.8% |
| 2048 / 4096 | 9.27 | 66.7% | 2.59 | 12.0% |
| 4096 / 8192 | 40.04 | 63.9% | 13.06 | 9.2% |
| 8192 / 8192 | 113.61 | 55.3% | 25.85 | 14.1% |
| 8192 / 16384 | 204.91 | 46.5% | 81.14 | 6.5% |

The single-threaded stages also set how each code scales.
From 8 to 64 threads, `narcissus` speeds up 3.6× at `nside = 2048`, 4.6× at `4096` and 5.1× at `8192` (`lmax = 16384`); GLASS speeds up 1.36× at `1024`, 1.80× at `4096` and 3.05× at `8192`.
The one-time Gaussian-spectrum solve for 14 shell pairs takes `narcissus` 5.74 s, 9.4 s, 19.3 s and 60.7 s at `lmax` 2048, 4096, 8192 and 16384 (64 threads); GLASS's solver is single-threaded (17.6 s at `lmax = 2048`).

![Share of realisation time per stage, and absolute SHT against non-SHT time, at 64 threads](../figures/scaling_stage_breakdown.png)

*Left: share of realisation time per stage, GLASS hatched, `narcissus` solid; GLASS's non-SHT stages (blue, orange, green) take most of its time, `narcissus`'s almost none. Right: absolute time split into transforms and the rest. The figure labels `narcissus` by an earlier package name.*

## Gradients and shell count

The loss is `0.5 * mean(gamma**2)` on the final shear map, differentiated with respect to all `(S, n_real)` latents at 64 threads.
"Streamed" is `lensing.stream_born_lensing`: Born summation inside a `jax.lax.scan` with a checkpoint per shell, so reverse mode holds one shell map at a time instead of all of them.

| `nside` / `lmax` | Shells | Mode | Forward (s) | `value_and_grad` (s) | Forward RSS (GiB) | Gradient RSS (GiB) |
|---|---:|---|---:|---:|---:|---:|
| 1024 / 2048 | 50 | streamed, `f64` | 3.23 | 9.05 | 5.9 | 15.0 |
| 2048 / 4096 | 50 | streamed, `f64` | 14.10 | 36.49 | 22.1 | 46.0 |
| 2048 / 4096 | 50 | streamed, `f32` | 10.15 | 27.12 | 15.8 | 23.6 |
| 4096 / 8192 | 5 | all shells held, `f64` | 13.23 | 30.78 | 17.9 | 54.9 |
| 4096 / 8192 | 5 | streamed, `f64` | 13.09 | 29.50 | 16.8 | 23.4 |
| 4096 / 8192 | 20 | streamed, `f64` | 31.24 | 82.42 | 40.7 | 76.1 |
| 4096 / 8192 | 20 | streamed, `f32` | 25.88 | 66.79 | 21.7 | 39.4 |
| 8192 / 16384 | 5 | all shells held, `f64` | 81.98 | 186.28 | 70.2 | 217.8 |
| 8192 / 16384 | 5 | streamed, `f64` | 82.80 | 192.50 | 65.7 | 91.8 |
| 8192 / 16384 | 20 | streamed, `f64` | 191.78 | 510.33 | 161.5 | 302.6 |

A gradient costs 2.2× to 2.8× a forward pass, and checkpointing adds almost no time.
With the current SHT binding on 32 threads, the 20-shell streamed gradient at `nside = 4096` takes 114.0 s and 79.2 GiB on HEALPix shells in `float64`, and 62.1 s and 74.2 GiB (`float64`) or 49.9 s and 38.3 GiB (`float32`) on the Gauss-Legendre grid (`results/bench_main_stream_4096.jsonl`, reproduced by `bash scripts/bench_speed.sh main`).
Streamed gradient memory grows linearly with shell count: 5.8 GiB + 3.51 GiB per shell at `nside = 4096` and 21.5 GiB + 14.05 GiB per shell at `nside = 8192`, `lmax = 16384`, in `float64`; `float32` halves the slope.
Extrapolating, 50 shells at `nside = 8192` would need about 724 GiB in `float64` and 365 GiB in `float32` (not measured), which fits a Narval large-memory node.

![Reverse-mode peak memory against shell count, and forward against gradient time](../figures/scaling_grad_memory.png)

*Left: gradient peak memory against shell count; follow the solid streamed curves, which grow linearly and stay under a standard node (249 GiB) up to `nside = 4096`. The dashed "standard" curves come from a latent-correlation step the code no longer uses. Right: forward and gradient time at five shells; the gradient costs 2.3× to 2.5× the forward pass.*

## Reproduce

From the repository root; the sweeps write `results/scale_*.jsonl`, and the plot script collects them into `results/scaling_summary.json`:

```bash
sbatch --account=<account> --cpus-per-task=64 --mem=240G --time=2:00:00 slurm/run.sh bash scripts/bench_scaling.sh base
sbatch --account=<account> --cpus-per-task=64 --mem=480G --time=2:30:00 slurm/run.sh bash scripts/bench_scaling.sh 8192
sbatch --account=<account> --cpus-per-task=1  --mem=4G   --time=0:10:00 slurm/run.sh python scripts/plot_scaling.py
```

The `nside = 8192` gradient cases with 20 or more shells need about 1400G on a large-memory node.
