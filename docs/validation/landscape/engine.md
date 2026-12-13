# Lightcone engines and spherical harmonic transforms: the field

`narcissus` against every full-sky lognormal or Gaussian mock maker we could install and every spherical harmonic transform library, on the same Narval nodes, at the same problem size, steady state after compilation.
On a 32-core CPU node, `narcissus` goes from a random seed to a full-sky HEALPix shear map 6.6 to 8.0 times faster than GLASS at `nside` 1024 to 4096; stopping at the shear harmonic coefficients in `float32` and streaming the shells, it is 11 to 14 times faster in 26% to 46% of GLASS's memory.
A hand-built `healpy` pipeline is 1.15 to 1.3 times faster than GLASS and FLASK 1.5 to 1.8 times slower (it writes five planes); codes that build the lightcone in a 3D box (CoLoRe, `jax-fli`) need 300 to 650 times longer than `narcissus` for a map at `nside` 1024 and still keep the convergence power only up to $\ell \approx 350$ to 700.
`ducc0`, which `narcissus` uses, is the fastest CPU transform library except on Gauss-Legendre grids, where SHTns ties or beats it by up to 1.5 times; on an A100, SHTns is 2.1 times faster than `ducc0` on 32 cores at `lmax = 8192`, and `narcissus` can now use it.
Every row is in `results/landscape/engine.json`; the [speed page](../speed.md) holds the headline in prose.

![Wall time, peak memory, transform time and angular resolution of every code](../../figures/landscape_engine.png)

*(a) Seed to HEALPix shear map, five correlated lognormal shells to $z = 1.5$, `lmax = 2 nside`, 32 threads: every `narcissus` mode sits below GLASS, `healpy` and FLASK at every resolution. (b) Peak memory: `narcissus` in `float32` and streamed is the leanest; in `float64` it is level with GLASS and above the `healpy` pipeline. (c) Spin-0 synthesis time against band limit: `ducc0` and SHTns lead on CPUs, SHTns on an A100 leads overall, `s2fft` is two to three orders of magnitude slower. (d) Convergence power of the 3D-box codes against linear theory (`lmax = 2 nside`): CoLoRe loses half the power by $\ell \approx 280$ to 680 depending on its grid; `jax-fli`'s particle shot noise doubles it above $\ell \approx 120$ ($256^3$) and 350 ($512^3$).*

## The lightcone, seed to shear

The problem is the one on the [speed page](../speed.md): five correlated lognormal matter shells on $z \in [0, 1.5]$ (`ncorr = 3`, spectra solved beforehand), Born convergence at the last shell plane, shear on a HEALPix map at `lmax = 2 nside`.
Each code runs on one node in one job per resolution, so ratios do not mix nodes (GLASS's own time varies by up to 1.8 times between nodes of the same model: 27.9 s and 50.7 s at `nside = 4096`).
Times are seconds per realisation including drawing the random numbers; memory is the process's peak resident set (`VmHWM`), in GiB.

| Code, mode | `nside` 1024 | | `nside` 2048 | | `nside` 4096 | |
|---|---:|---:|---:|---:|---:|---:|
| | **s** | **GiB** | **s** | **GiB** | **s** | **GiB** |
| GLASS 2026.5 (NumPy, `healpy` transforms) | 2.35 | 1.34 | 10.46 | 4.85 | 50.71 | 18.77 |
| GLASS with JAX arrays | 4.6 | 2.4 | 1019 | — | — | — |
| `healpy` pipeline (`synalm`, `alm2map`, `exp`, Born, `alm2map_spin`) | 1.81 | 1.06 | 9.12 | 3.44 | 42.86 | 12.86 |
| FLASK (shear at all five planes, FITS output) | 4.31 | 1.09 | 16.10 | 4.20 | 79.80 | 16.61 |
| `narcissus` GL → HEALPix, `float64` | 0.297 | 1.36 | 1.31 | 4.34 | 7.70 | 16.29 |
| `narcissus` GL → HEALPix, `float32` | 0.254 | 0.91 | 1.09 | 2.56 | 6.84 | 9.19 |
| `narcissus` GL → shear $a_{\ell m}$, `float32` | 0.180 | 0.81 | 0.73 | 2.18 | 4.36 | 7.66 |
| `narcissus` streamed → HEALPix, `float64` | 0.366 | 1.09 | 1.43 | 3.37 | 7.60 | 12.38 |
| `narcissus` streamed → HEALPix, `float32` | 0.278 | 0.76 | 1.14 | 2.05 | 6.67 | 7.22 |
| `narcissus` streamed → shear $a_{\ell m}$, `float32` | 0.206 | 0.61 | 0.77 | 1.47 | 4.17 | 4.93 |
| `narcissus` GL, shear at all five planes, `float64` | 0.734 | 2.58 | 3.32 | 9.18 | 22.12 | 35.47 |

"Streamed" is [`lensing.stream_born_lensing_from_key`](../../tools/lensing.md): each shell's latents are drawn, correlated, synthesised, exponentiated and added to the convergence inside a loop, so only one shell is ever held (with GLASS's point weights it skips the last shell, which does not lens the last plane).
GLASS with JAX arrays is its array-API path (`glass.jax` generator, `jax.numpy` spectra); at `nside` 2048 one realisation took 17 minutes, so it was not run further.

**Where `narcissus` loses.**

- **Memory in `float64`.** The batched `float64` path holds every shell and peaks level with GLASS (1.36 against 1.34 GiB at `nside` 1024) and 1.27 times above the `healpy` pipeline at 4096 (16.3 against 12.9 GiB); streaming brings it under GLASS but not under the `healpy` pipeline at 1024 (1.09 against 1.06 GiB). `float32` or the streamed path is the lean choice.
- **All planes at once.** Shear at all five planes holds five shear maps and peaks at 35.5 GiB at `nside` 4096, 2.1 times FLASK (which writes each plane to disk and frees it), while running 3.6 times faster.
- **First realisation.** Compilation plus the first realisation takes 0.7 s, 1.8 s and 8.2 s at `nside` 1024, 2048 and 4096 (GL → HEALPix `float64`); still less than one GLASS realisation.

### Threads

At `nside` 2048, with every process pinned to its cores (`taskset`) inside one 64-core allocation:

| Code, mode | 8 threads (s) | 32 threads (s) | 64 threads (s) | 8 → 64 speed-up | vs GLASS at 8 / 32 / 64 |
|---|---:|---:|---:|---:|---:|
| GLASS | 13.26 | 9.22 | 9.12 | 1.45× | 1 |
| `healpy` pipeline | 12.06 | 8.51 | 7.80 | 1.55× | 1.10 / 1.08 / 1.17 |
| FLASK (five planes) | 31.51 | 14.43 | 13.29 | 2.37× | 0.42 / 0.64 / 0.69 |
| `narcissus` GL → HEALPix, `float64` | 3.73 | 1.35 | 0.90 | 4.14× | 3.6 / 6.8 / 10.1 |
| `narcissus` GL → shear $a_{\ell m}$, `float32` | 2.07 | 0.77 | 0.53 | 3.88× | 6.4 / 12.0 / 17.1 |
| `narcissus` streamed → shear $a_{\ell m}$, `float32` | 2.00 | 0.76 | 0.57 | 3.52× | 6.6 / 12.1 / 16.1 |

GLASS and the `healpy` pipeline barely use more than eight threads, because their random numbers, correlation, exponential and Born sum run in single-threaded NumPy; FLASK's OpenMP loops scale better but its FITS output does not.
`narcissus` is held back from 64-thread scaling by the same stages run in XLA, which are memory-bound: from 8 to 64 pinned threads, correlating the latents speeds up 2.5 times, the exponential 3.1 times and the Born sum 3.6 times, against 5.4 to 6.3 times for the `ducc0` transforms.

### On a GPU node

Narval's GPU nodes pair an A100 with 12 cores. There, `sht_backend="shtns"` moves the shell syntheses to the GPU:

| `nside` | Mode | 12 cores, `ducc0` (s) | 12 cores + A100, SHTns (s) | 32-core CPU node, `ducc0` (s) | GLASS, 12 cores (s) |
|---:|---|---:|---:|---:|---:|
| 2048 | GL → shear $a_{\ell m}$, `float32` | 1.84 | 0.94 | 0.73 | 10.97 |
| 2048 | GL → HEALPix, `float32` | 3.26 | 2.15 | 1.09 | 10.97 |
| 4096 | GL → shear $a_{\ell m}$, `float32` | 11.85 | 4.28 | 4.36 | 60.46 |
| 4096 | GL → HEALPix, `float32` | 19.89 | 11.94 | 6.84 | 60.46 |
| 4096 | GL → HEALPix, `float64` | 21.00 | 13.79 | 7.70 | 60.46 |

The GPU makes a GPU node 1.5 to 2.8 times faster and, for shear $a_{\ell m}$ at `nside` 4096, as fast as a 32-core CPU node; the final spin-2 HEALPix synthesis, which SHTns cannot do, keeps HEALPix output CPU-bound.
SHTns's first call compiles its kernels (10 to 40 s).

## Codes that build the lightcone in a 3D box

CoLoRe and `jax-fli` draw a Gaussian field on a Cartesian grid enclosing the lightcone and project it, so their angular resolution is set by the grid, not the map.
Panel (d) and the table give the multipole at which the convergence power leaves $[0.5, 2]$ times linear theory, at `nside` 1024 unless noted, from one realisation:

| Code | Grid | Time (s) | Peak memory (GiB) | Power within a factor 2 up to $\ell \approx$ |
|---|---|---:|---:|---:|
| CoLoRe, lognormal, 64 threads | $512^3$ (11.8 Mpc/$h$ cells) | 3.9 | 2.1 | 140 |
| CoLoRe | $1024^3$ | 14.0 | 12.6 | 280 |
| CoLoRe | $2048^3$ | 92.7 | 96.8 | 680 |
| `jax-fli`, 2LPT, 32 threads, `nside` 256 | $256^3$ | 21.3 | 4.7 | 120 |
| `jax-fli`, 2LPT | $512^3$ | 192.8 | 30.7 | 350 |
| `jax-fli`, 2LPT | $1024^3$ | out of memory at 180 GiB | | |

CoLoRe smooths its field over half a grid cell (`r_smooth`); with a whole cell the reach halves (350 at $2048^3$).
`jax-fli` paints 2LPT particles onto ten HEALPix shells, so shot noise, not smoothing, sets its limit; it is built for many GPUs: its paper runs $4096^3$ on 512 GPUs and matches CosmoGridV1 spectra within 8% up to $\ell \approx 225$ to 300.
Neither is a lognormal-shell code: CoLoRe carries 3D clustering and redshift-space information, `jax-fli` nonlinear dynamics when run with particle-mesh steps. For a 3×2pt mock at `lmax` 2048 and above, the shell approach is the only one that fits on a node.

## Gaussian planes

The CMB-lensing plane and the high-redshift tail are Gaussian fields drawn from a spectrum. From a seed to a full-sky map of the CMB-lensing convergence spectrum, 32 threads:

| Code | `nside` 2048, `lmax` 4096 (s) | GiB | `nside` 4096, `lmax` 8192 (s) | GiB |
|---|---:|---:|---:|---:|
| `narcissus` (`cmb.gaussian_map`) | 0.27 | 1.91 | 1.48 | 6.48 |
| `lenspyx` (`synalm` + `ducc0` synthesis) | 0.49 | 1.65 | 2.47 | 5.87 |
| `pixell` (`rand_alm` + `alm2map`, CAR) | 0.82 | 1.52 | 3.58 | 5.36 |
| `healpy.synfast` | 0.85 | 1.53 | 3.94 | 5.39 |

`narcissus` is 1.7 to 2.7 times faster and the most memory-hungry, by 10% to 26%, since it holds the real latents and the complex $a_{\ell m}$ as separate arrays.
All four reproduce the input spectrum within cosmic variance (band powers within 3% above $\ell = 100$).

## Spherical harmonic transforms

Steady-state seconds per transform on 32 cores of a CPU node or one A100 (with 12 host cores), `float64`, against `ducc0` on the identical grid (all agree to $2 \times 10^{-11}$ or better).
Gauss-Legendre (GL) grids have `lmax + 1` rounded up to a multiple of four rings; analysis on GL is exact, on HEALPix it is one pass of uniform-weight quadrature.

| Transform | `lmax` | `ducc0` | `healpy` | `jax-healpy` | SHTns | SHTns, A100 | `s2fft`, A100 | `s2fft`, CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| spin 0, GL synthesis | 2048 | 0.023 | | | 0.016 | 0.016 | 1.25 | 52.3 |
| spin 0, GL synthesis | 4096 | 0.092 | | | 0.082 | 0.065 | 9.39 | |
| spin 0, GL synthesis | 8192 | 0.58 | | | 0.56 | 0.28 | 74.9 | |
| spin 0, HEALPix synthesis | 2048 | 0.042 | 0.067 | 0.109 | | | 2.48 | 99.3 |
| spin 0, HEALPix synthesis | 4096 | 0.204 | 0.344 | 0.394 | | | 19.0 | |
| spin 0, HEALPix synthesis | 8192 | 1.28 | 1.85 | 2.01 | | | | |
| spin 2, HEALPix synthesis | 4096 | 0.43 | 0.97 | 0.79 | | | 38.1 | |
| spin 2, HEALPix synthesis | 8192 | 2.73 | 5.46 | 3.97 | | | | |
| spin 1 (SHTns) / spin 2, GL synthesis | 8192 | 1.13 (spin 1) | | | 1.06 (spin 1) | 0.51 (spin 1) | | |

`jax-healpy` calls `ducc0` on CPUs and is slower than calling it directly. `healpy` uses about 20% less memory than `ducc0` for spin-2 HEALPix synthesis (11.2 against 14.1 GiB at `lmax = 8192`).
SHTns has no HEALPix grids and no spin-2 transforms (its vector transforms are spin 1), and needs an even ring count on CPUs (an odd one is 18 times slower) and a multiple of four on GPUs (or it returns wrong maps; see [upstream notes](engine-upstream.md)).
`torch-harmonics` stores dense Legendre tensors, $(\ell_{\max} + 1)^3$ values per direction: at `lmax = 1024` its A100 synthesis takes 0.013 s but holds 16 GiB of GPU and 33 GiB of host memory, and at `lmax = 2048` it runs out of host memory.
At `lmax = 8192`, `s2fft` takes 75 s for a Gauss-Legendre synthesis on the A100 and runs out of its 40 GB on HEALPix. It compiles for 2 to 380 s before its first transform (its CUDA plugin cuts the HEALPix compile from 322 s to 33 s at `lmax = 4096`).

Thread scaling at `lmax = 8192`, from 8 to 64 threads: `ducc0` GL spin 0 speeds up 5.4 times (1.98 to 0.37 s), SHTns 6.5 times (2.17 to 0.34 s), `ducc0` HEALPix spin 2 6.3 times (8.86 to 1.41 s), `healpy` 5.2 times (16.6 to 3.18 s).

## Accuracy

Same CAMB shell spectra, 64 realisations each at `nside = 256`, `lmax = 512` (`scripts/validate_lognormal.py`): `narcissus`, GLASS, the `healpy` pipeline and FLASK all reproduce the target auto-spectra within 0.4% and adjacent cross-spectra within 0.9% for $\ell \ge 100$, and the one-point skewness and excess kurtosis of every shell agree with the shifted-lognormal values for the measured variance within 0.6% and 2.7% (two standard errors).

![Shell spectra, skewness and kurtosis of four codes against their targets](../../figures/lognormal_accuracy.png)

*Left: mean recovered auto-spectrum over target for the nearest (solid) and farthest (dashed) shell. Middle and right: skewness and excess kurtosis over the shifted-lognormal value; all four codes scatter around 1 within their errors.*

## Versions and how to reproduce

`narcissus` on `jax 0.12.1`, `ducc0 0.42.0`; GLASS 2026.5, `healpy 1.19.0` (libsharp), FLASK commit `5245d15` (HEALPix 3.83), CoLoRe `7dc1ac8` (MPI build, one rank), `jax-fli` main with JaxPM main and `jaxdecomp 0.3.5`, `jax-healpy 0.10.0`, `s2fft` main of 13 Dec 2026 with its CUDA plugin, SHTns 3.8.1 (CPU and CUDA 12.6 builds), `torch-harmonics 0.9.1` on `torch 2.14.1`, `lenspyx 2.0.52`, `pixell 0.31.8`.
CPU rows: AMD EPYC 7532 nodes; GPU rows: A100-SXM4-40GB with 12 cores of an AMD EPYC 7413.
Competitor packages were installed with `pip install --target` outside the shared environment and put on `PYTHONPATH`; FLASK, CoLoRe, SHTns and the `s2fft` CUDA plugin were compiled in Slurm jobs with the `healpix/3.83`, `gsl`, `cfitsio`, `fftw(-mpi)`, `openmpi` and `cuda/12.6` modules.

```bash
sbatch --account=<account> --cpus-per-task=32 --mem=180G --time=3:00:00 --export=ALL,FLASK_BIN=<flask> slurm/run.sh bash scripts/bench_speed.sh field_4096  # also field_1024, field_2048, field_glass_jax
sbatch --account=<account> --cpus-per-task=64 --mem=200G --time=3:00:00 --export=ALL,FLASK_BIN=<flask> slurm/run.sh bash scripts/bench_speed.sh field_threads
sbatch --account=<account> --cpus-per-task=64 --mem=240G --time=3:00:00 slurm/run.sh python scripts/bench_speed.py --code colore --nside 1024 --n-grid 2048 --colore-bin <CoLoRe>
sbatch --account=<account> --cpus-per-task=32 --mem=180G --time=4:00:00 slurm/run.sh python scripts/bench_speed.py --code jax_fli --nside 1024 --mesh 512
sbatch --account=<account> --cpus-per-task=32 --mem=160G --time=5:00:00 --export=ALL,COMPETITORS=<packages> slurm/run.sh bash scripts/bench_sht.sh cpu   # also threads; gpu with --gpus=a100:1
sbatch --account=<account> --cpus-per-task=32 --mem=96G --time=1:00:00 slurm/run.sh python scripts/bench_cmb.py --code narcissus --nside 4096
sbatch --account=<account> --cpus-per-task=8 --mem=24G --time=2:00:00 --export=ALL,N_REAL=64,FLASK_BIN=<flask> slurm/run.sh python scripts/validate_lognormal.py
sbatch --account=<account> --cpus-per-task=1 --mem=4G --time=0:10:00 slurm/run.sh python scripts/plot_lognormal.py   # results/landscape/engine.json and the figure
```
