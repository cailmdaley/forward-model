# Galaxy population landscape benchmark

Head-to-head comparison of `narcissus.galaxies.population` against six public survey-population, noise, and density codes on a common benchmark: generating every galaxy with true CFHT MegaCam $r < 24.5$ over 1 and 10 deg² in the five UNIONS bands (`cfht_megacam-u`, `hsc2017-g`, `cfht_megacam-r`, `panstarrs-i`, `hsc2017-z`), plus photometric noise on $10^6$ objects and colour fidelity against 190.1 deg² of UNIONS DR6 (`results/landscape/population.json`).

**Headline result.** On an A100 GPU, `narcissus.galaxies.population` generates 10 deg² (521,026 galaxies with $r < 24.5$) in **1.84 s** (**282k gal/s**), **58× faster per galaxy** than `diffsky+dsps` on the same GPU (4.9k gal/s, 314 s, 1,433 s compile) and **6× faster** than `skypy` on 4 CPUs (47k gal/s, 31.8 s). On 4 CPUs, `narcissus` leads every competitor at 1 deg² (7.6 s vs 12.1 s for `skypy` and 17.9 s for `galsbi`), but is **1.56× slower than `skypy` at 10 deg²** (49.6 s vs 31.8 s) because `narcissus` oversamples 6.8× in `float64` to guarantee completeness across all five SED templates. For photometric noise on $10^6$ objects, `narcissus.galaxies.population.observe` runs at **3.09M obj/s on 4 CPUs** (3.0× faster than `photerr` at 1.03M obj/s) and **579M obj/s on an A100 GPU**. Tuned by gradient descent on UNIONS DR6, `narcissus` achieves the lowest total variation distance to the observed photometry of every code tested across all four colour-colour and colour-magnitude planes.

## Throughput, memory, and capabilities

All timings are steady-state after compilation (`compile` reported separately) on Narval compute nodes (4 AMD EPYC CPU cores, or 1 NVIDIA A100 MIG slice for GPU runs).

| Code (version) | Hardware | Area (deg²) | Selected galaxies ($r < 24.5$) | Wall time (s) | Throughput (gal/s) | Peak RSS (MB) | Compile (s) | Diff. | GPU | Sizes / Sérsic | Stars & QSOs |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| **`narcissus` 0.1.0** | **A100 GPU** | **1** | **52,600** | **1.24** | **42.4k** | **1,713** | **11.2** | **Yes** | **Yes** | **Yes / Yes** | **Yes** |
| **`narcissus` 0.1.0** | **A100 GPU** | **10** | **521,026** | **1.84** | **282.5k** | **4,556** | **10.9** | **Yes** | **Yes** | **Yes / Yes** | **Yes** |
| **`narcissus` 0.1.0** | **4 CPUs** | **1** | **52,600** | **7.61** | **6.9k** | **1,550** | **9.8** | **Yes** | **Yes** | **Yes / Yes** | **Yes** |
| **`narcissus` 0.1.0** | **4 CPUs** | **10** | **521,026** | **49.6** | **10.5k** | **4,922** | **7.0** | **Yes** | **Yes** | **Yes / Yes** | **Yes** |
| `skypy` 0.5.5 | 4 CPUs | 1 | 150,646 | 12.1 | 12.5k | 563 | 7.3 | No | No | Yes / No | No |
| `skypy` 0.5.5 | 4 CPUs | 10 | 1,506,796 | 31.8 | 47.4k | 4,304 | — | No | No | Yes / No | No |
| `galsbi` 0.3.0 | 4 CPUs (1 thr) | 1.02 | 87,612 | 17.9 | 4.9k | 946 | 13.3 | No | No | Yes / Yes | Image path |
| `galsbi` 0.3.0 | 4 CPUs (1 thr) | 10.07 | 865,849 | 430 | 2.0k | 2,737 | — | No | No | Yes / Yes | Image path |
| `diffsky` 0.4.0 + `dsps` 0.4.8 | A100 GPU | 1 | 153,454 | 33.3 | 4.6k | 4,764 | 114 | Yes | Yes | No / No | No |
| `diffsky` 0.4.0 + `dsps` 0.4.8 | A100 GPU | 10 | 1,537,506 | 314 | 4.9k | 18,644 | 1,433 | Yes | Yes | No / No | No |
| `pop-cosmos` Thorp+25 | 4 CPUs | "1" ($10^5$ draws) | 7,814 | 170 | 46 (587 draws/s) | 1,763 | 89.5 | Yes | Yes | No / No | No |
| `pop-cosmos` Thorp+25 | 4 CPUs | "10" ($10^6$ draws) | 77,489 | 1,188 | 65 (842 draws/s) | 1,972 | — | Yes | Yes | No / No | No |

**Noise and density specialists (matched $10^6$-row benchmarks on 4 CPUs / A100 GPU):**

| Code (version) | Task | Hardware | Wall time (s) | Throughput | Peak RSS (MB) |
|---|---|---|---:|---:|---:|
| **`narcissus.galaxies.population.observe`** | **5-band aperture noise + radius ($10^6$ obj)** | **A100 GPU** | **0.0017** | **579M obj/s** | **1,713** |
| **`narcissus.galaxies.population.observe`** | **5-band aperture noise + radius ($10^6$ obj)** | **4 CPUs** | **0.32** | **3.09M obj/s** | **1,550** |
| `photerr` 1.6.0 | 5-band UNIONS-depth error model ($10^6$ obj) | 4 CPUs | 0.98 | 1.03M obj/s | 588 |
| `pzflow` 4.0.0 | Sample $10^6$ rows of $(z, u, g, r, i, z)$ | 4 CPUs | 15.6 (+73 s train) | 64.1k rows/s | 3,170 |

**Gradient timing (`narcissus.galaxies.population`).** One full gradient of a 65-bin importance-weighted $r$-band number-count objective with respect to all galaxy parameters takes **5.2 ms** on A100 GPU (0.13 s on 4 CPUs) for 354k draws (1 deg²) and **56 ms** on A100 GPU (1.48 s on 4 CPUs) for 3.53M draws (10 deg²). None of `galsbi`, `skypy`, or `photerr` exposes gradients; `diffsky+dsps` is differentiable but requires full SPS evaluation per halo, and `pzflow` is a non-physical flow trained on an existing catalogue.

## Photometric fidelity against UNIONS DR6

Every code's intrinsic $ugriz$ catalogue is pushed through the same fitted UNIONS DR6 GAaP photometric noise and radius model (`scripts/validate_population.py --part compare`) and compared to 8.11M extended UNIONS DR6 detections ($18 < r < 24.5$) using total variation distance $\mathrm{TV}(p, q) = \tfrac{1}{2}\sum |p_i - q_i|$ (lower is better) and the $22 < r < 24$ number-counts ratio:

| Model | $22 < r < 24$ counts ratio | TV $(r, g-r)$ | TV $(g-r, u-g)$ | TV $(g-r, r-i)$ | TV $(r-i, i-z)$ | Sizes |
|---|---:|---:|---:|---:|---:|:---:|
| **`narcissus` (UNIONS-tuned)** | **1.007** | **0.096** | **0.180** | **0.156** | **0.237** | **Yes** |
| `narcissus` (GalSBI-based initial) | 1.236 | 0.211 | 0.288 | 0.307 | 0.291 | Yes |
| `galsbi` 0.3.0 (Fischbacher+24) | 1.569 | 0.155 | 0.235 | 0.244 | 0.250 | Yes |
| `skypy` 0.5.5 (Herbel+17) | 2.544 | 0.135 | 0.220 | 0.177 | 0.325 | Yes |
| `diffsky` + `dsps` (default) | 3.399 | 0.420 | 0.375 | 0.358 | 0.258 | No |
| `pop-cosmos` (Thorp+25) | 0.177* | 0.205 | 0.276 | 0.350 | 0.300 | No |

*\*`pop-cosmos` has no absolute number density; its counts reflect $10^5$ base draws per deg².*

![Steady-state throughput and UNIONS DR6 photometric colour fidelity across population codes](../../figures/population_landscape.png)

*Left: steady-state throughput (selected $r < 24.5$ galaxies per second on 10 deg²) and wall time across population generators. Right: total variation distance to UNIONS DR6 ($18 < r < 24.5$) across four colour-magnitude and colour-colour planes after passing every code through the same GAaP noise model.*

## Where `narcissus` wins and where it loses

- **Wins:** GPU throughput (282k gal/s, 58× faster than `diffsky+dsps` GPU and 6× faster than `skypy` CPU); 1 deg² CPU wall time (7.6 s vs 12.1 s `skypy` and 17.9 s `galsbi`); photometric noise throughput (`observe` is 3× faster than `photerr` on CPU and 560× faster on GPU while also modelling size-dependent aperture flux loss and measured radius); analytic differentiability enabling 6-round gradient tuning to 8.1M UNIONS galaxies in 160 s on one A100 MIG slice; best UNIONS DR6 count and colour fidelity across every metric; includes stars, quasars, sizes, Sérsic indices, and ellipticities in one JAX module.
- **Losses:** On 4 CPUs at 10 deg², `skypy` is 1.56× faster in wall time (31.8 s vs 49.6 s) and uses slightly less memory (4.3 GB vs 4.9 GB), because `narcissus` evaluates 7 `float64` Gamma draws per galaxy (5 Dirichlet templates + 2 Beta ellipticity) and oversamples 6.8× to guarantee completeness across all five templates when $\phi^*(z)$ is not capped at `z_const`. `narcissus` also relies on five empirical Blanton & Roweis (2007) templates rather than full stellar population synthesis (`diffsky+dsps`, `pop-cosmos`), so it does not model physical star-formation histories, dust attenuation curves, or nebular emission lines explicitly.

Reproduce with `scripts/bench_population.py`, `scripts/bench_population_competitors.py`, `scripts/validate_population.py --part compare`, and `scripts/plot_population_landscape.py`. Bugs and quirks encountered in external codes are documented in [population-upstream.md](population-upstream.md).
