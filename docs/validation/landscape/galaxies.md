# Galaxy sampling: narcissus against GLASS, FLASK and CoLoRe

`narcissus.galaxies.clustering` is benchmarked head-to-head against **GLASS** (`2026.5`), **FLASK** (`git 5245d15`, compiled with `-O3 -march=x86-64-v3`) and **CoLoRe** (`git 7dc1ac8`, OpenMP single precision) at full-sky survey scale: 10 shells to $z = 1.5$, Gaussian $n(z)$ ($\bar z = 0.7$, $\sigma_z = 0.3$), linear bias $b = 1.5$, drawing $10^7$ to $10^9$ galaxies (`ra`, `dec`, true `z`) on HEALPix grids from `nside = 1024` to `8192` (and $512^3$ to $2048^3$ 3D boxes for CoLoRe).

All CPU runs ran on one exclusive Narval node (2× AMD EPYC 7532, 64 cores); GPU runs ran on one Narval NVIDIA A100-40GB. Wall times for `narcissus` and GLASS are steady-state best-of-repeat after warm-up (excluding field generation). FLASK and CoLoRe are standalone binaries that generate their own fields and write FITS catalogues; for FLASK we also report the timestamped Poisson-sampling-and-catalogue stage excluding field generation. Raw measurements live in `results/landscape/galaxies.json`, produced by `scripts/bench_galaxies.sh` and `scripts/plot_galaxies.py`.

## Head-to-head benchmark

| Problem (full sky, 10 shells) | narcissus GPU (A100) | narcissus CPU (32 thr) | narcissus exact (64 thr) | GLASS (1 thr) | FLASK (64 thr, total / sampling) | CoLoRe (64 thr, 3D grid) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `nside 1024`, $10^7$ gal | **0.22 s**<br>1.58 GB RSS / 0.69 GB VRAM | **0.93 s**<br>0.96 GB RSS | **3.35 s**<br>3.44 GB RSS | **5.73 s**<br>1.03 GB RSS | **11.7 s** (10.6 s)<br>0.72 GB RSS | **2.72 s** ($512^3$)<br>1.70 GB RSS |
| `nside 2048`, $10^8$ gal | **1.87 s**<br>6.94 GB RSS / 2.94 GB VRAM | **4.35 s**<br>3.93 GB RSS | **14.6 s**<br>9.32 GB RSS | **31.1 s**<br>5.78 GB RSS | **136.6 s** (131.9 s)<br>3.40 GB RSS | **23.1 s** ($1024^3$)<br>13.9 GB RSS |
| `nside 4096`, $10^8$ gal | **3.01 s**<br>7.80 GB RSS / 2.88 GB VRAM | **13.7 s**<br>6.38 GB RSS | **38.1 s**<br>12.3 GB RSS | **81.1 s**<br>8.75 GB RSS | **158.2 s** (140.5 s)<br>9.16 GB RSS | **124.2 s** ($2048^3$)<br>98.0 GB RSS |
| `nside 4096`, $10^9$ gal | **15.7 s**<br>55.8 GB RSS / 5.25 GB VRAM | **23.2 s**<br>29.9 GB RSS | **101.5 s**<br>52.2 GB RSS | **212.2 s**<br>48.6 GB RSS | — | OOM ($2048^3$, 96 GB) |
| `nside 8192`, $10^9$ gal | **31.3 s**<br>59.0 GB RSS / 3.41 GB VRAM | **61.1 s**<br>40.3 GB RSS | — | **626.3 s**<br>51.6 GB RSS | — | — |

![Galaxy sampling landscape benchmark](../../figures/galaxies_landscape.png)
*Left: steady-state wall time across five survey-scale configurations. Centre: peak host resident memory (solid/dotted) and A100 device VRAM for the pixel-blocked GPU draw (open circles, dashed). Right: `narcissus` CPU wall time versus thread count on a dual-socket 64-core EPYC node; performance peaks at 32 threads (one socket).*

## CPU thread scaling

| Problem | 1 thread | 8 threads | 32 threads | 64 threads | Speedup (1 → 32) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nside 2048`, $10^8$ gal | 29.0 s | 5.25 s | **4.35 s** | 4.94 s | 6.7× |
| `nside 4096`, $10^8$ gal | 60.6 s | 14.9 s | **13.7 s** | 13.9 s | 4.4× |
| `nside 4096`, $10^9$ gal | 211.8 s | 32.2 s | **23.2 s** | 30.0 s | 9.1× |
| `nside 8192`, $10^9$ gal | 349.0 s | 63.9 s | **61.1 s** | 65.7 s | 5.7× |

Two-pass preallocation gives `narcissus` a 4.4–9.1× speedup from 1 to 32 threads while keeping host RSS near the bare output catalogue size (24 GB for $10^9$ galaxies in float64 `ra, dec, z`, plus the shell maps). Beyond 32 threads, wall time flattens or increases slightly: on a dual-socket EPYC node, pass 2 writes 2.4–24 GB of output arrays and saturates memory bandwidth across NUMA sockets, so 32 threads on one socket is faster than 64 threads across two.

## Capability comparison

| Capability | narcissus | GLASS | FLASK | CoLoRe |
| :--- | :---: | :---: | :---: | :---: |
| Exact sub-pixel positions (no HEALPix pixel window) | Yes (`delta_alm`) | No | No | Continuous 3D cells |
| Differentiable expected-counts field | Yes (`expected_counts`) | No | No | No |
| Quadratic & tidal bias ($b_2$, $b_{s^2}$) | Yes | No | No | No |
| Halo-occupation distribution (NFW satellites) | Yes (`sample_halo_galaxies`) | No | No | No |
| Redshift-space distortions | Yes (`shell_velocities`) | No | No | Yes (3D LPT/linear) |
| Per-galaxy deflection & flux/size magnification | Yes (`lens_galaxies`) | Counts only | Counts only | Yes (3D lensing) |
| Multi-threaded CPU / GPU draw | Both | Single-threaded CPU | OpenMP CPU | OpenMP/MPI CPU |

## Wins and losses

**Wins:**
- **Speed on CPU and GPU.** At `nside = 4096`, $10^8$ galaxies, `narcissus` runs in 3.01 s on A100 and 13.7 s on 32 CPU threads — **6–27× faster than GLASS** (81.1 s), **10–47× faster than FLASK's sampling stage** (140.5 s), and **9–41× faster than CoLoRe** ($2048^3$, 124.2 s). At `nside = 8192`, $10^9$ galaxies, `narcissus` runs in **31.3 s on A100** (3.41 GB VRAM) and **61.1 s on 32 CPU threads** (40.3 GB RSS) versus **626.3 s** for GLASS (10–20× faster).
- **Bounded GPU memory.** Streaming pixel blocks of $2^{26}$ pixels onto the device keeps peak A100 VRAM between 0.69 GB (`nside 1024`) and 5.25 GB (`nside 4096`, $10^9$), avoiding OOM even at `nside = 8192` (3.41 GB VRAM).
- **No pixel-window bias.** With `delta_alm`, `narcissus` recovers the input clustering to $< 1\%$ across the pixel scale and to $\ell = 2\,n_{\rm side}$, while still running **2.1× faster than GLASS** at `nside = 4096`, $10^9$ galaxies (101.5 s vs 212.2 s).
- **Lower CPU memory than GLASS and CoLoRe.** Two-pass preallocation holds host RSS to 29.9 GB at `nside = 4096`, $10^9$ galaxies (vs 48.6 GB for GLASS, and CoLoRe OOM at 96 GB on $2048^3$).

**Losses and trade-offs:**
- **GPU JIT compile overhead and host RSS.** The first GPU call includes ~9–10 s of XLA compilation (`seconds_first` = 9.8–40.9 s), and collecting block slices before `np.concatenate` raises host RSS to 55.8–59.0 GB at $10^9$ galaxies (vs 29.9–40.3 GB on CPU).
- **Single-thread CPU parity with GLASS.** On 1 CPU thread, `narcissus` is slightly faster than GLASS (29.0 vs 31.1 s at `nside 2048`, $10^8$; 211.8 vs 212.2 s at `nside 4096`, $10^9$; 349 vs 626 s at `nside 8192`, $10^9$); the large CPU speed advantage comes from multi-threading.
- **Exact positions are CPU-only and slower.** Rejection sampling with per-candidate SHT evaluation is 2.8–4.4× slower than uniform-in-pixel CPU sampling and uses more host RAM (52.2 GB at `nside 4096`, $10^9$).
- **FLASK memory at small scales.** FLASK's C++ streaming to disk keeps host RSS slightly lower at `nside = 1024`–`2048` (0.72–3.40 GB vs 0.96–3.93 GB for `narcissus` CPU) because it does not retain the full catalogue in memory.
- **Upstream build notes.** Build and configuration issues encountered in CoLoRe and FLASK are recorded in [galaxies-upstream.md](galaxies-upstream.md).
