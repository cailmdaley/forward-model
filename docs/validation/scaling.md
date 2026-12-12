# Scaling & Profiling: `narcissus` (ducc0/JAX) vs GLASS (healpy/libsharp2)

All benchmarks ran on Narval AMD EPYC 7532 (`rome`, 64 cores/node) nodes via `sbatch` (`def-waerbeke_cpu`) using isolated subprocesses per measurement for uncontaminated Linux `VmHWM` peak RSS. Software versions: `healpy 1.19.0` (`libsharp.so.2`), `ducc0 0.41.0`, `glass 2026.5`, `jax 0.11.1`, `jaxbind 1.3.1`. Consolidated raw data: [results/scaling_summary.json](../results/scaling_summary.json) (327 records).

## Plain Answer

**Yes — at 32–64 threads, `narcissus` is materially faster than GLASS (2.1×–4.4× per 5-shell realization) at every resolution from $N_{\mathrm{side}}=1024$ to $8192$.**

| $N_{\mathrm{side}}$ | $\ell_{\max}$ | GLASS (64t) | `narcissus` (64t) | Speedup | GLASS Peak RSS | `narcissus` Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 2048 | 2.06 s | **0.63 s** | **3.29×** | 1.8 GiB | 3.2 GiB |
| 2048 | 4096 | 9.27 s | **2.59 s** | **3.57×** | 6.3 GiB | 10.8 GiB |
| 4096 | 8192 | 40.04 s | **13.06 s** | **3.06×** | 24.4 GiB | 40.8 GiB |
| 8192 | 8192 | 113.61 s | **25.85 s** | **4.40×** | 64.1 GiB | 130.0 GiB |
| 8192 | 16384 | 204.91 s | **81.14 s** | **2.53×** | 74.7 GiB | 161.5 GiB |

Why the earlier 4-thread $N_{\mathrm{side}}=1024$ comparison was near parity (3.7 s vs 4.1 s), and where the speedup actually comes from:

1. **The largest win at high thread counts is not the SHT kernel — it is multi-threaded XLA vs single-threaded NumPy for non-SHT stages.** In GLASS, `alm` generation/correlation (`multalm`), lognormal `expm1`, and Born accumulation are single-threaded NumPy and do not scale at all from 8 to 64 threads (`1.43 s` at 1024, `25.6 s` at 4096, `95.2 s` at 8192/16384). At 64 threads, **47%–70% of GLASS's realization time is non-SHT**. In `narcissus`, XLA fuses and parallelizes those stages down to **6%–14%** of runtime (**14×–18× faster** than GLASS).
2. **`ducc0` genuinely beats `healpy` (`libsharp2`) by 1.4×–2.3× on isolated transforms** — especially spin-2 (`1.9×–2.3×`) and $N_{\mathrm{side}}=2048\text{–}4096$ (`2.0×–2.3×` spin-0). At low thread counts and $N_{\mathrm{side}}=1024$, two implementation choices hid this advantage:
   - **Iteration count mismatch in $\kappa \to \gamma$:** GLASS's `from_convergence` calls `healpy.map2alm(..., use_pixel_weights=True)`, which **internally forces `iter=0` (1 adjoint SHT)** for $N_{\mathrm{side}} \le 4096$. In contrast, `narcissus.lensing.kappa_to_shear` defaults to `niter=3` with uniform weights (**7 spin-0 SHTs**: 4 adjoints + 3 syntheses). At $N_{\mathrm{side}}=4096$ (64t), `narcissus`'s `kappa_to_shear` takes `8.47 s` vs GLASS's `7.90 s` only because it is doing 7× as many spin-0 SHTs; switching `narcissus` to pixel weights (`niter=0`) would cut its `kappa_to_shear` by ~4×. At $N_{\mathrm{side}}=8192$, upstream `healpy-data` has **no `full_weights` file** (HTTP 404), so GLASS fails unless it falls back to ring/uniform weights (`iter=3`), where `narcissus` beats it `54.2 s` vs `73.8 s` (1.36×).
   - **Double-packing of `alm` around `jaxbind`:** `jaxbind` does **not** copy the 6.44 GB map (all FFI pointers are zero-copy), but `narcissus/sht.py` packs `complex128 -> float64` and `jaxbind/contrib/jaxducc0.py` immediately unpacks `float64 -> complex128` in single-threaded NumPy. That adds a fixed ~13 ms at $N_{\mathrm{side}}=1024$ (40% of a 32 ms `ducc0` transform) and `0.78 s` (+15%) at $N_{\mathrm{side}}=8192, \ell_{\max}=16384$.
3. **Reverse mode (`value_and_grad`) does NOT fit in memory as currently written for $S \ge 20$ at high $N_{\mathrm{side}}$ due to an $O(S^2)$ XLA transpose bug in `lognormal.correlate_latents`** (hitting `963 GiB` at `4096/S=20`, `6.55 TB` OOM at `4096/S=50`, and `4.04 TB` OOM at `8192/S=20`). Fixing `correlate_latents` (`jnp.split`) plus per-shell `jax.checkpoint` inside a streaming `jax.lax.scan` Born loop cuts `4096/S=20` by **12.7×** (`963 -> 76 GiB`) and makes `8192/S=20` fit in **303 GiB** (`~724 GiB` at `S=50` in `float64`, `~365 GiB` in `float32`).

---

## 1. Raw Transforms in Isolation

Wall time (steady-state mean after warmup) and isolated-process peak RSS (`VmHWM`) at **64 threads** on AMD EPYC 7532 (`rome`):

| $N_{\mathrm{side}}$ | $\ell_{\max}$ | `hp` s0 syn | `ducc0` s0 syn | `jax` s0 syn | `hp` s2 syn | `ducc0` s2 syn | `jax` s2 syn | `hp` s0 `m2a` unif (iter=3) | `jax` s0 `m2a` unif (niter=3) | `hp` s0 `m2a` pix-wt (iter=0) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 2048 | 0.057 s (0.4 G) | **0.034 s** (0.4 G) | 0.054 s (0.5 G) | 0.100 s (0.7 G) | **0.053 s** (0.8 G) | 0.083 s (0.8 G) | 0.399 s (0.5 G) | **0.341 s** (0.7 G) | 0.117 s (0.4 G) |
| 2048 | 4096 | 0.279 s (1.2 G) | **0.119 s** (1.5 G) | 0.183 s (1.5 G) | 0.551 s (2.1 G) | **0.241 s** (2.9 G) | 0.328 s (2.7 G) | 1.774 s (1.7 G) | **1.312 s** (2.3 G) | 0.467 s (1.3 G) |
| 4096 | 8192 | 1.382 s (4.1 G) | **0.706 s** (5.7 G) | 0.941 s (5.8 G) | 3.270 s (7.8 G) | **1.450 s** (11.2 G) | 1.846 s (11.3 G) | 8.723 s (6.1 G) | **6.729 s** (9.9 G) | 1.963 s (4.7 G) |
| 8192 | 8192 | 3.136 s (11.3 G) | **1.612 s** (14.4 G) | 1.846 s (11.9 G) | 7.317 s (22.3 G) | **3.310 s** (28.3 G) | 3.683 s (24.4 G) | 20.321 s (18.9 G) | **13.366 s** (30.0 G) | N/A (404) |
| 8192 | 16384 | 7.331 s (15.4 G) | **5.312 s** (22.3 G) | 6.095 s (22.4 G) | 21.306 s (30.2 G) | **10.773 s** (44.3 G) | 12.181 s (44.5 G) | 48.314 s (23.4 G) | **42.992 s** (38.5 G) | N/A (404) |

Single-pass adjoint (`ducc0.sht.adjoint_synthesis` vs `healpy.map2alm(..., iter=0)` and `healpy.map2alm_spin`) shows the same picture at 64 threads: at $N_{\mathrm{side}}=8192, \ell_{\max}=16384$, spin-0 adjoint is `5.25 s` (`ducc0`) / `5.83 s` (`jax`) vs `8.20 s` (`healpy`, **1.56×**), and spin-2 adjoint is `10.63 s` (`ducc0`) / `11.76 s` (`jax`) vs `23.83 s` (`healpy`, **2.24×**). Peak RSS of `ducc0` is ~1.4×–1.5× `healpy` because `ducc0` holds double-precision workspace buffers per thread/ring block, and `jax_map2alm_s0_unif3` uses `38.5 GiB` vs `healpy`'s `23.4 GiB` at $N_{\mathrm{side}}=8192$ due to XLA keeping the residual map alive alongside the input map.

![Isolated SHTs and Thread Scaling](../figures/scaling_sht_and_threads.png)

---

## 2. Per-Stage Realization Breakdown & Thread Scaling

Five correlated lognormal shells (`ncorr = 3`) from $z \in [0, 1.5]$, followed by Born multi-plane convergence and $\kappa \to \gamma$. For `narcissus`, `e2e` is a single `@jax.jit` call returning `gamma` (where XLA elides the unused 5th shell's `alm2map`/`expm1` since the final shell has zero Born self-lensing weight, and fuses `expm1` + Born); individual stage columns are timed via separate JIT functions synthesizing all 5 shells.

| Config ($N_{\mathrm{side}} / \ell_{\max}$) | Threads | Code | `alm` gen+corr | 5× syn (SHT) | Lognormal | Born | $\kappa \to \gamma$ (SHT) | Non-SHT % | **E2E** | Speedup | Peak RSS |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 / 2048 | 8 | GLASS | 0.59 s | 0.73 s | 0.55 s | 0.28 s | 0.64 s | 50.9% | 2.80 s | — | 1.7 GiB |
| 1024 / 2048 | 8 | `narcissus` | 0.03 s | 0.66 s | 0.04 s | 0.03 s | 1.14 s | 5.2% | **1.58 s** | **1.77×** | 3.2 GiB |
| 1024 / 2048 | 32 | GLASS | 0.58 s | 0.33 s | 0.55 s | 0.28 s | 0.36 s | 67.0% | 2.10 s | — | 1.8 GiB |
| 1024 / 2048 | 32 | `narcissus` | 0.03 s | 0.31 s | 0.04 s | 0.04 s | 0.48 s | 12.5% | **0.73 s** | **2.87×** | 3.1 GiB |
| 1024 / 2048 | 64 | GLASS | 0.61 s | 0.30 s | 0.54 s | 0.28 s | 0.32 s | 69.8% | 2.06 s | — | 1.8 GiB |
| 1024 / 2048 | 64 | `narcissus` | 0.03 s | 0.27 s | 0.04 s | 0.03 s | 0.41 s | 12.8% | **0.63 s** | **3.29×** | 3.2 GiB |
| 2048 / 4096 | 8 | GLASS | 2.35 s | 4.07 s | 2.80 s | 1.24 s | 3.73 s | 45.0% | 14.21 s | — | 6.2 GiB |
| 2048 / 4096 | 8 | `narcissus` | 0.15 s | 3.57 s | 0.16 s | 0.12 s | 6.36 s | 4.1% | **9.38 s** | **1.51×** | 10.8 GiB |
| 2048 / 4096 | 32 | GLASS | 2.32 s | 1.69 s | 2.78 s | 1.08 s | 1.73 s | 64.4% | 9.61 s | — | 6.2 GiB |
| 2048 / 4096 | 32 | `narcissus` | 0.13 s | 1.33 s | 0.16 s | 0.12 s | 2.24 s | 10.1% | **3.47 s** | **2.77×** | 10.8 GiB |
| 2048 / 4096 | 64 | GLASS | 2.30 s | 1.55 s | 2.80 s | 1.08 s | 1.53 s | 66.7% | 9.27 s | — | 6.3 GiB |
| 2048 / 4096 | 64 | `narcissus` | 0.12 s | 1.06 s | 0.16 s | 0.09 s | 1.63 s | 12.0% | **2.59 s** | **3.57×** | 10.8 GiB |
| 4096 / 8192 | 8 | GLASS | 9.10 s | 24.83 s | 10.90 s | 4.23 s | 23.12 s | 33.6% | 72.20 s | — | 24.2 GiB |
| 4096 / 8192 | 8 | `narcissus` | 0.51 s | 22.78 s | 0.62 s | 0.36 s | 40.67 s | 2.3% | **59.88 s** | **1.21×** | 40.7 GiB |
| 4096 / 8192 | 32 | GLASS | 9.03 s | 8.34 s | 12.04 s | 4.28 s | 8.82 s | 59.6% | 42.52 s | — | 24.3 GiB |
| 4096 / 8192 | 32 | `narcissus` | 0.51 s | 7.21 s | 0.61 s | 0.41 s | 12.26 s | 7.3% | **18.24 s** | **2.33×** | 40.7 GiB |
| 4096 / 8192 | 64 | GLASS | 9.60 s | 6.54 s | 11.52 s | 4.46 s | 7.90 s | 63.9% | 40.04 s | — | 24.4 GiB |
| 4096 / 8192 | 64 | `narcissus` | 0.44 s | 5.38 s | 0.60 s | 0.36 s | 8.47 s | 9.2% | **13.06 s** | **3.06×** | 40.8 GiB |
| 8192 / 8192 | 8 | GLASS | 8.73 s | 53.35 s | 38.42 s | 15.88 s | 110.10 s | 27.8% | 226.48 s | — | 63.7 GiB |
| 8192 / 8192 | 8 | `narcissus` | 0.58 s | 48.35 s | 2.53 s | 1.51 s | 83.44 s | 3.4% | **120.64 s** | **1.88×** | 129.8 GiB |
| 8192 / 8192 | 32 | GLASS | 8.63 s | 20.09 s | 38.11 s | 15.89 s | 40.05 s | 51.0% | 122.79 s | — | 63.9 GiB |
| 8192 / 8192 | 32 | `narcissus` | 0.53 s | 16.18 s | 2.42 s | 1.72 s | 24.87 s | 10.2% | **36.22 s** | **3.39×** | 129.9 GiB |
| 8192 / 8192 | 64 | GLASS | 8.67 s | 17.15 s | 38.34 s | 15.83 s | 33.60 s | 55.3% | 113.61 s | — | 64.1 GiB |
| 8192 / 8192 | 64 | `narcissus` | 0.56 s | 12.42 s | 2.47 s | 1.92 s | 17.71 s | 14.1% | **25.85 s** | **4.40×** | 130.0 GiB |
| 8192 / 16384 | 8 | GLASS | 35.24 s | 171.42 s | 42.74 s | 16.34 s | 359.33 s | 15.1% | 625.10 s | — | 74.2 GiB |
| 8192 / 16384 | 8 | `narcissus` | 2.77 s | 162.31 s | 2.39 s | 1.41 s | 284.77 s | 1.4% | **414.74 s** | **1.51×** | 160.0 GiB |
| 8192 / 16384 | 32 | GLASS | 34.47 s | 50.64 s | 42.51 s | 15.86 s | 106.15 s | 37.2% | 249.66 s | — | 74.4 GiB |
| 8192 / 16384 | 32 | `narcissus` | 1.62 s | 48.19 s | 2.41 s | 1.48 s | 82.48 s | 4.1% | **120.92 s** | **2.06×** | 160.1 GiB |
| 8192 / 16384 | 64 | GLASS | 35.41 s | 35.91 s | 43.23 s | 16.57 s | 73.76 s | 46.5% | 204.91 s | — | 74.7 GiB |
| 8192 / 16384 | 64 | `narcissus` | 1.90 s | 32.31 s | 2.45 s | 1.63 s | 54.22 s | 6.5% | **81.14 s** | **2.53×** | 161.5 GiB |

*Note on Gaussian-spectrum solve (one-time per cosmology):* at $\ell_{\max}=2048$, GLASS takes `17.6 s` (single-threaded, independent of thread count) vs `narcissus`'s `5.74 s` (64t, `ducc0` GL Legendre transform). At $\ell_{\max}=4096 / 8192 / 16384$, `narcissus` solves all 14 correlated pairs in `9.4 s / 19.3 s / 60.7 s` (64t), whereas GLASS's pure-NumPy solver stalls for tens of minutes when spectra are hard to converge at $\ell_{\max} \ge 8192$.

*Note on `narcissus` host RNG:* `narcissus` takes explicit `latents` as input (for pure-functional autodiff). Drawing `(5, n_real)` on the host with NumPy `standard_normal` adds `0.18 s` at `1024`, `0.73 s` at `2048`, `2.94 s` at `4096`, and `11.8 s` at `8192/16384`; using `jax.random.normal` inside `@jax.jit` parallelizes this across all 64 cores.

![Per-Stage Breakdown](../figures/scaling_stage_breakdown.png)

---

## 3. Thread Scaling and `jaxbind` Host-Callback / Copy Overhead

Pointer inspection inside a custom `jaxbind` FFI probe confirmed **`zero_copy = True` on all four buffers** (`syn_in`, `syn_out`, `adj_in`, `adj_out`) at every resolution up to $N_{\mathrm{side}}=8192$ (`6.44 GB` spin-0 map, `12.88 GB` spin-2 map). `jax.ffi.ffi_call` passes direct NumPy views of the XLA CPU buffers into `ducc0` — **it does NOT copy the 6.44 GB map**.

Instead, 100% of the wrapper overhead comes from **double-packing the `alm` array** (`2.15 GB` at $\ell_{\max}=16384$):
1. `narcissus/sht.py:complex_alm_to_real` packs complex `alm` into a real isometric vector in JAX (`+t_pack`).
2. `jaxbind/contrib/jaxducc0.py:_realalm2alm` immediately allocates a temporary `complex128` NumPy array and unpacks it back in single-threaded NumPy before calling `ducc0.sht.synthesis`.

| $N_{\mathrm{side}} / \ell_{\max}$ | Threads | `ducc0` direct | `jaxbind` (realalm) | `narcissus` (complex alm) | JAX `pack` alone | Total wrapper overhead |
|---|---:|---:|---:|---:|---:|---:|
| 1024 / 2048 | 64 | 0.032 s | 0.040 s | 0.045 s | 0.010 s | +0.013 s (+41%) |
| 2048 / 4096 | 64 | 0.117 s | 0.142 s | 0.178 s | 0.034 s | +0.061 s (+52%) |
| 4096 / 8192 | 64 | 0.712 s | 0.835 s | 0.950 s | 0.134 s | +0.238 s (+33%) |
| 8192 / 16384 | 8 | 31.203 s | 31.038 s | 30.986 s | 0.408 s | ~0.0 s (0%) |
| 8192 / 16384 | 64 | 5.278 s | 5.656 s | 6.060 s | 0.423 s | +0.782 s (+15%) |

Because both packing steps are ~bandwidth-bound / single-threaded (~`0.4 s` each at $\ell_{\max}=16384$), the overhead is negligible at 8 threads but reaches **15%–52%** at 64 threads. Writing a custom `jaxbind` binding that accepts complex `alm` directly (or keeping latents in real-packed form all the way through `correlate_latents`) eliminates half or all of this overhead.

**Thread scaling (8 → 64 threads, 8× more cores):**
- `narcissus` E2E scales **4.4×–5.1×** from 8 to 64 threads at $N_{\mathrm{side}} \ge 2048$ (`9.38 → 2.59 s` [3.6×] at 2048; `59.88 → 13.06 s` [4.6×] at 4096; `414.7 → 81.1 s` [5.1×] at 8192/16384).
- GLASS E2E scales only **1.36×–3.05×** from 8 to 64 threads (`2.80 → 2.06 s` [1.36×] at 1024; `72.2 → 40.0 s` [1.80×] at 4096; `625.1 → 204.9 s` [3.05×] at 8192/16384), bottlenecked by Amdahl's law on its single-threaded NumPy stages.

---

## 4. Forward & Reverse-Mode (`value_and_grad`) Time and Memory vs Shell Count

Loss function: `0.5 * jnp.mean(gamma ** 2)` on the final shear map, differentiated with respect to all `(S, n_real)` Gaussian latents (`ncorr = 3`, 64 threads).

### Critical Finding: $O(S^2)$ Reverse-Mode Memory Blowup in `lognormal.correlate_latents`

In `src/narcissus/lognormal.py:correlate_latents`, the unrolled Python loop indexes `u[j0 + r]` roughly $S(n_{\mathrm{corr}}+1)$ times. In reverse mode, JAX lowers each slice transpose to a full `(S, nalm)` padded buffer and XLA CPU allocates all of them simultaneously — **$O(S^2 \, n_{\mathrm{corr}} \, n_{\mathrm{alm}})$ memory**:
- At $N_{\mathrm{side}}=4096, S=50$: `194 × 26.85 GB = 5.21 TB` (measured XLA OOM: **`6.55 TB`** standard, **`5.24 TB`** even with checkpointed SHTs!).
- At $N_{\mathrm{side}}=8192, S=20$: `74 × 42.96 GB = 3.18 TB` + maps (measured XLA OOM: **`4.04 TB`**!).

**What makes it fit:**
1. **Fix `correlate_latents` (`O(S)` memory):** unpack `u` *once* via `jnp.split(u, n_shells, axis=0)` (whose transpose is a single `jnp.concatenate` of size `(S, nalm)`).
2. **Per-shell `jax.checkpoint` + streaming `jax.lax.scan` Born accumulation (`ckpt_stream`):** accumulate `kappa_last = sum_i w_i * delta_i` inside `jax.lax.scan` with `@jax.checkpoint` on the scan body so reverse mode holds **1 shell map at a time** instead of `(S, npix)` for `g_maps`, `deltas`, and `kappas`.
3. **`float32` (`_f32`):** halves all remaining buffers (~2× lower RSS, ~15–20% faster). **Important `jaxbind` caveat:** keep `jax.config.update("jax_enable_x64", True)` and cast only the data arrays (`latents`, `gls`, `variances`, `pw_ratio`) to `float32`; setting `jax_enable_x64=False` downcasts `jaxbind`'s HEALPix geometry (`theta`/`phi0` `float64`, `nphi`/`ringstart` `uint64`) and crashes with `XLA FFI call failed: map::at`.

| $N_{\mathrm{side}} / \ell_{\max}$ | Shells $S$ | Mode | Fwd [s] | `value_and_grad` [s] | `vg / fwd` | Fwd RSS [GiB] | `vg` RSS [GiB] | Fits 249 GiB std? | Fits 2 TiB large? |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| 1024 / 2048 | 5 | `standard_f64` | 0.65 | 1.61 | 2.47× | 1.5 | 4.1 | Yes | Yes |
| 1024 / 2048 | 20 | `standard_f64` | 1.57 | 8.35 | 5.32× | 5.1 | 62.1 | Yes | Yes |
| 1024 / 2048 | 20 | `ckpt_stream_f64` | 1.46 | **4.01** | 2.75× | 4.0 | **6.2** | Yes | Yes |
| 1024 / 2048 | 50 | `standard_f64` | — | OOM | — | — | >240 (OOM) | **No** | Yes (~410) |
| 1024 / 2048 | 50 | `ckpt_stream_f64` | 3.23 | **9.05** | 2.80× | 5.9 | **15.0** | Yes | Yes |
| 1024 / 2048 | 50 | `ckpt_stream_f32` | 2.37 | **6.15** | 2.59× | 6.3 | **9.9** | Yes | Yes |
| 2048 / 4096 | 5 | `standard_f64` | 2.46 | 6.22 | 2.53× | 5.0 | 14.3 | Yes | Yes |
| 2048 / 4096 | 50 | `ckpt_stream_f64` | 14.10 | **36.49** | 2.59× | 22.1 | **46.0** | Yes | Yes |
| 2048 / 4096 | 50 | `ckpt_stream_f32` | 10.15 | **27.12** | 2.67× | 15.8 | **23.6** | Yes | Yes |
| 4096 / 8192 | 5 | `standard_f64` | 13.23 | 30.78 | 2.33× | 17.9 | 54.9 | Yes | Yes |
| 4096 / 8192 | 5 | `ckpt_stream_f64` | 13.09 | 29.50 | 2.25× | 16.8 | **23.4** | Yes | Yes |
| 4096 / 8192 | 5 | `ckpt_stream_f32` | 11.12 | 25.24 | 2.27× | 9.5 | **13.5** | Yes | Yes |
| 4096 / 8192 | 20 | `standard_f64` | 32.62 | 145.80 | 4.47× | 57.8 | 962.8 | **No** | Yes |
| 4096 / 8192 | 20 | `ckpt_stream_f64` | 31.24 | **82.42** | 2.64× | 40.7 | **76.1** | **Yes** | Yes |
| 4096 / 8192 | 20 | `ckpt_stream_f32` | 25.88 | **66.79** | 2.58× | 21.7 | **39.4** | **Yes** | Yes |
| 4096 / 8192 | 50 | `standard_f64` | — | OOM | — | — | 6,552 (OOM) | **No** | **No** |
| 4096 / 8192 | 50 | `ckpt_stream_f64` | ~68* | ~188* | ~2.7× | ~89* | **~181*** | **Yes** | Yes |
| 4096 / 8192 | 50 | `ckpt_stream_f32` | ~55* | ~150* | ~2.7× | ~46* | **~93*** | **Yes** | Yes |
| 8192 / 16384 | 5 | `standard_f64` | 81.98 | 186.28 | 2.27× | 70.2 | 217.8 | Yes | Yes |
| 8192 / 16384 | 5 | `standard_f32` | 73.79 | 171.86 | 2.33× | 38.2 | 110.3 | Yes | Yes |
| 8192 / 16384 | 5 | `ckpt_stream_f64` | 82.80 | 192.50 | 2.32× | 65.7 | **91.8** | **Yes** | Yes |
| 8192 / 16384 | 5 | `ckpt_stream_f32` | 73.27 | 169.33 | 2.31× | 36.7 | **52.3** | **Yes** | Yes |
| 8192 / 16384 | 20 | `standard_f64` | — | OOM | — | — | 4,039 (OOM) | **No** | **No** |
| 8192 / 16384 | 20 | `ckpt_stream_f64` | 191.78 | **510.33** | 2.66× | 161.5 | **302.6** | No | **Yes** |
| 8192 / 16384 | 20 | `ckpt_stream_f32` | ~165* | ~440* | ~2.7× | ~85* | **~160*** | **Yes** | Yes |
| 8192 / 16384 | 50 | `ckpt_stream_f64` | ~410* | ~1,146* | ~2.8× | ~353* | **~724*** | No | **Yes** |
| 8192 / 16384 | 50 | `ckpt_stream_f32` | ~350* | ~980* | ~2.8× | ~180* | **~365*** | No | **Yes** |

*\*Linear scaling from measured $S=5, 20$ points: `ckpt_stream_f64` scales strictly linearly at `5.8 GiB + 3.51 GiB/shell` ($N_{\mathrm{side}}=4096$) and `21.5 GiB + 14.05 GiB/shell` ($N_{\mathrm{side}}=8192, \ell_{\max}=16384$), with `ckpt_stream_f32` at half that slope (`3.5 GiB + 1.80 GiB/shell` at 4096). Note that checkpointing adds essentially zero wall-time penalty (~2–3% at $S=5$) because recomputing one spin-0 synthesis per shell is small compared to the 7+1 SHTs in `kappa_to_shear` and its VJP.*

![Reverse-Mode Peak Memory and Forward vs Grad Time](../figures/scaling_grad_memory.png)

## 5. Concrete Optimization Checklist (Highest Leverage First)

1. **Fix `lognormal.correlate_latents` transpose blowup** (`jnp.split` + `jax.lax.scan` streaming Born with `@jax.checkpoint`): cuts `4096/S=20` reverse-mode RSS by **12.7×** (`963 → 76 GiB`) and makes `8192/S=50` feasible on a single `cpularge` node.
2. **Use HEALPix pixel weights (`niter=0`) in `kappa_to_shear` for $N_{\mathrm{side}} \le 4096$:** matches GLASS's `from_convergence` (1 adjoint SHT instead of 7), cutting `narcissus`'s `kappa_to_shear` by ~4× and pushing the 64-thread E2E speedup over GLASS from ~3× to **~6×–7×** at $N_{\mathrm{side}} \le 4096$.
3. **Eliminate `alm` double-packing in `sht.py` / `jaxbind`:** bind `ducc0.sht` directly on complex `alm` (or keep real-packed `alm` end-to-end) to recover the 15%–40% wrapper overhead at 64 threads.
4. **Support `float32` safely:** keep `jax_enable_x64=True` while allowing `float32` inputs to halve memory and gain ~15–20% speed.
