# Upstream candidates found while benchmarking lightcone engines and transforms

Problems in other people's code met while building and running the competitors for the [engine landscape](engine.md).
None has been reported upstream; each entry says what we saw, how to reproduce it, and how we worked around it.

## SHTns: GPU transforms are wrong when the ring count is not a multiple of four

- **Code:** SHTns 3.8.1 (`bitbucket.org/nschaeff/shtns`, commit `b00890b`), built with CUDA 12.6 for an A100 (`sm_80`).
- **What happens:** with `SHT_ALLOW_GPU | SHT_PHI_CONTIGUOUS` on a Gauss grid whose ring count is even but not a multiple of four (`nlat = lmax + 2`), small transforms fail SHTns's own start-up accuracy check (`*** [SHTns] Run-time error : bad SHT accuracy`), and large ones, where the check is skipped, return wrong maps: at `lmax = 4096`, `nlat = 4098`, the GPU synthesis differs from the CPU one by 77% of the map's maximum.
  With `nlat` a multiple of four the GPU result matches `ducc0` to $3 \times 10^{-12}$ in both layouts.
- **Where:** `sht_init.c` enables the GPU for `nlat % 4 != 0` when the layout is phi-contiguous (`(NLAT % 4 == 0 || (layout & SHT_PHI_CONTIGUOUS))`), but the kernels appear to assume a multiple of four.
- **Workaround:** round the ring count up to a multiple of four.

## SHTns: an odd ring count drops to a slow single-threaded path

- **Code:** SHTns 3.8.1, CPU build with OpenMP.
- **What happens:** on a Gauss grid with `nlat = lmax + 1` odd, synthesis at `lmax = 2048` takes 0.62 s on 32 threads and 0.68 s on one; on the grid SHTns picks itself (`nlat = 2052`) it takes 0.035 s on 32 threads. `print_info` reports the "odd" algorithm for every transform. Not a bug, but a performance cliff the documentation does not mention.
- **Workaround:** an even ring count (a multiple of four for the GPU).

## CoLoRe: the documented non-MPI build does not compile

- **Code:** CoLoRe `master` (`github.com/damonge/CoLoRe`, commit `7dc1ac8`).
- **What happens:** `make USE_MPI=no` fails in `src/beaming.c:461`: `t_ring_mpi` and `t_ring_copy` are declared inside `#ifdef _HAVE_MPI` (line 277) but used outside it in a `COLORE_TIMING` print.
- **Workaround:** build with MPI (`USE_MPI=yes`, `mpicc`) and run a single rank.

## FLASK: a spectrum prefix shorter than four characters crashes

- **Code:** FLASK `master` (`github.com/hsxavier/flask`, commit `5245d15`).
- **What happens:** `CL_PREFIX: Cl-` aborts with `std::out_of_range` (`basic_string::substr`): `ClProcessing.cpp:142` takes `prefix.substr(prefix.length() - 4, 4)` to test for a `.dat` suffix without checking the length.
- **Workaround:** a prefix of four or more characters.

## FLASK: mixing matrices written from `l = 2` but read from `LRANGE`'s lower bound

- **Code:** FLASK `master`, commit `5245d15`.
- **What happens:** with input spectra starting at $\ell = 1$, `EXTRAP_DIPOLE: 0` and `LRANGE: 1 <lmax>`, a run with `CHOLESKY_PREFIX` writes mixing matrices from `l002`, and the next run with `CHOL_IN_PREFIX` stops with `LoadGSLMatrix: cannot open file ...-l001.dat`.
- **Workaround:** `LRANGE: 2 <lmax>`.

## Not upstream: the Alliance `torch_harmonics` wheel

The Alliance wheelhouse's `torch_harmonics 0.9.1` does not import against its `torch 2.14.1` (`undefined symbol: c10::cuda::c10_cuda_check_implementation` in `attention/_C`).
The spherical harmonic transforms are pure PyTorch, so for the benchmark we skipped importing the attention and convolution kernels in our copy.
This belongs with Alliance support, not the torch-harmonics developers.

## GLASS: the JAX array path is far slower than the NumPy one at high resolution

- **Code:** GLASS 2026.5 with `jax.numpy` spectra and `glass.jax.Generator`, `jax 0.12.1`, 32 threads.
- **What happens:** one five-shell realisation to a shear map takes 4.6 s at `nside` 1024 (2.3 s with NumPy) and 1019 s at `nside` 2048 (10.5 s with NumPy); almost all of it (1017 s) is in `glass.generate` and the convergence sum. We did not profile further.
- **Reproduce:** `python scripts/bench_speed.py --code glass_jax --nside 2048 --nruns 1 --skip-solve`.
