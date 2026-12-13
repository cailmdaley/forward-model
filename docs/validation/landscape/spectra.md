# Angular power spectra: narcissus against the other codes

The benchmark problem is the LSST DESC N5K non-Limber challenge: 10 lens and 5 source bins of an LSST Y10-like survey, 103 multipoles from 2 to 2000, and a tabulated nonlinear and linear matter power spectrum that every code receives.
Accuracy is the challenge's spurious $\Delta\chi^2$ against its brute-force benchmark spectra, with Gaussian LSST Y10 errors on 40% of the sky; the target is $\Delta\chi^2 < 1$.
Times are steady-state wall times after compilation or set-up, on an AMD EPYC 7532 core, eight cores, or a 1g.5gb slice (one seventh) of an NVIDIA A100; Jacobians are with respect to the 10 lens biases and 15 per-bin redshift shifts.
Every code ran in its own process, so the peak memory is that code's (`results/landscape/spectra.json`, from `scripts/bench_spectra.py`).

| Code | Method | $\Delta\chi^2$ | Data vector, 1 core | 8 cores | GPU slice | Jacobian, 1 core | 8 cores | GPU | Peak memory |
|---|---|---|---|---|---|---|---|---|---|
| **narcissus** | Limber + exact linear projection below $\ell = 800$ (FFTLog) | **0.54** | 43 ms | 21 ms | **4.3 ms** | 2.1 s | 0.75 s | **54 ms** | 1.7 GB |
| narcissus | Limber | 80.3 | 13 ms | 6.3 ms | 2.9 ms | 0.25 s | 0.08 s | 13 ms | 1.1 GB |
| CCL 3.3.0 | Limber | 80.1 | 0.79 s | | | 41 s (finite differences) | | | **0.2 GB** |
| CCL 3.3.0 | FKEM below $\ell$ = 200 | 11.2 | 7.5 s | | | 381 s (finite differences) | | | 0.2 GB |
| CCL 3.3.0 | FKEM below $\ell$ = 400 | 14.1 | 8.9 s | | | 455 s (finite differences) | | | 0.2 GB |
| jax-cosmo 0.1.0 | Limber | 81.4 | 125 ms | 51 ms | | 1.4 s | 0.91 s | | 3.7 GB |
| pylevin 2.1.1 | exact projection below $\ell = 200$ (Levin), narcissus Limber above | 5.2 | 226 ms (first call 178 s) | 61 ms (first 35 s) | | | | | 4.7 GB |
| LimberJack.jl 0.1.6 | Limber | 84.4 | 0.98 s (first call 3.6 s) | | | fails (tracer parameters alone) | | | 0.6 GB |

**Where narcissus wins.** It is the only code here under the N5K target, and the fastest at every accuracy: 18 times faster than CCL's Limber and 170 times faster than CCL's FKEM on one core while 20 to 150 times more accurate, 3 times faster than jax-cosmo's Limber, 23 times faster than LimberJack.jl's Limber, and 5 times faster than repeat calls of pylevin (whose first call, which builds the quadrature rules, takes minutes). On a GPU slice the full non-Limber data vector takes 4.3 ms and its 25-parameter Jacobian 54 ms.

**Where it loses.** Memory: 1.1 to 1.7 GB against CCL's 0.2 GB and LimberJack.jl's 0.6 GB, most of it the JAX runtime and the compiled programs (jax-cosmo, also JAX, takes 3.7 GB). Compilation: the first call takes 2 to 8 s. The one-core Jacobian of the non-Limber data vector (2.1 s) is slower than jax-cosmo's Limber Jacobian (1.4 s): forward mode pushes 25 tangents through the FFTLog arrays, 48 times the cost of one data vector, where the Limber part alone costs 20 times; on eight cores and on the GPU narcissus is faster again.

**CCL's FKEM.** CCL's FKEM fails on tracers with more than one term (redshift-space distortions, magnification, alignments), and its Limber continuation inside an FKEM call is biased for crosses with CMB lensing; both are written up in [spectra-upstream.md](spectra-upstream.md). Its accuracy in the table is with N5K's dN/dz turned into CCL tracers; with N5K's precomputed kernels instead, development runs (not kept as scripts) gave 4.4 and 1.1 at `l_limber` 200 and 400, at about 10 s per data vector.

## Boltzmann codes on a smaller problem

CAMB and CLASS compute number-count spectra by line-of-sight integration of their own Boltzmann solution, including the general-relativistic terms narcissus leaves out. On two Gaussian count bins with redshift-space distortions and magnification ($\ell \le 300$, linear power spectrum), against CAMB with all accuracy settings doubled:

| Code | Time, 1 core | Largest deviation from CAMB (accuracy doubled), in units of $\sqrt{C^{aa}C^{bb}}$ | Peak memory |
|---|---|---|---|
| narcissus (on CAMB's tabulated linear $P(k,z)$; the Boltzmann solve is not timed) | 37 ms | 1.6% (at $\ell = 2$: the general-relativistic terms; 0.2% median) | 0.5 GB |
| CAMB 2.0.5, default accuracy | 11.9 s | 1.3% | 1.4 GB |
| CLASS 3.4.5 | 23.2 s | 1.2% | 0.2 GB |

The Boltzmann codes include their Boltzmann solve, so their times are not a projection cost; the comparison says that narcissus's projection matches theirs to within their own accuracy settings, apart from the relativistic terms at the lowest multipoles, and costs nothing next to them.

## Capabilities

| | narcissus | CCL | jax-cosmo | LimberJack.jl | pylevin | CAMB / CLASS |
|---|---|---|---|---|---|---|
| Non-Limber | FFTLog, linear part, $\ell \le 800$ | FKEM (single-term tracers only) | no | no | any integrand (engine, no tracers) | exact line of sight |
| Redshift-space distortions | yes | yes | flag accepted, not applied | no | — | yes |
| Magnification | yes | yes | no | no | — | yes |
| Intrinsic alignments | NLA | NLA, TATT | NLA | NLA | — | no |
| CMB lensing | yes | yes | no | yes | — | yes |
| Real space | curved-sky $w$, $\gamma_t$, $\xi_\pm$, bin-averaged | Legendre ($w$, $\gamma_t$), flat-sky $\xi_\pm$ | no | no | Hankel transforms | no |
| Gradients | JAX: cosmology, bias, magnification, alignments, $n(z)$ | no | JAX | ForwardDiff | JAX export of quadrature rules | no |
| GPU | yes | no | yes | no | via JAX export | no |

TATT intrinsic alignments are the capability narcissus lacks that CCL has; the relativistic number-count terms are the one CAMB and CLASS have.
Codes not run: the N5K MATTER entry (a C code superseded in CCL's choice by FKEM), BLAST.jl, and the JAX Boltzmann solvers (DISCO-EB) and emulators (CosmoPower-JAX), which provide $P(k)$ rather than projections; narcissus takes CosmoPower-JAX spectra through `cloelib`.

![landscape](../../figures/spectra_landscape.png)

*Wall time per N5K data vector against its spurious $\Delta\chi^2$; circles one core, triangles eight cores, squares the GPU slice; open symbols are Limber only. Only narcissus with its exact projection reaches the target (grey line).*

Reproduce: `sbatch --account=<account> --cpus-per-task=1 --mem=16G --time=3:00:00 slurm/run.sh bash scripts/bench_spectra.sh` with `N5K_DIR`, the competitor codes on `PYTHONPATH` (CCL needs `module load gcc/12.3 gsl/2.7 fftw/3.3.10`), then `--cpus-per-task=8` and `--gpus=a100_1g.5gb:1` for the other columns.
