# Angular power spectra: narcissus against the other codes

The benchmark problem is the LSST DESC N5K non-Limber challenge: 10 lens and 5 source bins of an LSST Y10-like survey, 103 multipoles from 2 to 2000, and a tabulated nonlinear and linear matter power spectrum that every code receives.
Accuracy is the challenge's spurious $\Delta\chi^2$ against its brute-force benchmark spectra, with Gaussian LSST Y10 errors on 40% of the sky; the target is $\Delta\chi^2 < 1$.
Times are steady-state wall times after compilation or set-up, on an AMD EPYC 7532 core, eight cores, or a 1g.5gb slice (one seventh) of an NVIDIA A100; Jacobians are with respect to the 10 lens biases and 15 per-bin redshift shifts.
Every code ran in its own process, so the peak memory is that code's (`results/landscape/spectra.json`, from `scripts/bench_spectra.py`).

| Code | Method | $\Delta\chi^2$ | Data vector, 1 core | 8 cores | GPU slice | Jacobian, 1 core | 8 cores | GPU | Peak memory |
|---|---|---|---|---|---|---|---|---|---|
| **narcissus** | Limber + exact linear projection below $\ell = 800$ (FFTLog) | **0.54** | 43 ms | 21 ms | **4.3 ms** | 2.1 s | 0.75 s | **54 ms** | 1.7 GB |
| narcissus | Limber | 80.3 | 13 ms | 6.3 ms | 2.9 ms | 0.25 s | 0.08 s | 13 ms | 1.1 GB |
| CCL 3.3.0 | Limber | 80.1 | 0.79 s | | | 41 s (finite differences) | | | 0.2 GB |
| CCL 3.3.0 | FKEM below $\ell$ = 200 | 11.2 | 7.5 s | | | 381 s (finite differences) | | | 0.2 GB |
| CCL 3.3.0 | FKEM below $\ell$ = 400 | 14.1 | 8.9 s | | | 455 s (finite differences) | | | 0.2 GB |
| jax-cosmo 0.1.0 | Limber | 81.4 | 125 ms | 51 ms | | 1.4 s | 0.91 s | | 3.7 GB |
| pylevin 2.1.1 | exact projection below $\ell = 200$ (Levin), narcissus Limber above | 5.2 | 226 ms (first call 178 s) | 61 ms (first 35 s) | | | | | 4.7 GB |
| LimberJack.jl 0.1.6 | Limber | 84.4 | 0.98 s (first call 3.6 s) | | | fails (tracer parameters alone) | | | 0.6 GB |
| N5K FKEM entry | exact linear projection (FFTLog) plus Limber for the nonlinear remainder below $\ell = 200$, Limber above; authors' configuration | 5.24 | 0.80 s | | | | | | **0.1 GB** |
| N5K Levin entry | exact projection (Levin) below $\ell = 95$, extended Limber to 1000, Limber above; authors' configuration | 0.66 | 68 s (52 s with splines precomputed in a 12-minute set-up) | | | | | | 3.9 GB |
| N5K Levin entry | authors' fastest configurations for $\Delta\chi^2(\ell < 200)$ = 0.7, 1.2, 1.7 | 1.17, 1.66, 1.83 | 43, 37, 36 s | | | | | | 1.2 to 2.5 GB |
| N5K MATTER entry | exact projection (FFTLog decomposition of $P(k)$) below $\ell = 220$, Limber above; authors' configuration | 3.90 | 6.4 s | | | | | | 1.2 GB |
| N5K MATTER entry | authors' fastest configurations for $\Delta\chi^2(\ell < 200)$ = 0.2, 0.7, 1.2, 1.7 | 3.97, 4.37, 4.37, 5.80 | 4.4, 3.5, 3.5, 3.0 s | | | | | | 0.7 to 1.0 GB |

The three N5K entries are the challenge submissions run as their authors sent them (`scripts/bench_spectra_n5k_entries.sh`), on the same core and scored with the same $\Delta\chi^2$ as the other rows; on the paper's configurations they reproduce the challenge paper's published $\Delta\chi^2$ to 0.3% over all multipoles (1.5% below $\ell = 200$). They differ from narcissus's rows in their inputs: they read N5K's precomputed radial kernels, where narcissus builds its kernels from the dN/dz and its own background. FKEM and MATTER take their Limber part from CCL 3.3.0 (the entries were written for CCL 2), Levin uses levinpower at its last commit (March 2022), every entry runs on one OpenMP thread, and the time is the median of 10 repeat calls of the entry's `run()` after set-up, as N5K's own `timer.py` measures it. The challenge shipped two benchmark sets; the table uses the newer one (`tests/benchmarks_nl_full`, which reproduces the paper's numbers), and against the older default of N5K's `benchmarker.py` (`tests/benchmarks_nl`) the entries' $\Delta\chi^2$ is 0.36 to 0.53 higher, almost all of it above $\ell = 200$ (below, the two agree to 0.006).

**Where narcissus wins.** It is the most accurate code here and the fastest at every accuracy. The one other code under the N5K target is the challenge's Levin entry ($\Delta\chi^2$ = 0.66), which takes 68 s per data vector on one core, 1600 times longer; the FKEM and MATTER entries take 0.80 s and 6.4 s, 19 and 150 times longer, at 7 to 10 times narcissus's $\Delta\chi^2$. narcissus is 18 times faster than CCL's Limber and 170 times faster than CCL's FKEM on one core while 20 to 150 times more accurate, 3 times faster than jax-cosmo's Limber, 23 times faster than LimberJack.jl's Limber, and 5 times faster than repeat calls of pylevin (whose first call, which builds the quadrature rules, takes minutes). On a GPU slice the full non-Limber data vector takes 4.3 ms and its 25-parameter Jacobian 54 ms.

**Where it loses.** Memory: 1.1 to 1.7 GB against 0.1 GB for the FKEM entry, 0.2 GB for CCL and 0.6 GB for LimberJack.jl, most of it the JAX runtime and the compiled programs (jax-cosmo, also JAX, takes 3.7 GB). Compilation: the first call takes 2 to 8 s. The one-core Jacobian of the non-Limber data vector (2.1 s) is slower than jax-cosmo's Limber Jacobian (1.4 s): forward mode pushes 25 tangents through the FFTLog arrays, 48 times the cost of one data vector, where the Limber part alone costs 20 times; on eight cores and on the GPU narcissus is faster again.

**CCL's FKEM.** CCL's FKEM fails on tracers with more than one term (redshift-space distortions, magnification, alignments), and its Limber continuation inside an FKEM call is biased for crosses with CMB lensing; both are written up in [spectra-upstream.md](spectra-upstream.md). Its accuracy in the table is with N5K's dN/dz turned into CCL tracers; with N5K's precomputed kernels instead, development runs (not kept as scripts) gave 4.4 and 1.1 at `l_limber` 200 and 400, at about 10 s per data vector. The FKEM challenge entry, whose method CCL adopted from the challenge, reaches 5.2 with the same kernels and the same switch at $\ell = 200$ in 0.80 s, so CCL 3.3.0's FKEM costs about ten times what the original entry does at similar accuracy.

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
| Intrinsic alignments | NLA, TATT (one-loop terms in JAX) | NLA, TATT (FAST-PT) | NLA | NLA | — | no |
| CMB lensing | yes | yes | no | yes | — | yes |
| Real space | curved-sky $w$, $\gamma_t$, $\xi_\pm$, bin-averaged | Legendre ($w$, $\gamma_t$), flat-sky $\xi_\pm$ | no | no | Hankel transforms | no |
| Gradients | JAX: cosmology, bias, magnification, alignments, $n(z)$ | no | JAX | ForwardDiff | JAX export of quadrature rules | no |
| GPU | yes | no | yes | no | via JAX export | no |

narcissus now matches CCL's TATT alignments and one-loop galaxy bias ($b_2$, $b_s$) to 0.06σ or better, with the one-loop templates computed in JAX (FAST-PT's algorithm), so they are differentiable in cosmology; the relativistic number-count terms are the capability CAMB and CLASS have that narcissus lacks.
Codes not run: BLAST.jl, and the JAX Boltzmann solvers (DISCO-EB) and emulators (CosmoPower-JAX), which provide $P(k)$ rather than projections; narcissus takes CosmoPower-JAX spectra through `cloelib`.

![landscape](../../figures/spectra_landscape.png)

*Wall time per N5K data vector against its spurious $\Delta\chi^2$; circles one core, triangles eight cores, squares the GPU slice; open symbols are Limber only. Labels on the N5K entries name the configuration: the authors' fiducial one, Levin with precomputed splines, or the $\Delta\chi^2(\ell < 200)$ the authors tuned it for. Only narcissus with its exact projection and the Levin entry reach the target (grey line), the Levin entry at 1600 times the cost.*

Reproduce: `sbatch --account=<account> --cpus-per-task=1 --mem=16G --time=3:00:00 slurm/run.sh bash scripts/bench_spectra.sh` with `N5K_DIR`, the competitor codes on `PYTHONPATH` (CCL needs `module load gcc/12.3 gsl/2.7 fftw/3.3.10`), then `--cpus-per-task=8` and `--gpus=a100_1g.5gb:1` for the other columns.

The N5K entries: `sbatch --account=<account> --cpus-per-task=1 --mem=16G --time=2:00:00 slurm/run.sh bash scripts/bench_spectra_n5k_entries.sh` (one hour), with `N5K_ENTRIES` an N5K clone (commit 7fbb6e7) in which `make` has built `build/libfftlogx.so`, and with pyccl 3.3.0, levinpower (github.com/rreischke/nonLimber, commit 93a3b99, `pip install`) and MATTER's `matterlib` (`make libmatter.a` in `utils/`, then `python setup.py build_ext` in `utils/python/`) on `PYTHONPATH`. Running the entries on CCL 3, NumPy 2, SciPy 1.18 and Cython 3 takes mechanical changes only, none numerical: the kernel passed as `kernel=` to `Tracer.add_tracer` (keyword-only in CCL 3) in `calculator_fang.py`, `calculator_matter.py` and `calculator_ccl.py`; `scipy.integrate.simpson` for the removed `simps` in `calculator_base.py`; and in MATTER's Cython wrapper `utils/python/mattery.pyx`, `np.int64_t` for the removed `np.int_t`, `cdef` for three `cpdef` attributes, `language_level=2` (the Cython 0.29 default it was written for), and `chi_i[0]` for an unbound loop variable in a branch that never runs.
