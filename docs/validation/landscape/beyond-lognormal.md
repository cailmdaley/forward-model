# Particle lightcones and particle-mesh codes: the field

`narcissus.fields.nbody` against the differentiable particle-mesh (PM) codes we could install (JaxPM, `pmwd`, DISCO-DJ, `jax-fli`), the C code FastPM, and lognormal shells, on Narval: one A100-40GB for the JAX codes, a 64-core node for FastPM.
On a periodic box, `narcissus` takes 0.65 to 1.14 times the time of `pmwd` and 0.80 to 1.08 times that of DISCO-DJ, and runs 4.2 to 4.8 times faster than JaxPM; its gradient needs the least memory of the four (60% of `pmwd`'s and 49% of DISCO-DJ's at $256^3$), which makes it the only one that differentiates $448^3$ particles on one A100, but at $256^3$ it is 1.5 times slower than `pmwd`.
For the full-sky lightcone, the problem this package needs, `narcissus` paints 20 shells to $z = 1.42$ at `nside` 2048 from $512^3$ particles in 24 s, 22 times faster than `jax-fli` on the one problem both can run ($256^3$ particles); `jax-fli` runs out of memory at $512^3$, and only `narcissus` and FastPM tile the box as deep as the lightcone needs (`jax-fli`'s 27 replicas reach $1.5\,L$).
Where `narcissus` loses: DISCO-DJ's BullFrog integrator is more accurate at 10 steps than the FastPM scheme every other code uses, and at $256^3$ `pmwd`'s gradient is 1.5 times faster.
Every row is in `results/landscape/beyond-lognormal.json`; the accuracy of the shells against N-body lightcones is on the [`nbody`](../../tools/nbody.md) page.

![Box wall time per code, gradient time and memory, and lightcone accuracy against cost](../../figures/landscape_beyond_lognormal.png)

*(a) Forward PM box, $500\,h^{-1}$Mpc, 10 steps from $a = 0.1$, force mesh equal to the particle grid: `narcissus`, `pmwd` and DISCO-DJ are within a factor 1.5 of each other, JaxPM is 4 to 5 times slower than `narcissus`. (b) Reverse-mode gradient of a scalar of the final density with respect to the white noise, labelled with peak device memory; missing points ran out of the A100's 40 GB. (c) Convergence skewness at 5 arcmin, relative to the Takahashi et al. (2017) N-body lightcone, against the wall time of one lightcone: lognormal and 2LPT keep half of it, PM with 8 to 24 steps 76% to 83%, PM at half the particle spacing 88%.*

## Periodic box

The problem: $N^3$ particles in a $500\,h^{-1}$Mpc box, the Takahashi et al. WMAP9 cosmology and linear power spectrum, 2LPT initial conditions at $a = 0.1$, 10 kick-drift-kick steps to $a = 1$ (uniform in $a$; DISCO-DJ's BullFrog steps uniformly in the growth factor, its default), every code fed the same linear density field.
Times are the median of three calls after compilation; memory is the device's peak (`memory_stats`).
"Gradient" is the reverse-mode gradient of $\sum w\,\delta$ over the final cloud-in-cell density with respect to the white noise.
Accuracy is the power spectrum at $z = 0$ over that of `narcissus` with 100 steps and a $2\times$ mesh on the same white noise; `pmwd` with 100 steps and a $2\times$ mesh agrees with that reference to 0.998, 1.000 and 1.015 at $k = 0.1$, 0.5 and $1\,h$/Mpc.

| Code | Mesh | $256^3$ forward | $512^3$ forward | $256^3$ gradient | $384^3$ gradient | $P(k)/P_{\rm ref}$, $256^3$, $k = 0.5$, $1\,h$/Mpc |
|---|---|---|---|---|---|---|
| `narcissus` | $1\times$ | 0.139 s, 1.6 GiB | 1.06 s, 13.0 GiB | 0.67 s, 4.7 GiB | 2.26 s, 15.9 GiB | 0.917, 0.781 |
| `pmwd` | $1\times$ | 0.129 s, 3.8 GiB | 1.62 s, 15.7 GiB | 0.45 s, 7.8 GiB | 2.69 s, 12.1 GiB | 0.913, 0.792 |
| DISCO-DJ, BullFrog | $1\times$ | 0.167 s, 2.2 GiB | 1.33 s, 16.5 GiB | 0.82 s, 9.5 GiB | 2.86 s, 29.5 GiB | 0.933, 0.806 |
| JaxPM | $1\times$ | 0.673 s, 2.6 GiB | 4.48 s, 21.0 GiB | 2.89 s, 11.2 GiB | out of memory | 0.916, 0.771 |
| `narcissus` | $2\times$ | 0.347 s, 3.2 GiB | 3.12 s, 25.5 GiB | 1.51 s, 6.7 GiB | 5.79 s, 22.7 GiB | 0.980, 0.965 |
| `pmwd` | $2\times$ | 0.305 s, 5.5 GiB | 2.97 s, 29.3 GiB | 0.98 s, 9.8 GiB | — | 0.983, 0.979 |
| DISCO-DJ, BullFrog | $2\times$ | 0.364 s, 3.6 GiB | 2.88 s, 27.0 GiB | 1.47 s, 13.9 GiB | — | 0.995, 0.993 |
| FastPM (C, 64 MPI ranks, CPU) | $2\times$ | 15.4 s, 8.7 GiB | 106 s, 43.5 GiB | not differentiable | | not compared (own white noise) |

The largest gradient on one A100 with a $1\times$ mesh: `narcissus` $448^3$ (3.79 s, 25.0 GiB); `pmwd` $384^3$ (fails at $512^3$); DISCO-DJ $384^3$ (fails at $512^3$); JaxPM $256^3$ (fails at $384^3$).
At $512^3$ with a $1\times$ mesh after 10 steps, all four codes are within 2% of each other at $k \le 1\,h$/Mpc (0.950 to 0.964 of the reference at $k = 0.5$).

**Where `narcissus` loses, and why.**

- **Integrator accuracy at few steps.** DISCO-DJ's BullFrog integrator (Rampf, List and Hahn) matches second-order LPT within each step and reaches 0.995 of the 100-step power at $k = 0.5\,h$/Mpc with 10 steps, against 0.980 for the FastPM scheme `narcissus`, `pmwd` and JaxPM use. In the lightcone the step count is set by the shells (one step per shell) and the accuracy by the force resolution (PM with 14 and 24 steps agree to 1%), so BullFrog would mostly save the initial steps; it has not been ported.
- **Gradient speed at $256^3$.** `pmwd`'s hand-derived adjoint costs 3.5 forward passes, `narcissus`' 4.8 (the reconstruction of each earlier state costs one extra force evaluation, and the force adjoint repeats the mesh work of the force). At $384^3$ `narcissus` is 16% faster than `pmwd` but uses 31% more memory.
- **Forward at $512^3$ with a $2\times$ mesh**: 5% to 8% slower than `pmwd` and DISCO-DJ.
- **FastPM** runs on CPUs across nodes and is not differentiable; its timings are on different hardware and are listed for scale only.

## Full-sky lightcone

The problem of the [`nbody`](../../tools/nbody.md) validation: 20 shells $150\,h^{-1}$Mpc thick to $3000\,h^{-1}$Mpc ($z = 1.42$), HEALPix `nside` 2048, 2LPT at $a = 0.1$ then PM, one A100.

| Code, setup | Wall time | Peak memory | Convergence skewness / N-body, 5 arcmin |
|---|---|---|---|
| `narcissus` PM, $512^3$, $1000\,h^{-1}$Mpc box tiled, 24 steps, $2\times$ mesh | 24.4 s | 24.6 GiB | 0.83 |
| `narcissus` PM, same, 8 steps | 11.9 s | 26.7 GiB | 0.76 |
| `narcissus` 2LPT, same box | 9.9 s | 10.3 GiB | 0.48 |
| `narcissus` PM, $512^3$, $500\,h^{-1}$Mpc box tiled | 128 s | 24.7 GiB | 0.88 |
| `narcissus` PM, $256^3$, $2000\,h^{-1}$Mpc box, 24 steps, $1\times$ mesh | 0.72 s | 8.5 GiB | 0.33 |
| `jax-fli` PM (double-kick-drift, 27-tile painting with drift to the lightcone), same setup | 16.1 s | 15.5 GiB | 0.33 |
| `jax-fli`, $512^3$, $2000\,h^{-1}$Mpc box, `nside` 1024 or 2048 | out of memory | | |
| `narcissus` PM, $512^3$, $2000\,h^{-1}$Mpc box, `nside` 1024 | 9.5 s | 25.0 GiB | 0.65 |
| `narcissus` lognormal shells, reference spectra, `nside` 1024 (8 CPU cores) | 10 to 17 s per realisation (two nodes), after an 18 s solve | | 0.50 |
| same, shifts fitted to the reference shells' pixel skewness | 6 to 9 s per realisation | | 0.93 |
| same, shifts from tree-level perturbation theory | 8 to 11 s per realisation | | 0.60 |
| GLASS lognormal shells, same spectra | solve 30 s, then generation fails | | |

Gradients of the lightcone (all 20 shells at `nside` 1024, with respect to the white noise): `narcissus` $256^3$ with a $2\times$ mesh 9.2 s and 7.5 GiB, $384^3$ with a $1\times$ mesh 22.2 s and 16.4 GiB; $512^3$ runs out of memory.

`jax-fli` places the observer at the centre of a box that must span the lightcone (27 replicas reach $1.5\,L$), so its particle spacing at a given depth is coarser; on the one setup both run, the two codes agree in convergence power to 5% at $\ell \le 450$ and in skewness to 2%, from different white noise.
`jax-fli` paints each shell from the particles of one snapshot replicated 27 times, which is probably where its time and memory go (we did not profile it); `narcissus` visits only the lattice blocks that can reach each shell and paints each image at its own crossing.
GLASS 2026.5 cannot make lognormal shells from these N-body shell spectra: its solver leaves negative Gaussian auto-spectra in the most nonlinear shells and its generator refuses them, and with `narcissus`' positive-definite solution its banded factorisation reports a non-positive-definite covariance.

## Not run

- **FlowPM** (TensorFlow 2 with Mesh-TensorFlow): superseded by JaxPM by the same group; not installed.
- **L-PICOLA, PINOCCHIO**: C/MPI codes producing snapshots, lightcone particles or halo catalogues rather than differentiable shells; not built here. FastPM stands in for the CPU PM codes.
- **FLASK**: lognormal, benchmarked against `narcissus.fields.lognormal` on the [lightcone-engine page](engine.md).
- **CosmoGridV1 / UFalcon**: UFalcon builds shells from PKDGRAV3 lightcone outputs; without running PKDGRAV3 there is nothing to time. Takahashi et al. (2017) is used as the N-body reference instead.

## Reproduce

With `NBODY_WORK` set to a scratch directory for intermediate files, shared with the [`nbody`](../../tools/nbody.md) validation:

```bash
# GPU rows (one A100): box forward, gradient, lightcones
sbatch --account=<account> --gpus=a100:1 --mem=64G --time=02:00:00 slurm/run.sh python scripts/bench_nbody.py run --code narcissus --n 256 --mesh 1 --steps 10 --box 500 [--grad]
sbatch --account=<account> --gpus=a100:1 --mem=64G --time=01:00:00 slurm/run.sh python scripts/bench_nbody.py run --lightcone --code narcissus --n 256 --mesh 2 --nside 1024 --box 1000 [--grad]
sbatch --account=<account> --gpus=a100:1 --mem=64G --time=01:00:00 slurm/run.sh python scripts/validate_nbody.py simulate --model jaxfli --n 256 --box 2000 --name jaxfli-n256-L2000
# accuracy, lognormal timing, collection
python scripts/bench_nbody.py compare --box 500 --reference narcissus-n256-m2-s100 --runs pmwd-n256-m1-s10 ...
python scripts/bench_nbody.py lognormal --threads 8
python scripts/bench_nbody.py rows && python scripts/plot_nbody.py
```

JaxPM, `pmwd`, DISCO-DJ and `jax-fli` were installed from their repositories (JaxPM `c9903cc`, `pmwd` `0552bc0`, DISCO-DJ `main`, `jax-fli` `ce8ad29`) on JAX 0.12.1 with the PyPI CUDA 12 plugin; FastPM was built from `fastpm/fastpm` `master` with GCC 12, Open MPI and GSL.
