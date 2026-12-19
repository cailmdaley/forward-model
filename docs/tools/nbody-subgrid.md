# `nbody` beyond the mesh: PGD and the N-body emulator

A particle-mesh (PM) force is softened at the mesh cell, so [`nbody`](nbody.md) shells miss small-scale power and non-Gaussianity, most of all at low redshift.
`nbody` offers two differentiable corrections.
`pm_shells(..., pgd=Pgd(...))` shifts the particles before painting by the potential-gradient-descent (PGD) correction of Dai, Feng & Seljak (2018): $\alpha a^\mu$ times the PM force with its Poisson kernel multiplied by $\exp[-(k_l/k)^2 - (k/k_s)^4]$, with $k$ in Mpc$^{-1}$.
`emulator_shells` replaces the dynamics with the field-level emulator of Jamieson et al. (2025, arXiv:2408.07699), `jax_nbody_emulator`, which maps the Zel'dovich displacement to the N-body displacement given $\Omega_m$ and the growth $D_1$, trained on Quijote at $1.95\,h^{-1}$Mpc particle spacing.
`emulator_shells` evaluates it at every `shells_per_node`-th shell edge and moves each particle linearly in $D_1$ between these nodes to its lightcone crossing.

## Usage

```python
pgd = nbody.Pgd(alpha=0.13, mu=-0.21, k_l=0.0186, k_s=0.176)   # Mpc^-1: the free fit below
shells = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=1024, pgd=pgd)

# pip install narcissus[nbody-emulator]; box / n must be 1000/512 Mpc/h (not checked)
shells = nbody.emulator_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=1024,
                               shells_per_node=2, tile=32)
```

`emulator_displacement` emulates one periodic box, padded by the network's 48-cell reach, in `tile`$^3$ blocks.
`nbody` runs the network channels-last with the package's weights and a hand-written convolution adjoint, which XLA on CPU runs 15 times (forward) and 20 times (gradient) faster inside the loop over blocks than the package's layers; the two forward passes agree to float32 rounding ($2 \times 10^{-7}$ of the maximum).

## Validation

We ran $128^3$ particles in a $250\,h^{-1}$Mpc box (the emulator's spacing) to 11 shells ($z = 0.64$) at `nside` 1024 and compared with the Takahashi et al. (2017) lightcone through the same painting kernel and UNIONS-like Born weights ($z_s = 0.64$).
We fitted the PGD parameters by L-BFGS with gradients through the lightcone on realization `r000`, and checked everything on the held-out `r001`:

| Model | $C_\ell^{\kappa\kappa}$ / ref. at $\ell$ = 227, 455, 911, 1447 | Skewness / ref. at 2', 5', 10' | Peaks $\nu \ge 3$ (5') | Wall time |
|---|---|---|---|---|
| PM, 2x mesh | 0.91, 0.85, 0.78, 0.79 | 0.72, 0.74, 0.79 | 0.70 | 8873 s on 2 cores |
| PM + PGD, free band | 1.04, 0.93, 0.88, 0.90 | 0.79, 0.80, 0.83 | 0.88 | 2312 s on 8 shared cores |
| PM + PGD, $k_l \ge 0.3\,h$/Mpc | 0.99, 0.92, 0.85, 0.87 | 0.80, 0.82, 0.85 | 0.82 | 1931 s on 8 shared cores |
| emulator, a node every 2 shells | 0.95, 0.96, 1.01, 1.17 | 0.85, 0.89, 0.93 | 1.07 | 5609 s on 8 shared cores |

Against `r000`, every number is within 0.03 of these.

![Sub-grid comparison](../figures/nbody_subgrid.png)

- The small box lacks long modes, so every model is 5% to 15% low at $\ell \lesssim 500$; compare models with each other.
- The free PGD band spans 0.027 to $0.25\,h$/Mpc and boosts large-scale growth (1.22 at $\ell = 114$) rather than sharpening halos; the bounded fit sits on its bound ($k_s = 0.32\,h$/Mpc).
- Every ratio includes the same particle shot noise, $\sum_i w_i^2\, 4\pi/N_i$ through the painting kernel ($N_i$ = 2 to 630 million images per shell): 6% of the reference at $\ell = 911$ and 13% at 1447. Subtracted, the emulator is 0.95 and 1.04 of the reference, and PM 0.73 and 0.67.
- On a periodic box at the Quijote cosmology (panel a), the emulator's power is PM's at $k \le 0.3\,h$/Mpc and 1.16 and 1.38 times PM's at $k = 1$ and $1.5\,h$/Mpc at $z = 0$, flat against HMcode-2020 within the box's 10% sample variance.

Numbers from `validation/validate_subgrid.py` (stages `fit`, `simulate`, `compare`, `emubox`) and `validation/plot_subgrid.py`.

## Limitations

- On CPU the emulator costs about 10 s per $32^3$ block, 12 minutes per $128^3$ node on 8 shared cores; a $512^3$ lightcone needs a GPU: `sbatch --gpus=1 validation/slurm/run.sh python validation/validate_subgrid.py simulate --model emulator --n 512 --box 1000 --tile 64 --n-shells 16`.
- A gradient recomputes each block and keeps only its residual-block inputs: 4.4 GB at `tile` 32, 3.0 GB at 16, and 45 s per $8^3$ block on 8 shared cores.
- The emulator only knows $\Lambda$CDM with $0.1 < \Omega_m < 0.5$; `w0` enters only the distances and growth.
- We fitted PGD at `nside` 512 to fit 4 GB, which hides $\ell \gtrsim 800$ from the fit.
