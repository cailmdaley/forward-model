# `nbody` beyond the mesh: PGD and the N-body emulator

A particle-mesh (PM) force is softened at the mesh cell, so [`nbody`](nbody.md) shells miss power and non-Gaussianity at small scales, most of all at low redshift.
`nbody` offers two corrections, both differentiable.
`pm_shells(..., pgd=Pgd(...))` applies the potential-gradient-descent (PGD) shift of Dai, Feng & Seljak (2018) to the particles before they're painted: it moves each particle by $\alpha a^\mu$ times the PM force with its Poisson kernel multiplied by $\exp[-(k_l/k)^2 - (k/k_s)^4]$.
`emulator_shells` replaces the dynamics with the field-level emulator of Jamieson et al. (2025, arXiv:2408.07699), `jax_nbody_emulator`: a styled V-Net that maps the Zel'dovich displacement to the N-body displacement at growth $D_1$, trained on Quijote at $1.95\,h^{-1}$Mpc particle spacing.
We evaluate it at a node on every `shells_per_node`-th shell edge and move each particle linearly in $D_1$ between nodes to its lightcone crossing.

## Usage

```python
pgd = nbody.Pgd(alpha=0.13, mu=-0.21, k_l=0.0186, k_s=0.176)   # Mpc^-1; fitted below
shells = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=1024, pgd=pgd)

# pip install narcissus[nbody-emulator]; box / n must be 1000/512 Mpc/h
shells = nbody.emulator_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=1024,
                               shells_per_node=2, tile=32)
```

`emulator_displacement` gives the emulated displacement of a periodic box at one $D_1$.
It pads the box periodically by the network's 48-cell reach and evaluates it in `tile`$^3$ blocks; each block is recomputed in reverse mode, so a gradient holds one block's activations.
`nbody` runs the network through its own channels-last forward pass with the package's weights, because XLA on CPU runs the package's channels-first convolutions about 15 times slower inside a loop; a test checks the two agree to $10^{-4}$.

## Validation

We ran $128^3$ particles in a $250\,h^{-1}$Mpc box (the emulator's spacing) to 11 shells ($z = 0.64$) at `nside` 1024 and compared with the Takahashi et al. (2017) lightcone through the same painting kernel and the UNIONS-like Born weights ($z_s = 0.64$).
We fitted the four PGD parameters by L-BFGS with gradients through the lightcone, on realization `r000` with its own white noise, and checked everything on the held-out realization `r001`:

| Model | $C_\ell^{\kappa\kappa}$ / ref. at $\ell$ = 227, 455, 911, 1447 | Skewness / ref. at 2', 5', 10' | Peaks $\nu \ge 3$ (5') | Wall time |
|---|---|---|---|---|
| PM, 2x mesh | 0.91, 0.85, 0.78, 0.79 | 0.72, 0.74, 0.79 | 0.70 | 8873 s on 2 cores |
| PM + PGD, free band | 1.04, 0.93, 0.88, 0.90 | 0.79, 0.80, 0.83 | 0.88 | 2312 s on 8 shared cores |
| PM + PGD, $k_l \ge 0.3\,h$/Mpc | 0.99, 0.92, 0.85, 0.87 | 0.80, 0.82, 0.85 | 0.82 | 1931 s on 8 shared cores |
| emulator, a node every 2 shells | 0.95, 0.96, 1.01, 1.17 | 0.85, 0.89, 0.93 | 1.07 | 5609 s on 8 shared cores |

Against `r000`, the fit realization, every number is within 0.03 of these.

![Sub-grid comparison](../figures/nbody_subgrid.png)

- The small box lacks long modes, so every model is 5% to 15% low at $\ell \lesssim 500$; compare models with each other.
- The fitted PGD band collapses onto $k \approx 0.3\,h$/Mpc ($k_l \to k_s$), with or without a bound $k_l \ge 0.3\,h$/Mpc: it boosts large-scale growth, overshooting $C_\ell^{\kappa\kappa}$ by 20% at $\ell \approx 100$, rather than sharpening halos.
- The emulator restores the small-scale power and the high peaks; above $\ell \approx 1000$ it exceeds the reference by up to 17%, part of which is particle shot noise that the comparison does not subtract.
- On a periodic box at the Quijote cosmology (panel a), the emulator's power spectrum equals PM's at $k \le 0.3\,h$/Mpc and is 1.16 and 1.38 times PM's at $k = 1$ and $1.5\,h$/Mpc at $z = 0$; against HMcode-2020 it stays flat to $k = 1.5\,h$/Mpc within the single box's 10% sample variance, consistent with the published accuracy.

Numbers from `scripts/validate_subgrid.py` (stages `fit`, `simulate`, `compare`, `emubox`) and `scripts/plot_subgrid.py`.

## Limitations

- On CPU the emulator costs about 10 s per $32^3$ block, so 12 minutes per $128^3$ node on 8 shared cores; a $512^3$ lightcone needs a GPU. Run `sbatch --gpus=1 slurm/run.sh python scripts/validate_subgrid.py simulate --model emulator --n 512 --box 1000 --tile 64 --n-shells 16`.
- The emulator's gradient needs about 10 GB at $16^3$ (one block's activations); run `tests/test_nbody.py::test_emulator_shells_gradients` with `slurm/run_tests.sh` on a node with 32 GB.
- The emulator only knows $\Lambda$CDM with $0.1 < \Omega_m < 0.5$ at its training spacing; `w0` enters only the distances and growth.
- We fitted PGD at `nside` 512 to fit 4 GB, which hides $\ell \gtrsim 800$ from the fit; a sub-grid PGD needs a fit at higher resolution in a larger box.
