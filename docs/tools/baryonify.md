# `baryonify`: halo-based baryonification and gas painting of shells

## What it does

`baryonify` corrects a dark-matter-only lightcone shell for baryons at the map level, halo by halo, and paints the hot gas of the same haloes onto maps.
It is a JAX reimplementation of the map-level algorithm of BaryonForge (Anbajagane, Pandey & Chang 2024) with the halo model of Schneider et al. (2019): a truncated NFW halo, a central galaxy, a cored gas profile whose inner slope depends on mass through $M_c$, adiabatically relaxed collisionless matter and a two-halo term.

One table of projected profiles drives both operations:

- `halo_table(params, cosmo, z, M, c, proj_cutoff=...)` builds, on a grid of redshift, $M_{200c}$ and concentration, the displacement $d(R)$ that makes a dark-matter-only halo's projected mass inside $R$ equal the baryonified halo's inside $R + d$ (cylinders of depth $2\,$`proj_cutoff`, half the shell thickness), and the projected Compton-$y$ (hydrostatic pressure with a non-thermal fraction) and Thomson optical depth $\tau$.
- `halo_pairs(cosmo, nside, theta, phi, z, M)` finds, once per catalogue, every pixel within $\epsilon_{\max} R_{200c}$ (20 by default) of every halo, on the host.
- `baryonify_shell(shell, pairs, table, z, M, c)` moves each pixel's content radially by the sum of the displacements of the haloes around it and redistributes it bilinearly onto the four pixels around its new position; mass is conserved exactly.
- `paint_shell(pairs, table, z, M, c, field="y" | "tau")` sums each halo's projected profile at the pixel centres.

Everything from the 55 parameters of `S19_PARAMS` (feedback, stellar and non-thermal pressure) to the maps is differentiable, with a reverse pass whose memory does not grow with the number of halo–pixel pairs.
This is the map-level complement to [`baryons`](baryons.md), which applies a feedback suppression to the power spectrum: `baryons` is right for [`lognormal`](lognormal.md) shells, which have no haloes to move mass around; `baryonify` is right for N-body shells with a halo catalogue, and it changes the higher-order statistics (peaks, the one-point PDF) as well as the spectrum.

**Narcissus has no halo finder yet**, so the haloes come from outside:

- **An external halo lightcone** from the same simulation as the shell (as in the validation below): haloes sit on the matter peaks they belong to, so the baryonified map is right, one-halo term included.
- **Haloes from [`sample_halo_galaxies`](clustering.md)**, drawn from the shells as a Poisson sample with linear bias $b_h(M, z)$: they trace the matter on large scales but are not centred on the shells' own collapsed structures, so `baryonify_shell` would push mass out of places that hold no halo. Use them for painting $y$ and $\tau$ (correct one-halo autocorrelation, linear-bias two-halo term), not for baryonifying, and know that their cross-correlation with the matter (tSZ $\times$ lensing) lacks its one-halo term. Their masses are $M_{200m}$ and must be converted to $M_{200c}$ first.

## Use it

```python
import jax.numpy as jnp
from narcissus.fields import baryonify as bfy

# halo lightcone: colatitude theta, longitude phi (radians), z, M_200c (Msun), concentration c
pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M)                     # once per catalogue
paint_pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M, min_pixels=0)
table = bfy.halo_table(bfy.S19_PARAMS, cosmo, z_nodes, M_nodes, c_nodes,
                       proj_cutoff=(chi_hi - chi_lo) / 2)                  # (z, M, c, r) grid
shell_bary = bfy.baryonify_shell(shell, pairs, table, z, M, c)             # mass per pixel in, mass per pixel out
y = bfy.paint_shell(paint_pairs, table, z, M, c, field="y")
tau = bfy.paint_shell(paint_pairs, table, z, M, c, field="tau")

loss = lambda p: jnp.sum(bfy.baryonify_shell(shell, pairs, bfy.halo_table(p, cosmo, z_nodes, M_nodes, c_nodes,
                                             proj_cutoff=pc), z, M, c) ** 2)
grads = jax.grad(loss)({k: jnp.asarray(v) for k, v in bfy.S19_PARAMS.items()})
```

Units are comoving Mpc and solar masses without $h$; halo masses are $M_{200c}$.
Haloes read the table multilinearly in $\ln(1+z)$, $\ln M$ and $c$, clamped at its edges, so the node grid must cover the catalogue; 2 redshift, 20 mass and 6 concentration nodes per shell were enough for the agreement below.
Haloes with fewer than four pixel centres in their disc are baryonified on the four pixels around their centre, as BaryonForge does; painting uses pixel centres only (`min_pixels=0`).
`duffy08_concentration(M, z, h)` and `r200c(cosmo, M, z)` are provided for the catalogue side.

## Checked against

BaryonForge (commit c0326f6, MIT) on the nside-1024 particle-count shell at $0.213 < z < 0.240$ and its 18,512 haloes above $10^{14}\,M_\odot$ from the Ulagam simulations, the data of BaryonForge's example notebooks 04 and 05.
Concentrations are Duffy et al. (2008) with 0.15 dex scatter; $\epsilon_{\max} = 20$, `proj_cutoff` = 52.8 Mpc, 50.4 million halo–pixel pairs.
Both codes use narcissus's linear correlation function for the two-halo term, so that term is not independently checked.

![baryonify validation](../figures/baryonify_validation.png)

| What | Reference | Agreement |
|---|---|---|
| `halo_pairs` discs | `healpy.query_disc` for every halo | identical (0 pixels differ) |
| Displacement table, $0.01 < r/R_{200c} < 10$ | BaryonForge converged (100 line-of-sight points per decade, CLM tolerance $10^{-8}$, 5000-step pressure integral) | $5.1\times10^{-5} R_{200c}$ maximum, against displacements up to $0.20 R_{200c}$ |
| $y$ and $\tau$ tables, same range | same | $y$: $4.6\times10^{-4}$ maximum, $5.7\times10^{-5}$ median relative; $\tau$: $1.5\times10^{-4}$ maximum |
| Same tables | BaryonForge at its default precision | $1.7\times10^{-3} R_{200c}$; $y$ and $\tau$ 0.6%–0.9% (BaryonForge's 10-per-decade line-of-sight grid and 500-step pressure integral, not narcissus) |
| `baryonify_shell` and `paint_shell` fed BaryonForge's own tables | BaryonForge `BaryonifyShell`, `PaintProfilesShell` | $9.9\times10^{-6}$ counts per pixel maximum (mean 2.05); total mass identical; $y$ map $8\times10^{-9}$ of its maximum |
| End to end, baryonified shell | BaryonForge converged | rms pixel difference $2.2\times10^{-4}$, against a 0.60 rms change from baryonification |
| $C_\ell^{\rm bary}/C_\ell^{\rm orig}$, $100 \le \ell \le 2000$ | same | $1.3\times10^{-5}$ maximum difference (the ratio is 0.82 at $\ell = 2000$); BaryonForge default differs from converged by $2.2\times10^{-3}$ |
| Peak counts, $\nu > 2$, 10′ FWHM | same | 0.34% maximum, against a 13% change from baryonification |
| One-point PDF, same smoothing | same | $5.7\times10^{-4}$ maximum relative |
| End to end, $y$ map | BaryonForge `PaintProfilesShell` (converged tables) | $5.8\times10^{-5}$ of the maximum; $2.8\times10^{-4}$ relative where $y > 10^{-3} y_{\max}$; $C_\ell$ to $1.3\times10^{-4}$ |
| Gradients of a random projection of the baryonified map and of $\sum y^2$ with respect to $\log_{10} M_c$, $\theta_{\rm ej}$, $\eta$ (2,000 most massive haloes) | central finite differences, step $3\times10^{-5}$ | baryonified map: $\le 2.5\times10^{-5}$ relative; $y$: $\le 9\times10^{-8}$ |

The rise of the spectrum ratio above $\ell \approx 1500$ in the figure is common to both codes; the shell holds two particles per pixel, so shot noise, which moving pixel contents does not remove, takes over the spectrum there (an inference, not a separate test).
Finite differences of the baryonified map need a small step: the bilinear redistribution is piecewise linear in the displacement, so a step of $10^{-2}$ in $\eta$ is 5% off the exact gradient, $10^{-3}$ 0.8%, and $3\times10^{-5}$ $2\times10^{-5}$.

Speed and memory on 2 CPU threads of a shared machine (same data):

| Step | narcissus | BaryonForge |
|---|---|---|
| Pair finding (host NumPy) | 18 s | inside its map loop |
| Tables (displacement, $y$, $\tau$) | 4.5 s (after compilation; converged precision) | 32 s default, 94 s converged |
| Baryonify the shell | 6.5 s | 19 s |
| Paint $y$ | 1.8 s | 12 s |
| Gradient with respect to the parameters (2,000 haloes) | 14 s (baryonify), 10 s (paint), table included | none |
| Peak memory, pairs + table + one map | 2.8 GB (baryonify), 2.9 GB (paint); 2.6 GB once the pairs are found | 1.4 GB for its whole reference run (tables at two precisions, three maps) |

Pair finding is the slowest step but runs once per halo catalogue: a new set of parameters costs a table and a map, 11 s here against BaryonForge's 51 s at its default precision.
narcissus holds every halo–pixel pair in memory (about 17 bytes each on the device) where BaryonForge loops over haloes; that is the price of a single differentiable scatter, and it grows with $n_{\rm side}^2$.

```bash
python scripts/validate_baryonify.py --setup <workdir>      # grids and concentrations
bfvenv/bin/python scripts/baryonify_reference.py <workdir>  # BaryonForge, in its own environment
python scripts/validate_baryonify.py <workdir>              # results/baryonify_validation.json
python scripts/plot_baryonify.py <workdir>                  # docs/figures/baryonify_validation.png
python scripts/bench_baryonify.py <workdir> baryonify       # results/bench_baryonify.jsonl
```

## Limits

- Validated at nside 1024 on one shell at $z \approx 0.23$ with haloes above $10^{14}\,M_\odot$; not yet on a GPU or at nside 4096, where the pair arrays reach roughly 14 GB.
- No halo finder (see above); external halo lightcones only for `baryonify_shell`.
- Profiles are evaluated at pixel centres, with no pixel-window convolution, so haloes smaller than a pixel are painted undersampled and baryonified on four pixels.
- Schneider et al. (2019) profiles only; no CIB or radio sources.
- Gradients are checked with respect to the model parameters only. Halo positions are fixed by `halo_pairs`; gradients with respect to halo mass and concentration exist through the table interpolation but are piecewise (multilinear) and untested.
