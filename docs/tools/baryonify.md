# `baryonify`: baryonification and gas painting of shells around haloes

`baryonify` corrects an N-body shell for baryons at the map level, halo by halo, and paints the same haloes' hot gas onto maps.
It reimplements in JAX the map-level algorithm of BaryonForge (Anbajagane, Pandey & Chang 2024) with the Schneider et al. (2019) halo model.
`halo_table` tabulates, on a grid of redshift, $M_{200c}$ and concentration, the radial displacement that turns a dark-matter-only halo's projected mass into the baryonified one, and the projected Compton-$y$ and optical depth $\tau$.
`baryonify_shell` moves each pixel's content by the sum of displacements of the haloes around it, conserving mass exactly; `paint_shell` sums projected profiles at pixel centres.
Everything from the 55 parameters of `S19_PARAMS` to the maps is differentiable, and the reverse pass does not store per-pair intermediates.
Unlike [`baryons`](baryons.md), which suppresses the power spectrum, this changes peaks and the one-point PDF too, but needs haloes.

**Narcissus has no halo finder yet.**
An external halo lightcone from the shell's own simulation is right for both operations.
Haloes from [`sample_halo_galaxies`](clustering.md) are linearly biased Poisson draws, not the shells' own collapsed structures: fine for painting $y$ and $\tau$, wrong for `baryonify_shell` (it would push mass out of places holding no halo), and their cross-correlation with the matter lacks its one-halo term. Their masses are $M_{200m}$; convert to $M_{200c}$.

## Usage

```python
from narcissus.fields import baryonify as bfy

pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M)               # host, once per catalogue
table = bfy.halo_table(bfy.S19_PARAMS, cosmo, z_nodes, M_nodes, c_nodes,
                       proj_cutoff=(chi_hi - chi_lo) / 2)            # differentiable in params
shell_bary = bfy.baryonify_shell(shell, pairs, table, z, M, c)
y = bfy.paint_shell(bfy.halo_pairs(cosmo, nside, theta, phi, z, M, min_pixels=0), table, z, M, c, field="y")
```

Units are comoving Mpc and $M_\odot$ without $h$. Haloes read the table multilinearly, clamped at its edges, so its nodes must cover the catalogue (2 redshifts × 20 masses × 6 concentrations per shell sufficed below).

## Validation

Against BaryonForge (c0326f6) on its example nside-1024 particle shell ($0.213 < z < 0.240$) and 18,512 haloes above $10^{14}\,M_\odot$, 50.4 million halo–pixel pairs within $20 R_{200c}$:

- Discs match `healpy.query_disc` exactly. Displacement tables agree with BaryonForge run to convergence to $5.1\times10^{-5} R_{200c}$ (displacements reach $0.20 R_{200c}$), $y$ to $4.6\times10^{-4}$, $\tau$ to $1.5\times10^{-4}$; BaryonForge's default precision is itself 0.9% off in $y$.
- End to end, the baryonified map differs by $2.2\times10^{-4}$ rms against a 0.60 rms change; $C_\ell^{\rm bary}/C_\ell^{\rm orig}$ (0.82 at $\ell = 2000$) agrees to $1.3\times10^{-5}$ for $100 \le \ell \le 2000$, peak counts above $\nu = 2$ to 0.34% (baryons change them 13%), the PDF to $5.7\times10^{-4}$, the $y$ map to $5.8\times10^{-5}$ of its maximum.
- Gradients with respect to $\log_{10} M_c$, $\theta_{\rm ej}$, $\eta$ match central finite differences (step $3\times10^{-5}$; the bilinear redistribution is piecewise linear, so a $10^{-3}$ step is 0.8% off) to $2.5\times10^{-5}$ for the map and $10^{-7}$ for $y$.
- On 2 CPU threads, a new parameter set costs 4.5 s (tables) + 6.5 s (map) against BaryonForge's 32 + 19 s; painting $y$ takes 1.8 s against 12 s. Pair finding adds 18 s once per catalogue. Peak memory is 2.8 GB against BaryonForge's 1.4 GB, since narcissus holds every pair.

Numbers from `scripts/validate_baryonify.py` (BaryonForge side: `scripts/baryonify_reference.py`) and `scripts/bench_baryonify.py`.

![Displacement and y tables against BaryonForge, shell power-spectrum ratio, the most massive halo's cutout before and after, and peak and PDF ratios](../figures/baryonify_validation.png)

*Tables, spectrum ratio, peaks and PDF land on BaryonForge's; the spectrum ratio turns up above $\ell \approx 1500$ in both codes, presumably shot noise at two particles per pixel.*

## Limits

- Validated at nside 1024, one shell at $z \approx 0.23$, haloes above $10^{14}\,M_\odot$; not yet on GPU or at nside 4096, where the pair indices alone reach about 7 GB.
- Both codes share narcissus's linear correlation function, so the two-halo term is not independently checked.
- Profiles are evaluated at pixel centres without a pixel window; haloes under four pixels are baryonified on the four pixels around their centre.
- Gradients are checked with respect to model parameters only; halo positions are fixed by `halo_pairs`.
- Schneider et al. (2019) profiles only; no CIB or radio sources.
