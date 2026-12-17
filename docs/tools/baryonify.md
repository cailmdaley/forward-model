# `baryonify`: baryonification and gas painting of shells around halos

`baryonify` corrects an N-body shell for baryons at the map level, halo by halo, and paints the hot gas of the same halos onto maps.
It reimplements in JAX the map-level algorithm of BaryonForge (Anbajagane, Pandey & Chang 2024), with the Schneider et al. (2019) halo model.
`halo_table` tabulates three quantities on a grid of redshift, $M_{200c}$, and concentration:

- the radial displacement that turns the projected mass of a dark-matter-only halo into the baryonified one,
- the projected Compton-$y$,
- the projected optical depth $\tau$.

`baryonify_shell` moves the content of each pixel by the summed displacements of the halos around it, and conserves mass exactly.
`paint_shell` sums projected profiles at pixel centers.
Everything from the 55 parameters of `S19_PARAMS` to the maps is differentiable, and the reverse pass doesn't store per-pair intermediates.
[`baryons`](baryons.md) suppresses the power spectrum; `baryonify` also changes the peaks and the one-point probability density function (PDF), but it needs halos.

**`narcissus` has no halo finder.**
For both operations, use an external halo lightcone from the same simulation as the shell.
Halos from [`sample_halo_galaxies`](clustering.md) are linearly biased Poisson draws, not the collapsed structures of the shell itself.
They're fine for painting $y$ and $\tau$.
Don't pass them to `baryonify_shell`, which would push mass out of places that contain no halo.
Their cross-correlation with the matter also lacks the one-halo term.
Their masses are $M_{200m}$, so convert them to $M_{200c}$.

## Usage

```python
from narcissus.fields import baryonify as bfy

pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M)               # host, once per catalogue
table = bfy.halo_table(bfy.S19_PARAMS, cosmo, z_nodes, M_nodes, c_nodes,
                       proj_cutoff=(chi_hi - chi_lo) / 2)            # differentiable in params
shell_bary = bfy.baryonify_shell(shell, pairs, table, z, M, c)
y = bfy.paint_shell(bfy.halo_pairs(cosmo, nside, theta, phi, z, M, min_pixels=0), table, z, M, c, field="y")
```

Units are comoving Mpc and $M_\odot$ without $h$.
`baryonify_shell` and `paint_shell` interpolate the table multilinearly and clamp at its edges, so choose nodes that cover the catalog.
For the validation below, 2 redshifts × 20 masses × 6 concentrations per shell were enough.

## Validation

We compared `baryonify` with BaryonForge (c0326f6) on the BaryonForge example particle shell at `nside` 1024 ($0.213 < z < 0.240$), with 18,512 halos above $10^{14}\,M_\odot$ and 50.4 million halo–pixel pairs within $20 R_{200c}$.

- The pixel disks match `healpy.query_disc` exactly.
- Against BaryonForge run to convergence, the displacement tables agree to $5.1\times10^{-5} R_{200c}$ (displacements reach $0.20 R_{200c}$), $y$ to $4.6\times10^{-4}$, and $\tau$ to $1.5\times10^{-4}$.
  At its default precision, BaryonForge itself is 0.9% off in $y$.
- End to end, the two baryonified maps differ by $2.2\times10^{-4}$ rms, against a 0.60 rms change from baryonification.
  $C_\ell^{\rm bary}/C_\ell^{\rm orig}$ (0.82 at $\ell = 2000$) agrees to $1.3\times10^{-5}$ for $100 \le \ell \le 2000$.
  Peak counts above $\nu = 2$ agree to 0.34%, where baryons change them by 13%.
  The PDF agrees to $5.7\times10^{-4}$, and the $y$ map to $5.8\times10^{-5}$ of its maximum.
- Gradients with respect to $\log_{10} M_c$, $\theta_{\rm ej}$, and $\eta$ match central finite differences with a step of $3\times10^{-5}$, to $2.5\times10^{-5}$ for the map and $10^{-7}$ for $y$.
  The bilinear redistribution is piecewise linear, so a $10^{-3}$ step is 0.8% off.
- On 2 CPU threads, a new parameter set takes 4.5 s for the tables and 6.5 s for the map, against 32 s and 19 s for BaryonForge.
  Painting $y$ takes 1.8 s against 12 s, and pair finding adds 18 s once per catalog.
  Peak memory is 2.8 GB against 1.4 GB for BaryonForge, because `baryonify` stores every pair.

We computed these numbers with `scripts/validate_baryonify.py`, `scripts/baryonify_reference.py` for the BaryonForge side, and `scripts/bench_baryonify.py`.

![Displacement and y tables against BaryonForge, shell power-spectrum ratio, the most massive halo's cutout before and after, and peak and PDF ratios](../figures/baryonify_validation.png)

*The tables, spectrum ratio, peaks, and PDF agree with BaryonForge's; in both codes the spectrum ratio turns up above $\ell \approx 1500$, probably from shot noise at two particles per pixel.*

## Limitations

- We validated `baryonify` at `nside` 1024 on one shell at $z \approx 0.23$, with halos above $10^{14}\,M_\odot$.
  We haven't validated it on GPU or at `nside` 4096, where the pair indices alone take about 7 GB.
- Both codes use the linear correlation function from `narcissus`, so the comparison doesn't check the two-halo term independently.
- `baryonify` evaluates profiles at pixel centers, without a pixel window.
  For halos smaller than four pixels, it baryonifies the four pixels around the halo center.
- We checked gradients only with respect to model parameters; `halo_pairs` fixes the halo positions.
- `baryonify` implements only the Schneider et al. (2019) profiles, and doesn't paint the cosmic infrared background (CIB) or radio sources.
