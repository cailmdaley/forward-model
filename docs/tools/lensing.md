# `lensing`: Born convergence and shear

`lensing` turns matter shells into weak-lensing fields: it sums the shells into convergence $\kappa$ in the Born approximation, for every shell, for tomographic source bins defined by their $n(z)$, and for the CMB last-scattering surface.
By default it integrates the lensing kernel over each shell's radial cell with 16-node Gauss-Legendre quadrature, so sources inside a cell are lensed by the matter in front of them; `quadrature=False` reproduces GLASS's point-sampled multi-plane sum.
It converts convergence to shear $\gamma$ with the spin-2 Kaiser-Squires relation in harmonic space, and `shear_to_kappa` inverts it on the full sky.
Everything is differentiable with respect to the shells, the weights and $\Omega_m$.

## Usage

```python
from narcissus.fields import lensing

res = lensing.born_lensing(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                           nz_weights=nz, chi_sources=chi_src, return_shells=False)
kappa = res.kappa_sources                                          # (B, npix), one map per source bin

kappa_alm = lensing.kappa_to_alm(kappa, lmax=lmax)                 # HEALPix or GL map
shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=lmax)   # (2, nalm), [E, B]
gamma = lensing.kappa_to_shear(kappa, lmax=lmax, nside=nside)      # (2, npix), [gamma1, gamma2]
kappa_e, kappa_b = lensing.shear_to_kappa(gamma, lmax=lmax)
```

Distances `chi` are in units of $c/H_0$ and, with `z_eff` and `h_over_h0`, come from [`theory`](theory.md); passing `chi_cmb` adds the CMB convergence (see [`cmb`](cmb.md)).
Shells may be HEALPix maps or Gauss-Legendre (GL) grids from [`lognormal`](lognormal.md); on a GL grid the shear analysis is exact.
For many shells under reverse-mode differentiation, `stream_born_lensing_from_key` draws, correlates, exponentiates and sums the shells one at a time in a checkpointed scan, holding one shell in memory.
`camb_matter_shell_cls` returns CAMB shell spectra for total matter (`delta_tot`), which lensing needs.
To paint shear at galaxy positions, hand `shear_alm` to [`catalog`](catalog.md).

## Validation

- Born convergence with `quadrature=False` matches GLASS to 5.8e-12 and 5.7e-12 relative RMS at `nside` 256 and 1024, and shear matches `glass.from_convergence` to 5.9e-12 and 5.7e-12.
- Ensemble convergence and shear spectra agree with GLASS and theory within sample variance (ratio 1.0006 to 1.0007), with $B/E < 10^{-13}$.
- `shear_to_kappa` recovers the input convergence at `nside = 1024` to 1.1e-13 relative RMS from an exact shear map.
- CMB lensing convergence and its cross-spectra with source bins match CAMB to within 0.05% with 16-node weights.
- On linear shell windows 120 Mpc thick, the shear power bias against continuum Limber theory for a $z = 0.3$ source bin is −0.53% with 16-node weights, against −1.08% with point weights.
- At UNIONS scale (54 shells, `lmax = 8192`, 4 source bins in `float32`, 32 CPUs), `stream_born_lensing_from_key` runs in 86.9 s steady state with 11.2 GiB peak memory, against ~58 GB when all shell latents are held at once.

Speed and memory against GLASS are on the [benchmarks page](../benchmarks.md).
Shell-thickness numbers from `scripts/validate_born_weights.py`.

![Shear power bias of point and 16-node Born weights across source redshift and shell thickness](../figures/born_weights_bias.png)

*16-node quadrature halves the shear power bias of point-sampled Born weights on linear windows, most at low source redshift.*

## Limits

- Born approximation: against ray tracing the convergence power shifts by less than $10^{-3}$ for $\ell \le 3000$, but the skewness and PDF of 2-arcmin maps of $z = 2$ sources are biased by about 2 Stage-IV standard deviations ([Born against ray tracing](../studies/born-vs-raytrace.md)); use [`raytrace`](raytrace.md) for those.
- Discrete shells still underestimate power slightly, by −0.53% at $z = 0.3$ and −0.15% at $z = 1.2$ for 120 Mpc linear shells with 16-node weights.
- The weights assume total-matter shells; CDM-only shells bias lensing high by about 1%.
- `shear_to_kappa` assumes the full sky: with a 5,000 deg² cap, the $\kappa_E$ error is 38% of the convergence RMS within 0.25 deg of the edge and 2% at 8 to 12 deg. For masked maps use [`condition`](condition.md).
- HEALPix shear is approximate at the $10^{-6}$ level with the default analysis.
