# `alignments`: intrinsic alignments on the lightcone

Galaxies are stretched by the tidal field around them, so their intrinsic shapes correlate with each other (the II term) and with the lensing shear of galaxies behind them (the GI term).
`alignments` builds the intrinsic shear $\gamma^I$ of every matter shell, or of every source bin, from the shells' density, as spin-2 harmonic coefficients in the convention of [`lensing`](lensing.md); [`catalog.paint_sources`](catalog.md) adds it to each galaxy's intrinsic ellipticity.
It offers the non-linear alignment model (NLA), with redshift and luminosity scaling, and tidal alignment and tidal torquing (TATT; Blazek et al. 2019), whose quadratic terms are drawn as a Gaussian field with the one-loop spectra from FAST-PT, correlated with the shell density.
Both are differentiable in their amplitudes, and TATT also in the linear power spectrum.
A third option, `infusion_intrinsic_shear`, forms density-weighted NLA and tidal torquing as products of the shell maps (Harnois-Déraps et al. 2026, arXiv:2509.25166). On a shell the tidal tensor restricted to the sky has trace $\delta/3$, so both terms collapse to $\gamma^I = [C_1 + (C_{1\delta} + C_2/3)\,\delta]\,\gamma[\delta]$, with $\gamma[\delta]$ the shear of a convergence equal to the shell density: non-Gaussian, but without the one-loop power of TATT.

## Usage

```python
import jax.numpy as jnp
from narcissus.fields import alignments, lensing

p = alignments.shell_nz_weights(shells, z, nz)                     # (B, S): bin fraction in each shell
f = alignments.nla_amplitude(cosmo, z_eff, a_ia=1.0, eta=0.0)      # (S,) NLA coefficient C_1(z)
ia_alm = alignments.intrinsic_shear_alm(delta_alm, f, weights=p)   # (B, 2, nalm), one field per bin

basis = alignments.tatt_basis_pk(k, pk_lin_z0)                     # one-loop TATT basis
basis_cls = alignments.tatt_shell_spectra(cosmo, shells, lmax, k, basis)
c1, c1d, c2 = alignments.tatt_amplitudes(cosmo, z_eff, a1=0.7, bias_ta=1.0, a2=-1.4)
ia_alm = alignments.tatt_intrinsic_shear_alm(delta_alm, cls, basis_cls, c1, c1d, c2, key, weights=p)

g1_i, g2_i = alignments.intrinsic_shear_at(ra, dec, ia_alm, index=tomo_bin)

gamma_delta = jnp.stack([lensing.kappa_to_shear(d) for d in delta_maps])          # (S, 2, npix)
ia_maps = alignments.infusion_intrinsic_shear(delta_maps, gamma_delta, c1, c1d, c2, weights=p)
```

With `weights`, each source bin gets one field whose II and GI spectra equal those of galaxies spread over the shells; without, there is one field per shell, so source clustering and alignment can share the same density.
`tatt_amplitudes` follows CCL's `translate_IA_norm` in the DES convention.
NLA weights can be stacked under the Born source weights so lensing and intrinsic convergence come out of one streaming pass.

## Validation

Setup: 65 shells of 100 Mpc to $z = 3$ and three Gaussian source bins, every code given CCL's nonlinear $P(k)$, over $100 \le \ell \le 1500$.

- The NLA amplitude $C_1(z)$ matches CCL 3.3.6 to $1.7\times10^{-4}$.
- NLA GI and II spectra of the shell construction are 1.002–1.005 and 0.992–0.995 of CCL.
- DES Y3-like TATT ($A_1 = 0.7$, $b_{\rm TA} = 1$, $A_2 = -1.4$) gives GI 0.983–0.991 and II 0.990–0.995 of CCL with FAST-PT.
- For $A_1 = 1$, $b_{\rm TA} = 1$, $A_2 = 1$, II is 1.000–1.009 in the upper bins but 1.093 in the lowest (see Limits).
- Ten lognormal mocks reproduce the construction's own GI, II and BB spectra within 1% for $100 \le \ell \le 700$.
- NLA maps for 40 shells and 4 bins at `nside = 1024` take 2.0 s on 8 cores, against 8.7 s for GLASS and 12.6 s for UFalcon; peak memory is 9.8 GiB against their 7.6 GiB.

- `infusion_intrinsic_shear` equals NLA to $10^{-15}$ with $C_{1\delta} = C_2 = 0$, and its torquing term equals $\delta$NLA with $C_{1\delta} = C_2/3$ (`tests/test_halo_alignments.py`). Its effect on peaks and the PDF, next to TATT and halo alignments, is in [Intrinsic alignments beyond two points](../studies/ia-higher-order.md).

Numbers from `scripts/validate_alignments.py` and `scripts/bench_alignments.py`.

![GI, II and BB spectra of NLA and two TATT models from narcissus shells and mocks against CCL](../figures/alignments_validation.png)

*The shell construction and the mocks follow CCL for NLA and both TATT models, except where the DES-like GI changes sign near $\ell = 400$.*

## Limits

- The TATT quadratic terms have the right two-point functions but Gaussian statistics.
- Where one-loop TATT violates $P_{II}P_{\delta\delta} \geq P_{\delta I}^2$, as in the lowest bin above, the residual spectra are clipped and II comes out above the model.
- Below $\ell \approx 10$ the shells differ from CCL by up to 10% (GI) and 20% (II) because CCL uses the Limber approximation and the shell spectra do not.
- $C_1(z)$ is evaluated at each shell's effective redshift rather than integrated across it.
- Central and satellite alignments inside haloes are in [`halo_alignments`](halo_alignments.md), on halo-occupation catalogues.
- The infusion's tidal torquing is degenerate with density weighting on a shell and responds to $A_2$ with the opposite GI sign from one-loop TATT, so its amplitudes are not TATT's.
- The intrinsic shear is added linearly to the shape noise, the weak-alignment limit.
