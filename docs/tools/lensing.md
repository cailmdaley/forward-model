# `lensing`: Born convergence and shear

## What it does

`lensing` turns matter shells into weak-lensing fields.
It sums the shells into convergence $\kappa$ with the Born approximation, in the same multi-plane recurrence GLASS uses, for every shell, for tomographic source bins defined by their $n(z)$, and for the CMB last-scattering surface.
It then converts convergence to shear $\gamma$ through the spin-2 Kaiser-Squires relation in harmonic space, $E_{\ell m} = -\sqrt{(\ell+2)(\ell-1)/[\ell(\ell+1)]}\,\kappa_{\ell m}$, $B_{\ell m} = 0$.
Everything is differentiable with respect to the shells, the weights and $\Omega_m$.

It also provides the CAMB shell spectra lensing needs: `camb_matter_shell_cls` returns total-matter shells, which GLASS's own CAMB helper does not ([neutrinos](../validation/neutrinos.md)).

## Use it

```python
import jax.numpy as jnp
from narcissus import lensing, theory

z_eff = jnp.array([s.zeff for s in shells])                                    # shells from theory.linear_windows
w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))   # in units of c / H0
h_over_h0 = theory.hubble_e(cosmo, z_eff)

res = lensing.born_lensing(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                           nz_weights=nz, return_shells=False)                 # nz: (S,) or (B, S)
kappa = res.kappa_sources                                                      # (npix,) or (B, npix)

kappa_alm = lensing.kappa_to_alm(kappa, lmax=lmax)                             # HEALPix or GL map
shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=lmax)               # (2, nalm), [E, B]
gamma = lensing.kappa_to_shear(kappa, lmax=lmax, nside=nside)                  # (2, npix), [gamma1, gamma2]
```

`born_lensing` returns `kappa_shells` (each shell's convergence, unless `return_shells=False`), `kappa_sources` (one map per source bin) and `kappa_cmb` (when you pass `chi_cmb`; see [`cmb`](cmb.md)).
`born_convergence` is the bare recurrence.
`nz_weights` are shell weights for each bin, normalised to sum to one as in `glass.multi_plane_weights`.

**Where the shells live.** Shell maps can be HEALPix `(S, npix)` or Gauss-Legendre `(S, ntheta, nphi)` ([`lognormal`](lognormal.md) with `grid="GL"`).
On a GL map, `kappa_to_alm` is exact in one pass; with `gl_oversample > 1`, pass `lmax` explicitly.
On a HEALPix map it uses pixel weights with one iteration if a pixel-weight file is found (`sht.load_pixel_weights`), otherwise uniform weights with three; `weights=` and `niter=` override, and `niter=0` with pixel weights reproduces `glass.from_convergence`.
For painting shear at galaxy positions, stop at `shear_alm` and hand it to [`catalog`](catalog.md).

**Many shells, gradients.** `stream_born_lensing(alms, variances, z_eff, w_lens, chi, h_over_h0, omega_m, nz_weights=..., grid=..., checkpoint=True)` starts from the correlated Gaussian $a_{\ell m}$ ([`lognormal.correlate_latents`](lognormal.md)) and runs synthesis, lognormal transform and Born summation one shell at a time inside a checkpointed `jax.lax.scan`, so reverse mode holds one shell map rather than all of them ([scaling](../validation/scaling.md#gradients-and-shell-count)).

**CAMB shells.** `camb_matter_shell_cls(pars, lmax, shells, target="delta_tot")` takes `camb.CAMBparams` and GLASS-style windows and returns `(S, S, lmax + 1)` spectra; `target="delta_nonu"` gives CDM plus baryons for galaxy clustering, `target="delta_cdm"` reproduces `glass.ext.camb.matter_cls`.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Born convergence from identical shells, `nside` 256 and 1024 | GLASS `MultiPlaneConvergence` | 5.8e-12 and 5.7e-12 relative RMS (CAMB's distance spline against flat $\chi_2 - \chi_1$) | [GLASS](../validation/glass.md#map-for-map) |
| Shear with GLASS's quadrature (pixel weights, `niter = 0`) | `glass.from_convergence` | 5.9e-12 and 5.7e-12 | [GLASS](../validation/glass.md#map-for-map) |
| Convergence and shear spectra, B modes, over ensembles | GLASS; theory | ratio 1.0006 to 1.0007, within sample variance; $B/E < 10^{-13}$ | [GLASS](../validation/glass.md#in-ensembles) |
| Shear accuracy of each analysis | exact bandlimited shear | GL 2.1e-13; pixel weights `niter = 1`, 9.3e-7 at `nside = 1024` | [speed](../validation/speed.md#accuracy-of-the-fast-modes) |
| Gradient of a masked shear bandpower, 1.3 million latents | central finite differences | 1.0e-11 (amplitude) | [GLASS](../validation/glass.md#gradients) |
| `camb_matter_shell_cls(target="delta_tot")`, $z$ = 0.2 to 5 | Limber projection of CAMB `delta_tot` | within 0.02% | [neutrinos](../validation/neutrinos.md) |
| Discrete Born shear, 54 shells, total-matter shells | CAMB `source_type="lensing"` | −0.32% at 120 Mpc, converging to zero as shells thin | [neutrinos](../validation/neutrinos.md#what-it-does-to-lensing) |
| CMB-lensing convergence | CAMB | see [`cmb`](cmb.md) | [`cmb`](cmb.md) |

The GLASS and neutrino comparisons used `ducc0 0.41.0`; the accuracy run used `0.42.0`.

![Ensemble convergence and shear spectra relative to GLASS and theory](../figures/cl_ratios_nside1024.png)

*Bottom panels: Born convergence and shear E-mode spectra of the last shell, `narcissus` over GLASS and each over theory, 16 realisations at `nside = 1024`. Above $\ell \approx 100$ all ratios are within 1%; below, the scatter is sample variance shared by both codes.*

## Limits

- **Born approximation.** No lens-lens coupling or ray deflection; post-Born corrections are absent.
- **Thin-shell discretisation.** Convergence is a sum over shells, which smooths the lensing kernel: at 120 Mpc shells the shear spectrum sits 0.32% below continuum theory ([neutrinos](../validation/neutrinos.md#what-it-does-to-lensing)).
- **Total matter in, total $\Omega_m$ weights.** The weights are exact only if the shells are total matter; CDM-only shells from `glass.ext.camb.matter_cls` bias lensing high by about 1%.
- **You supply the background.** Curvature enters only through `omega_k0`; distances `chi` and Hubble rates come from you (for example from [`theory`](theory.md)).
- **HEALPix shear is approximate** at the $10^{-6}$ level with the default analysis; GL is exact.
