# `lensing`: Born convergence and shear

## What it does

`lensing` turns matter shells into weak-lensing fields.
It sums the shells into convergence $\kappa$ in the Born approximation for every shell, for tomographic source bins defined by their $n(z)$, and for the CMB last-scattering surface.
By default it integrates the lensing kernel over each shell's radial cell with 16-node Gauss-Legendre quadrature truncated at the source distance, so sources inside a cell are lensed by the matter in front of them and continuous source distributions need not be snapped onto shell planes; `quadrature=False` reproduces GLASS's point-sampled multi-plane recurrence.
It then converts convergence to shear $\gamma$ through the spin-2 Kaiser-Squires relation in harmonic space, $E_{\ell m} = -\sqrt{(\ell+2)(\ell-1)/[\ell(\ell+1)]}\,\kappa_{\ell m}$, $B_{\ell m} = 0$.
`shear_to_kappa` inverts that relation on the full sky and returns the convergence of the E and of the B modes, without monopole and dipole.
Everything is differentiable with respect to the shells, the weights and $\Omega_m$.

It also provides the CAMB shell spectra lensing needs: `camb_matter_shell_cls` returns total-matter shells, which GLASS's own CAMB helper does not ([neutrinos](../validation/neutrinos.md)).

## Use it

```python
import jax.numpy as jnp
from narcissus.cosmology import theory
from narcissus.fields import lensing

z_eff = jnp.array([s.zeff for s in shells])                                    # shells from theory.linear_windows
w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))   # in units of c / H0
h_over_h0 = theory.hubble_e(cosmo, z_eff)

res = lensing.born_lensing(delta, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m,
                           nz_weights=nz, chi_sources=chi_src, return_shells=False)
kappa = res.kappa_sources                                                      # (npix,) or (B, npix)

kappa_alm = lensing.kappa_to_alm(kappa, lmax=lmax)                             # HEALPix or GL map
shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=lmax)               # (2, nalm), [E, B]
gamma = lensing.kappa_to_shear(kappa, lmax=lmax, nside=nside)                  # (2, npix), [gamma1, gamma2]
kappa_e, kappa_b = lensing.shear_to_kappa(gamma, lmax=lmax)                    # back to convergence; kappa_b = 0 here
```

`born_lensing` returns `kappa_shells` (each shell's convergence, unless `return_shells=False`), `kappa_sources` (one map per source bin) and `kappa_cmb` (when you pass `chi_cmb`, with optional `cl_cmb_full` and `shell_cls` for a power-matched high-redshift tail; see [`cmb`](cmb.md)).
`nz_weights` of shape `(M,)` or `(B, M)` are normalised to sum to one along the last axis and weight sources at `chi_sources` `(M,)`, or at the shell planes `chi` when `chi_sources` is omitted.
The default `quadrature=True` uses `born_quadrature_weights` over `shell_cells(chi)` (midpoints between shell centres; pass `chi_edges=` to override); `quadrature=False` selects GLASS's point weights, and `born_convergence` / `born_weights_matrix` are the bare point-weight recurrence.

**Where the shells live.** Shell maps can be HEALPix `(S, npix)` or Gauss-Legendre `(S, ntheta, nphi)` ([`lognormal`](lognormal.md) with `grid="GL"`).
On a GL map, `kappa_to_alm` is exact in one pass; with `gl_oversample > 1`, pass `lmax` explicitly.
On a HEALPix map it uses pixel weights with one iteration if a pixel-weight file is found (`sht.load_pixel_weights`), otherwise uniform weights with three; `weights=` and `niter=` override, and `niter=0` with pixel weights reproduces `glass.from_convergence`.
For painting shear at galaxy positions, stop at `shear_alm` and hand it to [`catalog`](catalog.md).

**Many shells, gradients.** `stream_born_lensing(alms, variances, z_eff, w_lens, chi, h_over_h0, omega_m, nz_weights=..., chi_sources=..., grid=..., checkpoint=True)` starts from the correlated Gaussian $a_{\ell m}$ ([`lognormal.correlate_latents`](lognormal.md)) and runs synthesis, lognormal transform and Born summation one shell at a time inside a checkpointed `jax.lax.scan`, so reverse mode holds one shell map rather than all of them ([scaling](../validation/scaling.md#gradients-and-shell-count)).
When `alms` have a higher band limit than `lmax`, each shell is exponentiated on an anti-aliased GL grid and each output convergence map is band-limited to `lmax` once at the end.
`stream_born_lensing_from_key(gls, key, z_eff, w_lens, chi, h_over_h0, omega_m, ncorr=3, ncorr_full_below_ell=50, ...)` avoids materialising the `(S, n_real)` white-noise latents and `(S, nalm)` correlated $a_{\ell m}$ altogether, splitting `key` into one key per shell and correlating each shell inside `jax.lax.scan` against a rolling `ncorr`-shell ring buffer (plus a low-$\ell$ Cholesky buffer below `ncorr_full_below_ell`).
Each shell's key seeds XLA's Philox generator through `lognormal.white_noise_latents` by default; `generator="threefry"` draws with `jax.random.normal` instead and reproduces, bit for bit, the sky a key gave before Philox was the default (checked at `nside = 64`). For an ensemble that must be regenerated on other machines or JAX versions use `generator="threefry"` (and pass the CMB tail as `tail_latents` drawn the same way, since `tail_key` uses Philox); both generators agree across a CPU node and an A100 up to rounding ([`lognormal`](lognormal.md)).
`stream_born_convergence_from_key` exposes the underlying weighted-sum scan; both preserve exact JAX differentiability with respect to `gls`, $\Omega_m$ and the weights.

**CAMB shells.** `camb_matter_shell_cls(pars, lmax, shells, target="delta_tot")` takes `camb.CAMBparams` and GLASS-style windows and returns `(S, S, lmax + 1)` spectra; `target="delta_nonu"` gives CDM plus baryons for galaxy clustering, `target="delta_cdm"` reproduces `glass.ext.camb.matter_cls`.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Born convergence (`quadrature=False`), `nside` 256 and 1024 | GLASS `MultiPlaneConvergence` | 5.8e-12 and 5.7e-12 relative RMS (CAMB's distance spline against flat $\chi_2 - \chi_1$) | [GLASS](../validation/glass.md#map-for-map) |
| 16-node quadrature weights, ~150 Mpc and ~1600 Mpc shells | 512-node quadrature | $< 10^{-11}$ (150 Mpc) and 1.1e-8 (1600 Mpc, cubic Hermite knot at cell midpoint) | `tests/test_lensing.py` |
| Shear with GLASS's quadrature (pixel weights, `niter = 0`) | `glass.from_convergence` | 5.9e-12 and 5.7e-12 | [GLASS](../validation/glass.md#map-for-map) |
| `shear_to_kappa` at `nside = 1024`, $\ell \le 1500$ | input convergence, from a GLASS shear map and from an exact one (healpy synthesis) | 2.5e-12 and 1.1e-13 relative RMS; $\kappa_B$ below 4e-14 | `results/shear_to_kappa_validation.json` |
| Convergence and shear spectra, B modes, over ensembles | GLASS; theory | ratio 1.0006 to 1.0007, within sample variance; $B/E < 10^{-13}$ | [GLASS](../validation/glass.md#in-ensembles) |
| Shear accuracy of each analysis | exact bandlimited shear | GL 2.1e-13; pixel weights `niter = 1`, 9.3e-7 at `nside = 1024` | [speed](../validation/speed.md#accuracy-of-the-fast-modes) |
| Gradient of a masked shear bandpower, 1.3 million latents | central finite differences | 1.0e-11 (amplitude) | [GLASS](../validation/glass.md#gradients) |
| `camb_matter_shell_cls(target="delta_tot")`, $z$ = 0.2 to 5 | Limber projection of CAMB `delta_tot` | within 0.02% | [neutrinos](../validation/neutrinos.md) |
| CMB-lensing convergence and $\kappa_{\rm CMB} \times \kappa_{\rm src}$ | CAMB `PxP`, `PxW` | within 0.05% across all three source bins with 16-node weights | [`cmb`](cmb.md) |
| Ring-buffered `stream_born_lensing_from_key`, banded and hybrid low-$\ell$ (`HEALPix` and `GL`) | `correlate_latents` + `stream_born_lensing`; central FD | $\le 1.9 \times 10^{-16}$ relative L2 (`float64`), $\le 6.7 \times 10^{-8}$ (`float32`); VJP vs FD $\le 4.2 \times 10^{-11}$ | `tests/test_lensing.py`, `tests/test_gradients.py` |

All numbers above were measured with `ducc0 0.42.0`.
At UNIONS scale (54 shells, `lmax = 8192`, `ncorr = 3`, `ncorr_full_below_ell = 50`, `GL` at `1.5x` oversampling, 4 source bins in `float32`, 32 CPUs), `stream_born_lensing_from_key` runs in 86.9 s steady state (92.8 s including compilation) with 11.2 GiB (12.0 GB) peak RSS, down from ~58 GB when materialising all shell latents and $a_{\ell m}$ (`results/stream_key_bench.json`, via `sbatch --account=<account> --cpus-per-task=32 --mem=64G --time=00:20:00 slurm/run.sh python scripts/bench_stream_key.py`).

![Ensemble convergence and shear spectra relative to GLASS and theory](../figures/cl_ratios_nside1024.png)

*Bottom panels: Born convergence and shear E-mode spectra of the last shell, `narcissus` over GLASS and each over theory, 16 realisations at `nside = 1024`. Above $\ell \approx 100$ all ratios are within 1%; below, the scatter is sample variance shared by both codes.*

### Born weights and shell thickness

Point-sampled Born weights (`quadrature=False`) evaluate the lensing kernel at each shell's effective redshift and drop intra-shell lensing.
On GLASS's default linear (triangular) windows, that leaves a negative bias in shear power $C_\ell^{\kappa\kappa}$ that grows at low source redshift and thicker shells.
The table below compares discrete shells against continuum total-matter Limber lensing (band-averaged over $\ell \in [100, 2000]$) for source planes near $z = 0.3, 0.5, 0.8, 1.2$ and Gaussian source bins with $\sigma_z = 0.1(1 + z)$:

| Windows, thickness | Scheme | Source planes ($z \approx 0.3, 0.5, 0.8, 1.2$) | Source bins ($z = 0.3, 0.5, 0.8, 1.2$) |
|---|---|---|---|
| Linear, 150 Mpc | point (`quadrature=False`) | −2.68%, −1.03%, −0.49%, −0.26% | −1.86%, −1.18%, −0.59%, −0.34% |
| Linear, 150 Mpc | 16-node (`quadrature=True`) | −1.51%, −0.68%, −0.38%, −0.24% | −0.63%, −0.46%, −0.30%, −0.21% |
| Linear, 120 Mpc | point (`quadrature=False`) | −1.72%, −0.68%, −0.31%, −0.17% | −1.08%, −0.75%, −0.38%, −0.22% |
| Linear, 120 Mpc | 16-node (`quadrature=True`) | −1.12%, −0.51%, −0.26%, −0.17% | −0.53%, −0.35%, −0.22%, −0.15% |
| Top-hat, 150 Mpc | point (`restrict`) | +0.34%, +0.27%, +0.17%, +0.12% | −0.53%, +0.11%, +0.11%, +0.15% |
| Top-hat, 150 Mpc | 16-node (`quadrature=True`) | −0.74%, −0.21%, −0.00%, +0.04% | −0.60%, −0.13%, +0.01%, +0.05% |
| Top-hat, 120 Mpc | point (`restrict`) | +0.22%, +0.17%, +0.11%, +0.07% | −0.04%, −0.01%, +0.05%, +0.09% |
| Top-hat, 120 Mpc | 16-node (`quadrature=True`) | −0.49%, −0.11%, −0.01%, +0.03% | −0.39%, −0.08%, +0.01%, +0.03% |

On linear windows, 16-node quadrature cuts the source-bin shear power bias by more than half at both 150 Mpc and 120 Mpc, and lifts CMB-lensing cross-spectra of a $z \approx 0.45$ bin from a −0.7% deficit to within 0.05% of continuum CAMB `PxW` ([`cmb`](cmb.md)).
On top-hat windows, window-restricted point weights sit near zero only by partial cancellation between midpoint overestimation and missing self-lensing, whereas GLASS's default non-negative least-squares `glass.partition` leaks small weights into empty high-redshift top-hat shells and biases shear power high (+4.00% at $z = 0.3$ for 150 Mpc, +4.97% for 120 Mpc, +11.54% for 60 Mpc).
Passing the continuous $n(z)$ via `chi_sources` with 16-node quadrature avoids partitioning altogether and converges smoothly as shells thin (−0.25% to −0.05% on linear bins and −0.09% to +0.01% on top-hat bins at 60 Mpc), so 16-node quadrature is the default.
Numbers in `results/born_weights_validation.json`, from

```bash
sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=00:10:00 slurm/run.sh python scripts/validate_born_weights.py
```

![Shear power bias of point and 16-node Born weights across source redshift and shell thickness](../figures/born_weights_bias.png)

*Shear power $C_\ell^{\kappa\kappa}$ from discrete shells over continuum total-matter Limber theory, averaged over $\ell \in [100, 2000]$, for source planes (left) and Gaussian source bins (right) at 150 Mpc (solid) and 120 Mpc (dashed).*

## Limits

- **Born approximation.** No lens-lens coupling or ray deflection. Against ray tracing through the same true-frame shells this shifts the convergence power by less than $10^{-3}$ for $\ell \le 3000$ ($\Delta\chi^2 \le 0.007$ for one Stage-IV bin) but biases the skewness and PDF of 2-arcmin maps of $z = 2$ sources by about 2 Stage-IV standard deviations ([validation](../validation/raytrace.md)); use [`raytrace`](raytrace.md) for those.
- **Shell discretisation.** Representing a smooth lensing kernel by discrete shells still underestimates power slightly: at 120 Mpc linear shells, 16-node weights sit −0.53% below continuum theory at $z = 0.3$ and −0.15% at $z = 1.2$, converging as shells thin.
- **Total matter in, total $\Omega_m$ weights.** The weights are exact only if the shells are total matter; CDM-only shells from `glass.ext.camb.matter_cls` bias lensing high by about 1%.
- **You supply the background.** Curvature enters only through `omega_k0`; distances `chi` and Hubble rates come from you (for example from [`theory`](theory.md)), and `born_quadrature_weights` interpolates $z(D_M)$ by cubic Hermite through the origin and the shell centres you pass.
- **`shear_to_kappa` assumes the full sky.** With shear set to zero outside a 5,000 deg² cap, the error of $\kappa_E$ is 38% of the convergence RMS within 0.25 deg of the edge, 8% at 1 to 2 deg and 2% at 8 to 12 deg, and the spurious $\kappa_B$ is of the same size up to about 5 deg ([figure](../figures/shear_to_kappa_validation.png), `scripts/validate_shear_to_kappa.py`). For a masked or noisy map use [`condition`](condition.md).
- **HEALPix shear is approximate** at the $10^{-6}$ level with the default analysis; GL is exact.
