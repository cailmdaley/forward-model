# `alignments`: intrinsic alignments on the lightcone

## What it does

Galaxies are stretched by the tidal field of the matter around them, so their intrinsic shapes correlate with each other (the II term) and with the lensing shear of galaxies behind them (the GI term, negative for the usual radial alignment).
`alignments` builds the intrinsic shear $\gamma^I$ of every matter shell, or of every source bin, from the shells' density, as spin-2 harmonic coefficients in the convention of the lensing shear of [`lensing`](lensing.md); [`catalog.paint_sources`](catalog.md) adds it to each galaxy's intrinsic ellipticity before composing with the reduced shear.

Two models, both differentiable in their amplitudes:

- **NLA** (non-linear alignment): $\gamma^I = C_1(z)\,s_{ij}$, the trace-free tidal tensor $s_{ij}$ of the non-linear matter field scaled by $C_1(z) = -A_{\rm IA}\,((1+z)/(1+z_{\rm pivot}))^{\eta}\,\bar C_1\rho_{\rm crit}\Omega_m/D(z)$, with $\bar C_1\rho_{\rm crit} = 5\times10^{-14}\,h^{-2}M_\odot^{-1}{\rm Mpc}^3 \times \rho_{\rm crit,0} = 0.013877$ and $D(0) = 1$ (CCL's convention). On a thin shell this is an effective convergence $\kappa^I_s = C_1(z_s)\,\delta_s$ passed through the spherical Kaiser-Squires operator. Luminosity dependence $(L/L_0)^\beta$ enters as a per-shell amplitude or a per-galaxy multiplier.
- **TATT** (tidal alignment and tidal torquing; Blazek et al. 2019): adds the density-weighting term $C_{1\delta}\,\delta\,s_{ij}$ (with $C_{1\delta} = b_{\rm TA}C_1$, the density-weighted NLA) and the torquing term $C_2(s_{ik}s_{kj} - s^2\delta_{ij}/3)$.

The quadratic TATT terms cannot be formed as products of shell maps: a shell of thickness $\Delta\chi$ keeps only radial modes longer than $\Delta\chi$, so a product of projected fields misses most of the one-loop power the terms carry (TATT changes II by factors of 2 to 7 at $\ell \approx 1000$ for order-unity amplitudes). `tatt_intrinsic_shear_alm` instead keeps NLA as the deterministic linear part and draws the quadratic part as a Gaussian field, correlated with the shell density and across neighbouring shells, whose shell spectra are the Limber projections of the one-loop TATT spectra from FAST-PT. The II, GI and BB spectra of each shell are then those of CCL's TATT model by construction; with $C_{1\delta} = C_2 = 0$ the draw reduces exactly to NLA.

Against CCL with FAST-PT, the shell construction reproduces the GI and II spectra of three tomographic bins to 0.2%–1.0% for NLA and 1%–2% for TATT over $100 \le \ell \le 1500$, and an ensemble of lognormal mocks reproduces the construction's own expectation to 1%.
Building NLA intrinsic-shear maps for 40 shells and 4 bins at `nside = 1024` takes 2.0 s, against 8.7 s for GLASS, 10.7 s for BornRaytrace and 12.6 s for UFalcon on the same 8 cores; added to the streaming Born pass, NLA adds 1.3 s (7.40 s against 6.14 s); a TATT draw takes 8.5 s.

## Use it

```python
import jax, jax.numpy as jnp
from narcissus.fields import alignments
from narcissus.galaxies import catalog

z_eff = jnp.array([s.zeff for s in shells])
p = alignments.shell_nz_weights(shells, z, nz)                       # (B, S): fraction of each bin in each shell
f = alignments.nla_amplitude(cosmo, z_eff, a_ia=1.0, eta=0.0)        # (S,) NLA coefficient C_1(z_s)

ia_alm = alignments.intrinsic_shear_alm(delta_alm, f, weights=p)     # (B, 2, nalm) NLA, one field per bin
kappa_ia = alignments.intrinsic_convergence(delta_maps, f, weights=p)  # same on maps; then lensing.kappa_to_shear

# TATT: one-loop basis from the linear spectrum, projected once onto the shells
basis = alignments.tatt_basis_pk(k, pk_lin_z0)                       # FAST-PT, k log-spaced in Mpc^-1
basis_cls = alignments.tatt_shell_spectra(cosmo, shells, lmax, k, basis)
c1, c1d, c2 = alignments.tatt_amplitudes(cosmo, z_eff, a1=0.7, bias_ta=1.0, a2=-1.4)
ia_alm = alignments.tatt_intrinsic_shear_alm(delta_alm, cls, basis_cls, c1, c1d, c2, key, weights=p)

# on a catalogue: each galaxy reads its bin's (or its shell's) field, times an optional luminosity factor
g1_i, g2_i = alignments.intrinsic_shear_at(ra, dec, ia_alm, index=tomo_bin, amplitude=(lum / l0) ** beta)
painted = catalog.paint_sources(ra, dec, e_mod, kappa_alm=kappa_alm, tomo_bin=tomo_bin, key=key,
                                intrinsic_shear=(g1_i, g2_i))
```

**One field per bin or per shell.** With `weights`, each bin gets $\kappa^I_b = \sum_s p_{bs}C_{1,s}\delta_s$, whose II and GI spectra equal those of galaxies spread over the shells with probabilities $p_{bs}$; without, one field per shell, for catalogues that know each galaxy's shell (`clustering.GalaxyCatalog.shell`), so source clustering and alignment share the same density.

**At survey scale.** The rows `p * f` are just more shell weights: stacked under the Born source weights and passed to `lensing.stream_born_convergence`, they give every bin's lensing and intrinsic convergence in the same streaming pass.

**Conventions.** `tatt_amplitudes` follows `pyccl.nl_pt.translate_IA_norm` in the DES convention: $C_{1\delta} = -A_{1\delta}\bar C_1\rho_{\rm crit}\Omega_m/D$, $C_2 = 5A_2\bar C_1\rho_{\rm crit}\Omega_m/D^2$. With default CCL settings, `tatt_basis_pk` evaluates the FAST-PT templates in pure JAX through [`spectra.one_loop_pk`](spectra.md), requiring no `fastpt` dependency.

## Checked against

Setup: 65 shells of 100 Mpc to $z = 3$, three Gaussian source bins ($z = 0.4, 0.75, 1.1$, $\sigma_z = 0.1(1+z)$), all codes fed CCL's nonlinear $P(k)$ (CAMB HMcode-2020) so the comparison isolates the alignment model.

| What | Reference | Agreement | Source |
|---|---|---|---|
| NLA amplitude $C_1(z)$ at the 65 shell redshifts | CCL 3.3.6 `translate_IA_norm` | $1.7\times10^{-4}$ maximum (the growth-ODE difference) | `results/alignments_validation.json` |
| Same | GLASS 2026.5 `_kappa_ia_nla` (given CCL's growth), BornRaytrace `F_nla`, UFalcon 2.0.0 `F_NLA_model` | $1.2\times10^{-5}$, $1.9\times10^{-4}$, $1.9\times10^{-4}$ from CCL | same |
| FAST-PT basis from `tatt_basis_pk` | CCL `EulerianPTCalculator` templates | identical (same FAST-PT call) | same |
| GI and II, auto-bin spectra of the shell construction, NLA ($A_1 = 1$; and $\eta = 2$) | CCL `WeakLensingTracer(ia_bias=...)`, $100 \le \ell \le 1500$ | GI 1.002–1.005, II 0.992–0.995 | same |
| Same, TATT ($A_1 = 0.7$, $b_{\rm TA} = 1$, $A_2 = -1.4$, DES Y3-like) | CCL `EulerianPTCalculator` + `PTIntrinsicAlignmentTracer` | GI 0.983–0.991, II 0.990–0.995, BB within 0.4% of II | same |
| Same, TATT ($A_1 = 1$, $b_{\rm TA} = 1$, $A_2 = 1$) | same | GI 1.004–1.010, II 1.000–1.009 in the upper bins, **1.093 in the lowest** | same |
| GI, II and BB measured on 10 lognormal mocks (`lmax` = 768) | the construction's expectation | within 1% for $100 \le \ell \le 700$ (GI of the DES-like case crosses zero and scatters by 6%); the matter field itself is within 0.4% | same |
| Shell-level density weighting (NLA on clustered sources, $b = 1$) | CCL TATT with $b_{\rm TA} = 1$ | raises II by 57%–71% (lowest bin) against 240%–290% for one-loop TATT at $\ell = 370$–665, so products of shell maps miss three quarters of the term | `results/sources_validation.json` |
| `intrinsic_shear_alm`; `tatt_intrinsic_shear_alm` with $C_{1\delta} = C_2 = 0$; residual draw; gradients in $C_2$ and $n(z)$; painting with `intrinsic_shear=` | Kaiser-Squires of $F\delta$; NLA; target spectra ($\ell \ge 50$, `lmax` 300); finite differences; direct composition | $10^{-14}$; $10^{-14}$; within 3%; $10^{-5}$ and $10^{-6}$; $10^{-15}$ | `tests/test_alignments.py` |

Below $\ell \approx 10$ the shells differ from CCL by up to 10% (GI) and 20% (II) because CCL uses the Limber approximation and the shell spectra do not.
Wall time and memory on 8 cores (`results/bench_alignments.json`; each code in its own process, after one warm-up call):

| Code | NLA maps, 40 shells, 4 bins, `nside` 1024 | Peak memory |
|---|---|---|
| `narcissus` (`intrinsic_convergence` + `lensing.kappa_to_shear`) | 2.0 s | 9.8 GiB |
| GLASS 2026.5 (`_kappa_ia_nla` + `from_convergence`) | 8.7 s | 7.6 GiB |
| BornRaytrace (`F_nla` + `kappa2shear`) | 10.7 s | 7.6 GiB |
| UFalcon 2.0.0 (`Continuous_intrinsic_alignment` + healpy) | 12.6 s (9.7 s of it the 160 shell weights by nested quadrature) | 7.6 GiB |

`narcissus` holds the 4 GiB shell stack once more than the NumPy codes while drawing it in JAX, which accounts for its extra peak memory; the speed difference is, we infer, `ducc0`'s transforms against healpy's, since the rest is a weighted sum in every code.
A TATT draw for the same 40 shells and 4 bins at `lmax = 2047` takes 8.5 s and 20.2 GiB.

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=48G --time=01:30:00 slurm/run.sh env OMP_NUM_THREADS=1 DUCC0_NUM_THREADS=8 python scripts/validate_alignments.py
sbatch --account=<account> --cpus-per-task=8 --mem=48G --time=01:00:00 slurm/run.sh python scripts/bench_alignments.py
```

`OMP_NUM_THREADS=1` matters: with an OpenMP team per call, JAX's batched eigendecompositions under `jit` stall on these nodes; `DUCC0_NUM_THREADS` keeps the transforms parallel.

![GI, II and BB spectra of NLA and two TATT models from narcissus shells and mocks against CCL](../figures/alignments_validation.png)

*Top: $-C_\ell^{GI}$, $C_\ell^{II}$ and $C_\ell^{BB}$ of the middle source bin from CCL (lines) and 10 lognormal mocks (points), for NLA and two TATT models. Bottom: the shell construction over CCL (lines) and the mocks over the construction (points, binned). The DES-like GI changes sign near $\ell = 400$, where its ratios scatter.*

## Limits

- **TATT is Gaussian beyond NLA.** The quadratic terms have the right two-point functions (per shell, with each other, and with the shell density) but Gaussian statistics; their correlation with the density uses the shell's own spectrum ($a_s = X_{ss}/C_{ss}$), so cross-shell GI from the quadratic part is approximated by the shell-diagonal ratio. Where one-loop TATT violates $P_{II}P_{\delta\delta} \geq P_{\delta I}^2$ (it does for $b_{\rm TA}$-only models at $k \sim 0.1$–$1\,{\rm Mpc}^{-1}$), the residual spectra are clipped and II comes out above the model.
- **TATT basis is pure JAX at default settings.** With CCL's default extrapolation and window settings, `tatt_basis_pk` delegates to `spectra.one_loop_pk` and is differentiable with respect to `pk_lin` (and therefore cosmology) as well as the amplitudes and $\eta$; non-default settings fall back to NumPy `fastpt`.
- **Amplitudes at the shell's effective redshift.** $C_1(z)$ is evaluated at $z_{\rm eff}$ of each shell rather than integrated across it.
- **No halo-model (one-halo) alignment** of satellites on small scales; the Euclid Flagship and MICE catalogues paint alignments per galaxy from halo shapes, which needs haloes this lightcone does not have.
- **Linear addition.** The intrinsic shear is added to the shape noise ($e_{\rm int} = \epsilon + \gamma^I$) before the lensing composition, the standard weak-alignment limit.
