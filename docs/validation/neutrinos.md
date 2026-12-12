# Neutrino and CDM Over-Counting in CAMB/GLASS Lensing Mocks

## Verdict

The `docs/cmbkappa.md` claim is **partly right — and the actual CAMB bias is larger than claimed, while its link to `CosmoStat/sp_validation#542` is refuted**.

1. **CAMB `"counts"` is pure CDM (`delta_cdm`), not CDM+baryons (`delta_nonu`) or total matter (`delta_tot`).**
   `glass.ext.camb.matter_cls` (`glass.ext.camb 2023.6`) invokes CAMB (`camb 2.0.5`) with `SplinedSourceWindow(source_type="counts")` and `counts_density=True`.
   Across $z \in \{0.20, 0.49, 0.98, 1.98, 5.00\}$, for both $\sum m_\nu = 0.06\,\mathrm{eV}$ and $m_\nu = 0$, and across linear theory, `mead2020_feedback`, `mead2020`, and `takahashi`, those shell spectra match Limber projections of `delta_cdm` to `0.02%` (`1.0000 ± 0.0002`).
   Multiplying them by total $\Omega_{m0}$ in Born multi-plane lensing (`glass.MultiPlaneConvergence` or `narcissus.lensing`) therefore creates **two** multiplicative excesses over total-matter lensing theory:
   - **Neutrino free-streaming (`P_cb / P_tot`):** for $\sum m_\nu = 0.06\,\mathrm{eV}$ at UNIONS Planck 2018 cosmology ($\Omega_{m0} = 0.30966$, $f_\nu = \Omega_{\nu 0}/\Omega_{m0} = 0.004549$), free-streaming neutrinos suppress $\delta_{\rm tot}$ relative to $\delta_{cb}$ on scales $k \gg k_{\rm fs}$ ($\ell \gtrsim 100$), inflating lensing power by $(1 - f_\nu)^{-2} - 1 = +0.916\%$.
     On very large scales ($k \lesssim k_{\rm fs}$, $\ell \lesssim 30$), neutrinos cluster with CDM+baryons and the ratio drops smoothly toward `0%`.
   - **CDM-vs-baryon lag (`P_cdm / P_cb`):** because baryon perturbations lag behind CDM after recombination, $P_{\rm cdm}$ exceeds $P_{cb}$ even when $m_\nu = 0$, growing steeply with redshift from `+0.17%` at $z = 0.20$ and `+0.21%` at $z = 0.49$ to `+0.26%` at $z = 0.98$, `+0.37%` at $z = 1.98$, and `+0.72%` at $z = 5.00$ (with baryon acoustic oscillations imprinted in $P_{\rm cdm}/P_{\rm tot}$).
   Together, CAMB `"counts"` shell power sits **`+1.11%` ($z=0.20$) to `+1.66%` ($z=5.00$)** above `delta_tot` for $\sum m_\nu = 0.06\,\mathrm{eV}$.
2. **Irrelevant to `CosmoStat/sp_validation#542`, but resolves the Nov 1 `shell-vs-continuum-offset` drift and biases UNIONS mock inference against continuum theory.**
   In `sp_validation#542` (and `#543`, `#547`), the 200 release-matched UNIONS mocks are compared against `painted.projected_theory`, which is the mocks' own Born-projected shell spectrum built from the exact same `glass.ext.camb.matter_cls` and `MultiPlaneConvergence` transfer matrix.
   Any shell-level bias cancels identically in `#542`; the `+0.85%` excess in `#542` came solely from NaMaster bandpower windows stopping at $\ell = 2047$ (`1.0085 ± 0.0017` -> `1.0005 ± 0.0017` when extended to $\ell = 8191$).
   When UNIONS GLASS mocks are instead compared against continuum total-matter lensing theory (CAMB `lensing`, CCL, or CLOE-JAX), the `+1.12%` neutrino+CDM excess does enter, minus the finite shell-thickness smoothing deficit — reproducing the exact `+0.4% -> +1.07%` drift as shells thin from `dx = 200` to `50` Mpc recorded in pando (`unions/.../shell-vs-continuum-offset`).
3. **Affects `dr1_cmbx` 6×2pt GLASS mocks directly, especially at high redshift.**
   `dr1_cmbx` builds 56 `takahashi` shells to $z = 6$ (`dx = 150` Mpc, $\sum m_\nu = 0.06\,\mathrm{eV}$, one massive species) via `glass.ext.camb.matter_cls` and lenses them with total $\Omega_{m0}$.
   Every lensing leg carries the $+0.456\%$ neutrino bias plus a redshift-growing CDM-vs-baryon lag (`+0.36%` per leg at $z = 5$), producing roughly `+0.8–1.2%` excess in $\kappa_{\rm CMB} \times \kappa_{\rm src}$ and $\kappa_{\rm src} \times \kappa_{\rm src}$ against total-matter continuum theory (and masking the `-0.5%` tapering half-shell gap in `dr1_cmbx`'s hard-split $\kappa_{\rm CMB}$ tail).
4. **Engine fix implemented and tested.**
   Weighting raw CAMB `"counts"` shells by $\Omega_{cb0}$ removes the `+0.916%` small-scale neutrino excess, but leaves the `+0.17–0.72%` CDM-vs-baryon lag and under-predicts $\ell \lesssim 30$ where neutrinos cluster.
   The exact fix belongs at shell-spectrum generation: `narcissus.lensing.camb_matter_shell_cls(..., target="delta_tot")` attaches the 2D transfer ratio $\sqrt{P_{\rm target}(k, z) / P_{\rm cdm}(k, z)}$ via CAMB's `SplinedSourceWindow(..., k_bias=..., bias_kz=...)`, eliminating both the neutrino free-streaming bias and the CDM-vs-baryon lag to `0.02%` across all redshifts and scales while keeping Born projection weights exact with total $\Omega_{m0}$.

All numbers and figures below come from Narval compute runs (`def-waerbeke_cpu`, `camb 2.0.5`, `glass 2026.5`, `glass.ext.camb 2023.6`, `cosmology.compat.camb 0.2.0`, `jax 0.11.1`, `ducc0 0.41.0`) reproduced by `slurm/run_neutrino_cb_check.sh` (`benchmarks/check_neutrino_cb.py`) and saved in `results/neutrino_cb_check.json`.

---

## Direct CAMB verification

We adopt the UNIONS canonical cosmology from `CosmoStat/sp_validation/config/analysis_cosmology.json`: flat $\Lambda$CDM with $h = 0.6766$, $\Omega_{m0} = 0.30966$, $\Omega_{b0} = 0.04897$, $n_s = 0.9665$, $\sigma_8 = 0.8102$, and HMCode2020 baryon feedback $\log T_{\rm AGN} = 7.8$ (`mead2020_feedback`).
Matching `sp_validation/mocks/glass.py:build_camb_params`, we hold total $\Omega_{m0}$ fixed by setting $\Omega_{c0} = \Omega_{m0} - \Omega_{b0} - \Omega_{\nu 0}$ and rescale $A_s$ so linear $\sigma_8(z=0) = 0.8102$.
With one massive neutrino species of $\sum m_\nu = 0.06\,\mathrm{eV}$, CAMB gives $\Omega_{\nu 0} = 0.001409$, $\Omega_{cb0} = 0.308251$, $f_\nu = 0.004549$, and $(1 - f_\nu)^{-2} - 1 = +0.9161\%$.
Note a misleading docstring in `cosmology.compat.camb 0.2.0`: `Cosmology.Omega_m0` documents `"Total matter today, excluding massive neutrinos"` while returning `pars.omegam = 0.30966`, which includes $\Omega_{\nu 0}$.

We select four `dx = 120` Mpc triangular GLASS windows (`glass.linear_windows`) centered at $z_{\rm eff} = 0.20, 0.49, 0.98, 1.98$ plus a smooth Gaussian window at $z = 5.00$ ($\sigma_z = 0.24$, representing high-$z$ CMB lensing shells).
We verified that `glass.ext.camb.matter_cls` matches an explicit `SplinedSourceWindow(source_type="counts")` call with `counts_density=True` (and all other count terms disabled) to `0.000e+00` relative difference.
We then compare the CAMB `"counts"` auto-spectrum of each shell against direct Limber projections through the same normalized window $W(z)$ of CAMB's 3D power spectra `delta_tot`, `delta_nonu` (CDM+baryons, `cb`), and `delta_cdm` (CDM only).

| Model ($\ell \in [800, 1800]$, Limber regime) | $z$ | `counts / tot` | `counts / cb` | `counts / cdm` | `cb / tot` | `cdm / cb` | `fixed delta_tot / tot` |
|---|---:|---:|---:|---:|---:|---:|---:|
| $m_\nu = 0.06$ eV, `mead2020_feedback` | 0.20 | `1.01109` | `1.00192` | `1.00015` | `1.00916` | `1.00177` | `1.00015` |
| $m_\nu = 0.06$ eV, `mead2020_feedback` | 0.49 | `1.01128` | `1.00211` | `1.00006` | `1.00915` | `1.00205` | `1.00005` |
| $m_\nu = 0.06$ eV, `mead2020_feedback` | 0.98 | `1.01176` | `1.00260` | `1.00002` | `1.00913` | `1.00258` | `1.00002` |
| $m_\nu = 0.06$ eV, `mead2020_feedback` | 1.98 | `1.01290` | `1.00375` | `1.00004` | `1.00912` | `1.00371` | `1.00004` |
| $m_\nu = 0.06$ eV, `mead2020_feedback` | 5.00 | `1.01664` | `1.00744` | `1.00020` | `1.00912` | `1.00725` | `1.00019` |
| $m_\nu = 0.06$ eV, `linear` | 0.49 | `1.01136` | `1.00220` | `1.00014` | `1.00915` | `1.00205` | — |
| $m_\nu = 0.06$ eV, `mead2020` (DM) | 0.49 | `1.01127` | `1.00210` | `1.00005` | `1.00915` | `1.00205` | — |
| $m_\nu = 0.06$ eV, `takahashi` | 0.49 | `1.01128` | `1.00212` | `1.00006` | `1.00915` | `1.00205` | — |
| $m_\nu = 0.06$ eV, 3-$\nu$ normal hierarchy | 0.49 | `1.01121` | `1.00207` | — | `1.00912` | — | — |
| $m_\nu = 0.00$ eV, `mead2020_feedback` | 0.20 | `1.00193` | `1.00193` | `1.00019` | `1.00000` | `1.00174` | `1.00019` |
| $m_\nu = 0.00$ eV, `mead2020_feedback` | 0.49 | `1.00212` | `1.00212` | `1.00010` | `1.00000` | `1.00202` | `1.00010` |
| $m_\nu = 0.00$ eV, `mead2020_feedback` | 0.98 | `1.00258` | `1.00258` | `1.00004` | `1.00000` | `1.00254` | `1.00004` |
| $m_\nu = 0.00$ eV, `mead2020_feedback` | 1.98 | `1.00371` | `1.00371` | `1.00005` | `1.00000` | `1.00366` | `1.00005` |
| $m_\nu = 0.00$ eV, `mead2020_feedback` | 5.00 | `1.00736` | `1.00736` | `1.00020` | `1.00000` | `1.00716` | `1.00020` |

![CAMB counts spectra compared against Limber delta_tot, delta_nonu, and delta_cdm](../figures/neutrino_camb_counts_vs_pk.png)

Three physical features stand out in the table and figure:

- **CAMB `counts_density` tracks `delta_cdm` to `0.02%` everywhere.**
  In CAMB's synchronous gauge (comoving with CDM), galaxy number counts are sourced by the CDM overdensity `clxc` (`delta_cdm`), not `delta_nonu` (`cb`) and not `delta_tot`.
  Checking a smooth Gaussian window at $z = 0.5$ ($\sigma_z = 0.05$) and running with `AccuracyBoost = 2.0, lSampleBoost = 2.0` (`hiAcc/def = 1.0000 ± 0.0001`) rules out triangular-spline or Limber-grid artifacts.
- **Scale dependence follows neutrino free-streaming plus baryon acoustic oscillations.**
  At $z = 0.49$, the 3D ratio $P_{cb}(k)/P_{\rm tot}(k)$ rises from `+0.037%` at $k = 10^{-3}\,\mathrm{Mpc}^{-1}$ through `+0.453%` at $k = 10^{-2}\,\mathrm{Mpc}^{-1}$ to `+0.881%` at $k = 10^{-1}\,\mathrm{Mpc}^{-1}$ and saturates at `+0.916%` for $k \ge 1\,\mathrm{Mpc}^{-1}$ (matching $(1 - f_\nu)^{-2} - 1 = +0.9161\%$).
  In multipole space at $z = 0.49$, `cb / tot` is `+0.29%` at $\ell = 10$, `+0.58%` at $\ell = 30$, `+0.83%` at $\ell = 100$, `+0.90%` at $\ell = 300$, and `+0.914%` at $\ell = 1000$.
  On top of this smooth step, $P_{\rm cdm}/P_{\rm tot}$ carries the baryon-CDM lag and BAO wiggles (right panel), reaching `+1.66%` at $z = 5.00$.
- **Insensitive to nonlinear prescription and neutrino hierarchy.**
  Linear theory, `mead2020_feedback`, `mead2020`, `takahashi`, and 3-species normal hierarchy all show the same `+0.916%` `cb / tot` offset and `+0.205%` `cdm / cb` offset at $z = 0.49$ to four decimal places.
  As an incidental CAMB 2.0.5 check, calling `pars.set_for_lmax(lmax)` with `nonlinear=None` (as `glass.ext.camb.matter_cls` does) silently enables nonlinear lensing/matter power even on a linear `CAMBparams`; preserving `p.NonLinear = pars.NonLinear` avoids that trap.

---

## Implications for `CosmoStat/sp_validation#542` and UNIONS

Reading `CosmoStat/sp_validation` on branch `painted-tomo` (`PR #543`: `src/sp_validation/mocks/glass.py`, `src/sp_validation/mocks/painted.py`, `config/analysis_cosmology.json`, `scratch/cdaley/mock_ensemble_release/{checks,settings,bandpower_leakage}.py`), issue `#542`, `PR #547`, and the pando fibers `unions/pseudo-cl-windows-high-ell` and `unions/mocks-and-covariance/release-matched-glass-mock` settles the relationship cleanly.

- **Mock cosmology and pipeline.**
  The 200 release-matched UNIONS mocks use `config/analysis_cosmology.json` ($\Omega_m = 0.30966$, $\Omega_b = 0.04897$, $h = 0.6766$, $n_s = 0.9665$, $\sigma_8 = 0.8102$, $m_\nu = 0.06\,\mathrm{eV}$, `mead2020_feedback` with $\log T_{\rm AGN} = 7.8$), 120 Mpc linear shells to $z = 3.0$, `glass.ext.camb.matter_cls(..., limber=True)`, and `glass.MultiPlaneConvergence(Cosmology_from_camb(pars))` (which weights by total $\Omega_{m0} = 0.30966$).
- **What `sp_validation#542` actually compares.**
  In `scratch/cdaley/mock_ensemble_release/checks.py` and `bandpower_leakage.py`, the measured mock bandpowers are compared against `spectra["cl_ee"]` from `painted.projected_theory(cls, transfer, lmax)` — the mocks' **own** Born-projected shell spectrum built from the exact same `cls` (`glass.ext.camb.matter_cls`) and `transfer` (`MultiPlaneConvergence`).
  Because both the simulated skies and the reference theory in `#542` contain the exact same CAMB `"counts"` spectra and $\Omega_{m0}$ transfer weights, the neutrino and CDM-vs-baryon over-counting cancels identically in `#542`.
- **Why `#542` is purely high-$\ell$ bandpower window leakage.**
  On the same 200 mocks against `projected_theory`, configuration-space $\xi_\pm$ (`0.997 ± 0.002`) and COSEBIs (`0.994 ± 0.004`) already match unity, while pseudo-$C_\ell^{EE}$ over $300 < \ell < 1600$ sits at `1.0085 ± 0.0017` accompanied by nonzero B-mode leakage ($\chi^2_{BB} = 196 / 170$).
  Extending the NaMaster coupling matrix in the bandpower windows from $\ell = 2047$ to $\ell = 8191$ (`sp_validation#547`) brings the $C_\ell^{EE}$ amplitude to `1.0005 ± 0.0017` (every bin pair within `1.1σ`) and drops $\chi^2_{BB}$ to `146 / 170` without fitting any parameter.
  The neutrino effect is therefore **irrelevant to `sp_validation#542`**; the numerical proximity of `+0.85%` and `+0.91%` is a coincidence.
- **Where the neutrino + CDM bias does affect UNIONS.**
  Whenever UNIONS GLASS mocks are evaluated against **continuum total-matter lensing theory** (such as `sp_validation.theory` via CCL/CAMB or CLOE-JAX inference chains), the mock shear power carries the `+1.12%` CAMB `"counts"` excess (`+0.916%` neutrino + `+0.20%` CDM-vs-baryon lag) minus the finite shell-width smoothing deficit.
  At `dx = 120` Mpc (`sp_validation#543`), the net excess is `+0.78%` vs CAMB lensing (`+0.67%` vs Limber $P_{\rm tot}$), corresponding to an upward shift in inferred $S_8$ of roughly `+0.35–0.40%` ($\Delta S_8 \approx +0.003$, about `+0.12σ` on one survey or `+1.7σ` on a 200-mock mean).
  This also **explains the open Nov 1 pando finding `unions/mocks-and-covariance/glass-mock-cosmo-val/glass-implementations-crosscheck/shell-vs-continuum-offset`**, which measured GLASS shell $C_\ell^{EE}$ over CCL continuum rising as shells thinned (`-0.5%`, `+0.4%`, `+0.7%`, `+0.9%`, `+1.07%` at `dx = 300, 200, 150, 100, 50` Mpc, heading above `+1.1%`): the `+0.92%` neutrino excess alone could not reach `+1.1%`, but adding the `+0.20%` CDM-vs-baryon lag matches the continuum limit to `0.02%`.

---

## Implications for `dr1_cmbx`

`dr1_cmbx` generates its 6×2pt GLASS twins (`src/dr1_cmbx/eDR1sims/glass/`, `dx = 150` Mpc, 56 shells to $z_{\max} = 6$, `takahashi` halofit, $\sum m_\nu = 0.06\,\mathrm{eV}$ in one massive eigenstate) using `glass.ext.camb.matter_cls` and `glass.MultiPlaneConvergence` with total $\Omega_{m0}$.

- **Lensing auto- and cross-spectra are biased high against total-matter continuum theory.**
  Each Born lensing leg ($\kappa_{\rm CMB}$ shells or cosmic shear $\gamma$) picks up $+0.456\%$ from neutrino free-streaming plus a redshift-dependent CDM-vs-baryon lag (`+0.10%` per leg at $z = 0.5$, `+0.19%` at $z = 2.0$, `+0.36%` at $z = 5.0$).
  For $\kappa_{\rm CMB} \times \kappa_{\rm src}$ and $\kappa_{\rm src} \times \kappa_{\rm src}$, where no high-$z$ tail cancels the shell excess, the net offset at `dx = 150` Mpc is roughly `+0.7–1.1%` high (consistent with the `+0.89%` measured on $\kappa_{\rm CMB} \times \kappa_{\rm src}$ in `docs/cmbkappa.md`).
- **Accidental cancellation in `dr1_cmbx`'s $\kappa_{\rm CMB}$ auto-spectrum.**
  On the ~75% of $\kappa_{\rm CMB}$ power coming from shells at $z < 6$, the neutrino+CDM excess (~`+1.0%` on shells, i.e., `+0.7–0.8%` on total $C_\ell^{\kappa\kappa}$) partially cancels the `-0.5%` deficit from hard-splitting the Gaussian tail at $z_{\rm outer} = 6.30$ (which drops the tapering half-shell $[5.94, 6.30]$).
  Fixing the tail without fixing the shell spectra exposes the full shell excess, and vice versa.
- **Galaxy clustering shells.**
  Galaxy overdensity shells built as $\delta_g = b\,\delta_{\rm shell}$ from `glass.ext.camb.matter_cls` also inherit `delta_cdm` rather than `delta_nonu` (`cb`) or `delta_tot`, sitting `+0.20–0.37%` above `P_cb` across Euclid lens redshifts $z \in [0.5, 2.0]$ (and `+1.1–1.3%` above `P_tot`).
  `camb_matter_shell_cls` supports both `target="delta_tot"` (for lensing) and `target="delta_nonu"` (for CDM+baryon galaxy clustering) if a mock separates the two fields, or `target="delta_tot"` consistently when the likelihood models both against total matter.

---

## Shell-thickness convergence and ensemble reproduction in `narcissus`

We first scan the analytic discrete Born shear spectrum $C_\ell^{EE}$ (`ncorr = 3`) across shell thicknesses $\Delta\chi \in \{300, 200, 150, 120, 100\}\,\mathrm{Mpc}$ to $z_{\max} = 3.0$ for a smooth UNIONS-like single source bin ($n(z) \propto z^2 \exp(-(z/0.50)^{1.5})$, smoothly tapered to zero over $z \in [2.5, 2.8]$, mean redshift $\bar z = 0.752$), compared against CAMB `SplinedSourceWindow(source_type="lensing")` (exact Weyl potential lensing) and against a direct Limber integral of CAMB's `delta_tot` (matching CCL's `WeakLensingTracer`).
Note that CAMB `lensing` and Limber `P_tot` agree to `0.12%` over $\ell \in [300, 1600]$ identically for $m_\nu = 0.06$ and $m_\nu = 0$ (`0.99964` at $\ell=300$, `0.99873` at $\ell=1000$).

| $\Delta\chi$ [Mpc] ($S$ shells) | Raw `counts` ($m_\nu=0.06$), $\Omega_m$ | Raw `counts` ($m_\nu=0.06$), $\Omega_{cb}$ | Raw `counts` ($m_\nu=0$), $\Omega_m$ | `camb_matter_shell_cls(delta_tot)` ($m_\nu=0.06$), $\Omega_m$ | `camb_matter_shell_cls(delta_tot)` ($m_\nu=0$), $\Omega_m$ |
|---:|---:|---:|---:|---:|---:|
| 300 (21) | `-1.606%` | `-2.500%` | `-2.501%` | `-2.681%` | `-2.681%` |
| 200 (32) | `-0.028%` | `-0.936%` | `-0.937%` | `-1.119%` | `-1.119%` |
| 150 (43) | `+0.526%` | `-0.387%` | `-0.388%` | `-0.572%` | `-0.571%` |
| 120 (54) | `+0.783%` | `-0.132%` | `-0.132%` | `-0.317%` | `-0.317%` |
| 100 (65) | `+0.922%` | `+0.006%` | `+0.005%` | `-0.180%` | `-0.179%` |

![Discrete Born shear convergence versus shell thickness](../figures/neutrino_shell_thickness_convergence.png)

Every feature of the scan is transparent:

- Raw `counts` with $\Omega_{cb}$ weights at $m_\nu = 0.06\,\mathrm{eV}$ matches raw `counts` at $m_\nu = 0$ to `0.001%` at every shell thickness, confirming that weighting by $\Omega_{cb}$ removes the entire `+0.916%` neutrino excess.
- Both raw curves still cross above zero at $\Delta\chi = 100\,\mathrm{Mpc}$ (`+0.006%`) because they retain the `+0.18%` UNIONS-weighted CDM-vs-baryon lag; as $\Delta\chi \to 0$, raw `counts` with $\Omega_m$ approaches `+1.12%` and raw `counts` with $\Omega_{cb}$ approaches `+0.19%`.
- `camb_matter_shell_cls(..., target="delta_tot")` with total $\Omega_{m0}$ weights agrees between $m_\nu = 0.06\,\mathrm{eV}$ and $m_\nu = 0$ to `0.001%` at every shell thickness and converges monotonically from below (`-2.68% -> -1.12% -> -0.57% -> -0.32% -> -0.18%`) toward `0.00%` as pure finite-shell smoothing vanishes.

We then ran a full `narcissus` lognormal shear ensemble at `nside = 1024`, `lmax = 2048`, `dx = 120` Mpc (54 shells to $z = 3.0$, `ncorr = 3`, $N = 12$ full-sky realizations per cosmology, `min_eig > 1.1e-8` with zero correlation shrinkage needed, `23–28 s/realization` on 8 Narval CPU cores).
For $m_\nu = 0.06\,\mathrm{eV}$, we projected the exact same realized lognormal matter shells through `lensing.born_source_weights` with $\Omega_{m0}$ and with $\Omega_{cb0}$, then transformed $\kappa \to (\gamma_1, \gamma_2) \to (E_{\ell m}, B_{\ell m})$ via `lensing.kappa_to_shear` and `sht.map2alm(..., spin=2, niter=3)`.

| Ensemble arm (`nside=1024`, `dx=120` Mpc, $N=12$, $\ell \in [300, 1600]$) | vs CAMB `lensing` | vs Limber $P_{\rm tot}$ | vs discrete Born theory | Max $C_\ell^{BB} / C_\ell^{EE}$ |
|---|---:|---:|---:|---:|
| $m_\nu = 0.06\,\mathrm{eV}$, raw `counts`, $\Omega_m$ weights | **`+0.824 ± 0.042%`** (`+19.6σ`) | **`+0.694 ± 0.042%`** (`+16.5σ`) | `+0.019 ± 0.041%` | `2.70e-14` |
| $m_\nu = 0.06\,\mathrm{eV}$, raw `counts`, $\Omega_{cb}$ weights | **`-0.091 ± 0.041%`** | **`-0.220 ± 0.041%`** | `+0.019 ± 0.041%` | `2.70e-14` |
| $m_\nu = 0.00\,\mathrm{eV}$, raw `counts`, $\Omega_m$ weights | **`-0.181 ± 0.037%`** | **`-0.309 ± 0.037%`** | `-0.069 ± 0.037%` | `2.56e-14` |

![UNIONS-like shear ensemble C_ell^EE ratios at nside=1024](../figures/neutrino_ensemble_shear_check.png)

The ensemble reproduces the analytic Born curves across the entire multipole range (`+0.824 ± 0.042%` vs `+0.783%` discrete Born for $\Omega_m$; `-0.091 ± 0.041%` vs `-0.132%` for $\Omega_{cb}$; `-0.181 ± 0.037%` vs `-0.132%` for $m_\nu = 0$), with B-mode leakage at float64 floor ($< 3 \times 10^{-14}$).
The `+0.916%` difference between $\Omega_m$ and $\Omega_{cb}$ at $m_\nu = 0.06\,\mathrm{eV}$ (`+0.824%` vs `-0.091%`) matches `(1 - f_nu)^-2 - 1 = +0.916%` and vanishes in both the $\Omega_{cb}$ and massless runs.

---

## Fix in `narcissus.lensing`

Born lensing of total matter $\delta_{\rm tot}$ physically requires total $\Omega_{m0}$; changing `narcissus.lensing`'s Born weights to $\Omega_{cb0}$ would break callers supplying total-matter shells, leave the `+0.17–0.72%` CDM-vs-baryon lag intact, and bias $\ell \lesssim 30$ low where massive neutrinos cluster.

Instead, we keep `narcissus.lensing`'s Born functions exact for total-matter shells weighted by $\Omega_{m0}$, document the CAMB `"counts"` (`delta_cdm`) pitfall in `born_convergence`, and add `narcissus.lensing.camb_matter_shell_cls(pars, lmax, shells, *, target="delta_tot", ...)` (lazy-importing `camb` so `import narcissus` keeps zero runtime dependency on `camb` or `glass`):

- For `target="delta_tot"` (default) or `target="delta_nonu"`, it computes $\sqrt{P_{\rm target}(k, z) / P_{\rm cdm}(k, z)}$ from CAMB's power-spectrum interpolators (padded flat in $k$ to cover low-$z$ and high-$\ell$ bounds) and passes it as `bias_kz` to each `camb.sources.SplinedSourceWindow(..., source_type="counts")`.
- For `target="delta_cdm"`, it matches `glass.ext.camb.matter_cls` identically while preserving `pars.NonLinear` across `set_for_lmax`.
- It returns the symmetric `(S, S, lmax + 1)` matrix consumed directly by `narcissus.lognormal.solve_gaussian_spectra` and `narcissus.cmb.tail_power_spectrum`.
- Covered by `tests/test_lensing.py::test_camb_matter_shell_cls_total_matter_removes_cdm_and_neutrino_bias`, which verifies both exact parity with `glass.ext.camb.matter_cls` at `target="delta_cdm"` and `< 0.05%` agreement with Limber `delta_tot` at `target="delta_tot"` (removing the `+1.1%` raw excess).
