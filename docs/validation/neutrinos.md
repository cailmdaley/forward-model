# Massive neutrinos and CAMB shell spectra

GLASS's CAMB helper, `glass.ext.camb.matter_cls`, returns shell spectra of the cold dark matter density alone, and lensing those shells with total $\Omega_m$ puts the mock's lensing power above total-matter theory.
For $\sum m_\nu = 0.06$ eV the excess in shell power is +1.11% at $z = 0.20$ rising to +1.66% at $z = 5.00$: +0.916% is the neutrino fraction, $(1 - f_\nu)^{-2} - 1$, and the rest is baryons lagging behind dark matter, which is present even for massless neutrinos.

`narcissus.fields.lensing.camb_matter_shell_cls(..., target="delta_tot")` returns total-matter shell spectra from CAMB and removes both parts to 0.02%.

## Who is affected

Anyone who builds lensing mocks from `glass.ext.camb.matter_cls` and compares them with continuum lensing theory computed from total matter: CAMB's lensing source, CCL, CLOE, or a Limber integral of $P_{\rm tot}(k)$.
Galaxy-clustering shells built from the same spectra carry the dark-matter-only density too.

You are not affected when you compare a mock with its own projected theory, built from the same shell spectra and the same lensing weights: the excess is in both and cancels.
That is why a UNIONS comparison of 200 GLASS mocks against their own projected theory (`sp_validation#542`) did not see it; its +0.85% excess came from bandpower windows that stopped at $\ell = 2047$, and disappeared when they were extended to $\ell = 8191$ (`1.0085 ± 0.0017` to `1.0005 ± 0.0017`).

## The fix

Ask CAMB for the density you lens.
`camb_matter_shell_cls` takes the same CAMB parameters and GLASS-style shells as `glass.ext.camb.matter_cls` and returns the symmetric `(S, S, lmax + 1)` array that `glass` and `narcissus.fields.lognormal` consume:

```python
import camb
from narcissus.fields import lensing

pars = camb.CAMBparams()   # your cosmology, with massive neutrinos
cls = lensing.camb_matter_shell_cls(pars, lmax, shells, target="delta_tot")   # total matter, for lensing
# target="delta_nonu": CDM + baryons, for galaxy clustering; target="delta_cdm": what glass.ext.camb.matter_cls returns
```

It reweights CAMB's counts source by $\sqrt{P_{\rm target}(k, z) / P_{\rm cdm}(k, z)}$, so the Born weights stay exact with total $\Omega_m$.
Weighting the raw shells by $\Omega_{cb}$ instead (CDM plus baryons) removes only the neutrino part, leaves the baryon lag, and is wrong on large scales ($\ell \lesssim 30$), where neutrinos cluster with matter.
The `narcissus` theory front-end, [`theory.shell_cls`](../tools/theory.md), computes total-matter shells by default and needs no fix.

## What CAMB's counts shells contain

`glass.ext.camb.matter_cls` calls CAMB with `SplinedSourceWindow(source_type="counts")` and `counts_density=True` (identical output to that direct call).
Its shell spectra are compared with Limber projections, through the same window, of CAMB's 3D spectra of total matter (`delta_tot`), CDM plus baryons (`delta_nonu`) and CDM alone (`delta_cdm`).
UNIONS cosmology: $h = 0.6766$, $\Omega_m = 0.30966$, $\Omega_b = 0.04897$, $n_s = 0.9665$, $\sigma_8 = 0.8102$, HMCode2020 with feedback ($\log T_{\rm AGN} = 7.8$), $\Omega_m$ held fixed; one massive species gives $f_\nu = \Omega_\nu / \Omega_m = 0.004549$.
Ratios are means over $\ell \in [800, 1800]$; $z = 5.00$ is a Gaussian window, the others are 120 Mpc triangular GLASS windows.

| $\sum m_\nu$ | $z$ | counts / total | counts / CDM | CDM / (CDM + baryons) | fixed / total |
|---:|---:|---:|---:|---:|---:|
| 0.06 eV | 0.20 | 1.01109 | 1.00015 | 1.00177 | 1.00015 |
| 0.06 eV | 0.49 | 1.01128 | 1.00006 | 1.00205 | 1.00005 |
| 0.06 eV | 0.98 | 1.01176 | 1.00002 | 1.00258 | 1.00002 |
| 0.06 eV | 1.98 | 1.01290 | 1.00004 | 1.00371 | 1.00004 |
| 0.06 eV | 5.00 | 1.01664 | 1.00020 | 1.00725 | 1.00019 |
| 0 | 0.49 | 1.00212 | 1.00010 | 1.00202 | 1.00010 |
| 0 | 5.00 | 1.00736 | 1.00020 | 1.00716 | 1.00020 |

"Fixed" is `camb_matter_shell_cls(..., target="delta_tot")`.
Linear theory, HMCode2020 without feedback, Takahashi halofit and three species in the normal hierarchy give the same neutrino offset to four decimal places at $z = 0.49$.

![CAMB counts shell spectra against Limber projections of total, CDM+baryon and CDM power](../figures/neutrino_camb_counts_vs_pk.png)

*Left: counts shells over total-matter (solid), CDM+baryon (dashed) and CDM (dotted) Limber projections; the dotted lines sit at zero, so counts shells are CDM, and the fixed shells (black) sit at zero against total matter. Middle: the same excess under four nonlinear models; the massless case (dotted) keeps only the baryon lag, and `camb_matter_shell_cls` (cyan) removes it. Right: the 3D ratios, rising from zero on large scales to the neutrino plateau, with baryon acoustic oscillations in the CDM ratio.*

## What it does to lensing

A smooth UNIONS-like source bin (mean redshift 0.752) lensed through shells of decreasing thickness to $z = 3$; discrete Born shear $C_\ell^{EE}$ over CAMB's lensing spectrum, mean over $\ell \in [300, 1600]$:

| Shell thickness (shells) | counts, $\Omega_m$ weights | counts, $\Omega_{cb}$ weights | counts, $m_\nu = 0$ | fixed, $\Omega_m$ weights |
|---|---:|---:|---:|---:|
| 300 Mpc (21) | −1.606% | −2.500% | −2.501% | −2.681% |
| 200 Mpc (32) | −0.028% | −0.936% | −0.937% | −1.119% |
| 150 Mpc (43) | +0.526% | −0.387% | −0.388% | −0.572% |
| 120 Mpc (54) | +0.783% | −0.132% | −0.132% | −0.317% |
| 100 Mpc (65) | +0.922% | +0.006% | +0.005% | −0.180% |

The fixed shells converge from below to zero as shells thin, which is the finite-thickness smoothing alone; the counts shells overshoot towards +1.12%.
A mock with thick shells can therefore look right by accident, the smoothing deficit cancelling the excess near 200 Mpc.

![Discrete Born shear spectrum against CAMB lensing as shells thin](../figures/neutrino_shell_thickness_convergence.png)

*Each curve is a choice of shell spectra and lensing weights. Only the fixed shells (cyan, black) converge to zero; raw counts with $\Omega_m$ weights (red) head for +1.12%, and $\Omega_{cb}$ weights (blue) still keep the baryon lag.*

A full `narcissus` lognormal ensemble confirms it: `nside = 1024`, `lmax = 2048`, 54 shells 120 Mpc thick, 12 realisations per case (`ducc0 0.42.0`).

| Ensemble, $\ell \in [300, 1600]$ | vs CAMB lensing | vs Limber $P_{\rm tot}$ | vs discrete Born theory |
|---|---:|---:|---:|
| $m_\nu = 0.06$ eV, counts, $\Omega_m$ weights | +0.824 ± 0.042% | +0.694 ± 0.042% | +0.019 ± 0.041% |
| $m_\nu = 0.06$ eV, counts, $\Omega_{cb}$ weights | −0.091 ± 0.041% | −0.220 ± 0.041% | +0.019 ± 0.041% |
| $m_\nu = 0$, counts, $\Omega_m$ weights | −0.181 ± 0.037% | −0.309 ± 0.037% | −0.069 ± 0.037% |

The simulated skies match the discrete Born prediction, and the $\Omega_m$ arm is 20σ above CAMB lensing.
For a UNIONS-like analysis this excess shifts inferred $S_8$ up by roughly 0.35% to 0.40% (reported, not re-derived).

![Ensemble shear spectra over theory for the three arms](../figures/neutrino_ensemble_shear_check.png)

*Ensemble shear $C_\ell^{EE}$ over CAMB lensing (left) and over Limber $P_{\rm tot}$ (right) for the three arms, points with errors, against discrete Born theory (lines); the grey band is the $\ell \in [300, 1600]$ range of the table. The $\Omega_m$ arm (red) sits 0.5% to 0.9% high above $\ell = 100$; the other two sit just below zero, by the shell-smoothing deficit.*

## Reproduce

From the repository root; writes `results/neutrino_validation.json`, `results/neutrino_ensemble_spectra.json`, and the three figures:

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=24G --time=0:45:00 slurm/run.sh python scripts/validate_neutrinos.py
```

The test `tests/test_lensing.py::test_camb_matter_shell_cls_total_matter_removes_cdm_and_neutrino_bias` checks exact parity with `glass.ext.camb.matter_cls` at `target="delta_cdm"` and agreement with Limber `delta_tot` to better than 0.05% at `target="delta_tot"`.
