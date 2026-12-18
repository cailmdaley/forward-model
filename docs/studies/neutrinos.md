# Massive neutrinos and CAMB shell spectra

GLASS's CAMB helper, `glass.ext.camb.matter_cls`, returns shell spectra of the cold dark matter (CDM) density alone.
If you lens those shells with total $\Omega_m$, the mock's lensing power comes out above total-matter theory.
For $\sum m_\nu = 0.06$ eV, the excess in shell power is +1.11% at $z = 0.20$ and rises to +1.66% at $z = 5.00$.
Of that, +0.916% is the neutrino fraction, $(1 - f_\nu)^{-2} - 1$.
The rest is baryons lagging behind dark matter, which happens even for massless neutrinos.
`narcissus.fields.lensing.camb_matter_shell_cls(..., target="delta_tot")` returns total-matter shell spectra from CAMB and removes both parts to 0.02%.

## Who is affected

You're affected if you build lensing mocks from `glass.ext.camb.matter_cls` and compare them with continuum lensing theory computed from total matter: CAMB's lensing source, CCL, CLOE, or a Limber integral of $P_{\rm tot}(k)$.
Galaxy-clustering shells built from the same spectra are also CDM-only.

You aren't affected if you compare a mock with its own projected theory, built from the same shell spectra and the same lensing weights.
The excess is in both and cancels.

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
If you instead weight the raw shells by $\Omega_{cb}$ (CDM plus baryons), you remove only the neutrino part and keep the baryon lag.
That weighting is also wrong on large scales ($\ell \lesssim 30$), where neutrinos cluster with matter.
The `narcissus` theory front-end, [`theory.shell_cls`](../tools/theory.md), computes total-matter shells by default and needs no fix.

## Setup

We compare CAMB's counts shell spectra, as `glass.ext.camb.matter_cls` computes them, with Limber projections of CAMB's 3D spectra through the same window: total matter (`delta_tot`), CDM plus baryons (`delta_nonu`), and CDM alone (`delta_cdm`).
The cosmology is UNIONS-like: $h = 0.6766$, $\Omega_m = 0.30966$, $\Omega_b = 0.04897$, $n_s = 0.9665$, $\sigma_8 = 0.8102$, and HMCode2020 with feedback ($\log T_{\rm AGN} = 7.8$).
We hold $\Omega_m$ fixed, and one massive species gives $f_\nu = \Omega_\nu / \Omega_m = 0.004549$.
Each ratio is a mean over $\ell \in [800, 1800]$.

## Results

The counts shells match the CDM projection to $2 \times 10^{-4}$ at every redshift, so they are CDM.
Against total matter, they are high by 1.01109 at $z = 0.20$, 1.01176 at $z = 0.98$, and 1.01664 at $z = 5.00$.
With massless neutrinos, the baryon lag alone gives 1.00212 at $z = 0.49$ and 1.00736 at $z = 5.00$.
`camb_matter_shell_cls(..., target="delta_tot")` brings the ratio to between 1.00002 and 1.00020 in every case.
Linear theory, HMCode2020 without feedback, Takahashi halofit, and three species in the normal hierarchy give the same neutrino offset to four decimal places at $z = 0.49$.

![CAMB counts shell spectra against Limber projections of total, CDM+baryon and CDM power](../figures/neutrino_camb_counts_vs_pk.png)

*Left: counts shells over total-matter (solid), CDM+baryon (dashed), and CDM (dotted) Limber projections; the dotted lines are at zero, so counts shells are CDM, and the fixed shells (black) are at zero against total matter. Middle: the same excess under four nonlinear models. Right: the 3D ratios, rising from zero on large scales to the neutrino plateau.*

The excess also appears in lensing.
We ran a `narcissus` lognormal ensemble of a smooth UNIONS-like source bin (mean redshift 0.752; `nside = 1024`, `lmax = 2048`, 54 shells 120 Mpc thick, 12 realizations per case).
Its shear $C_\ell^{EE}$ ratios over $\ell \in [300, 1600]$ are:

| Ensemble | vs CAMB lensing | vs Limber $P_{\rm tot}$ | vs discrete Born theory |
|---|---:|---:|---:|
| $m_\nu = 0.06$ eV, counts, $\Omega_m$ weights | +0.824 ± 0.042% | +0.694 ± 0.042% | +0.019 ± 0.041% |
| $m_\nu = 0.06$ eV, counts, $\Omega_{cb}$ weights | −0.091 ± 0.041% | −0.220 ± 0.041% | +0.019 ± 0.041% |
| $m_\nu = 0$, counts, $\Omega_m$ weights | −0.181 ± 0.037% | −0.309 ± 0.037% | −0.069 ± 0.037% |

The simulated skies match the discrete Born prediction, and the $\Omega_m$-weighted arm is 20σ above CAMB lensing.
For a UNIONS-like analysis, this excess shifts the inferred $S_8$ up by roughly 0.35% to 0.40% (a reported estimate that we didn't re-derive).

![Ensemble shear spectra over theory for the three arms](../figures/neutrino_ensemble_shear_check.png)

*Ensemble shear $C_\ell^{EE}$ over CAMB lensing (left) and over Limber $P_{\rm tot}$ (right), points with errors, against discrete Born theory (lines). The $\Omega_m$ arm (red) is 0.5% to 0.9% high above $\ell = 100$; the other two are just below zero because of the shell-smoothing deficit.*

## What it means for a user

Whenever you compare a mock with total-matter theory, use `camb_matter_shell_cls(..., target="delta_tot")` for lensing shells and `target="delta_nonu"` for clustering shells.
Thick shells can hide the problem.
Finite-thickness shells lose power to smoothing, so with raw counts shells and $\Omega_m$ weights the two errors cancel near 200 Mpc (−0.028%).
The same shells at 100 Mpc are +0.922% high.
As the shells get thinner, the fixed shells converge to zero from below.

`validation/validate_neutrinos.py` produces these numbers.
`tests/test_lensing.py` checks exact parity with `glass.ext.camb.matter_cls` at `target="delta_cdm"` and agreement with Limber `delta_tot` to better than 0.05% at `target="delta_tot"`.
