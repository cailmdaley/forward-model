# `baryons`: baryonic feedback on the matter power spectrum and on shells

## What it does

Gas expelled from haloes by active galactic nuclei lowers the matter power spectrum by 10% to 25% at $k \approx 5$–$10\,h\,{\rm Mpc}^{-1}$ in current hydrodynamical simulations, which moves cosmic-shear spectra by several percent at $\ell \gtrsim 1000$.
`baryons` applies a feedback suppression $S(k, z) = P_{\rm hydro}/P_{\rm DMO}$ to the matter power spectrum `pk_fn(cosmo, k, z)` that [`theory`](theory.md) projects onto shells, so every downstream field ([`lognormal`](lognormal.md) shells, [`lensing`](lensing.md) convergence and shear, [`clustering`](clustering.md)) carries it and gradients flow from the feedback parameters to the maps.

Three models, all in JAX and differentiable:

- **BCemu2025** (`load_bcemu`, `bcemu_suppression`): the neural-network emulator of the baryonification model of Schneider & Teyssier (2015) by Giri & Schneider, with eight physical parameters (gas profile slope and core $\Theta_{\rm co}$, characteristic mass $\log_{10} M_c$, $\mu$, $\delta$, ejection radius $\eta$, stellar terms $\delta_\eta$ and $N_*$, baryon fraction $f_b$), read from BCemu's own weight files and evaluated in JAX.
- **$A_{\rm mod}$** (`amod_pk`): $P = P_{\rm L} + A_{\rm mod}(P_{\rm NL} - P_{\rm L})$ of Amon & Efstathiou (2022), one parameter.
- **HMcode-2020** with $\log_{10} T_{\rm AGN}$: already in [`theory`](theory.md) through `make_cloelib_pk(nonlinear_model="mead2020_feedback")`.

`suppressed_pk` wraps any suppression onto any `pk_fn`; `suppress_shells` applies the same feedback to shells that were not drawn from spectra (for example N-body shells) as the harmonic filter $\sqrt{C_\ell^{\rm bary}/C_\ell^{\rm DMO}}$ per shell.

The JAX port of BCemu2025 reproduces BCemu's own NumPy evaluation to $4\times10^{-16}$ and is 47 times faster on a $50 \times 200$ $(z, k)$ grid (0.95 ms against 45 ms), with exact gradients.
Fitted by gradient descent, it matches the suppression of 15 hydrodynamical simulations to 0.10%–0.69% rms at $z = 0$ over $0.05 < k < 10\,h\,{\rm Mpc}^{-1}$; carried through `narcissus` shells, the suppression of the convergence spectrum agrees with CCL to $5\times10^{-4}$ for $\ell \le 3000$.

## Use it

```python
import jax.numpy as jnp
from narcissus.cosmology import theory
from narcissus.fields import baryons

emu = baryons.load_bcemu(bcemu_dir)            # BCemu2025_meta.json and the 21 weight files
params = jnp.array([0.3, 13.1, 1.0, 6.0, 0.10, 0.22, 0.028, 0.159])   # order of baryons.BCEMU_PARAMS
s = baryons.bcemu_suppression(emu, params, k, z, h=cosmo.h)          # (Nz, Nk), k in Mpc^-1

pk = theory.make_cloelib_pk(nonlinear_model="mead2020")
pk_bary = baryons.suppressed_pk(pk, lambda c, k, z: baryons.bcemu_suppression(emu, params, k, z, h=c.h))
cls = theory.shell_cls_from_pk(cosmo, shells, lmax, pk_bary)        # then lognormal, lensing as usual

pk_amod = baryons.amod_pk(pk_lin, pk_nl, a_mod=0.8)                 # one-parameter alternative
delta_alm_bary = baryons.suppress_shells(delta_alm, cls_bary, cls_dmo)   # existing shells
```

`bcemu_suppression` interpolates linearly over the emulator's $(z, q_2)$ training grid and in $\ln k$; it holds the value of the last node above $k = 12.5\,h\,{\rm Mpc}^{-1}$ and $z = 3.04$, and ramps to one over the decade below $k = 0.034\,h\,{\rm Mpc}^{-1}$.
The weight files come from `BCemu.download.download_emulators("BCemu2025")` (or the BCemu GitHub release v2.0.3); reading them needs `msgpack`.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| `bcemu_suppression`, 200 random parameter sets (±1.5 standard deviations of the training set), random $z \in [0, 3]$ and $q_2$ | BCemu 2.0.6 `BCemu2025.get_boost`, NumPy backend | $4.4\times10^{-16}$ maximum absolute difference in $S$ | `results/baryons_validation.json` |
| BCemu fit (7 free parameters, $f_b$ fixed to each simulation's $\Omega_b/\Omega_m$), $z = 0$ | BAHAMAS ($\log T_{\rm AGN} = 7.6, 7.8, 8.0$), FLAMINGO (L1_m9 and its fgas +2σ, −2σ, −4σ, −8σ and Jet variants), IllustrisTNG-100 and -300, EAGLE, Illustris, Horizon-AGN, MassiveBlack-II | 0.10%–0.69% rms in $S$ ($\le 1.5\%$ maximum; Illustris worst in rms); at $z = 1$, 0.13%–0.50% rms | same |
| HMcode-2020 in CAMB at the simulation's $T_{\rm AGN}$, no fit | BAHAMAS 7.6, 7.8, 8.0 | 0.63%–0.89% rms at $z = 0$, 0.90%–1.15% at $z = 1$; up to 2.1% maximum | same |
| $A_{\rm mod}$, best fit per simulation | the same 15 simulations | 2.4%–4.6% rms at $z = 0$ ($A_{\rm mod}$ from 0.68 for Illustris to 1.05 for MassiveBlack-II) | same |
| HMcode-2020 feedback response of `theory.make_cloelib_pk` (JAX) | CAMB HMcode-2020, $\log T_{\rm AGN} = 7.6, 7.8, 8.0$, $z = 0, 1$, $0.01 < k < 10\,{\rm Mpc}^{-1}$ | $6.7\times10^{-4}$ to $2.2\times10^{-3}$ maximum absolute difference in $S$ | same |
| Convergence-spectrum suppression through 65 shells of 100 Mpc (`suppressed_pk` into `theory.shell_cls_from_pk`, Born weights), 3 source bins, $20 \le \ell \le 3000$ | CCL `angular_cl` with the same $P(k)$ times the same $S(k, z)$ | $\le 5.0\times10^{-4}$ in the ratio (suppression 0.855, 0.875, 0.888 at $\ell = 2000$ for $z = 0.4, 0.8, 1.2$) | same |
| `suppress_shells` harmonic filter against the spectrum route, same bins | `suppressed_pk` shells | $\le 3.4\times10^{-4}$ in the ratio | same |

Simulation suppressions are those distributed with BCemu (its `HydroSimDataSk` tables).
On 8 cores of a Narval node, the suppression on 50 redshifts × 200 wavenumbers takes 0.95 ms in `narcissus` (2.1 ms with its gradient with respect to all eight parameters), 45 ms in BCemu's NumPy backend, 4.3 ms for cloelib's JAX HMcode-2020 (the full $P(k)$, not only $S$), and 0.97 s for CAMB HMcode-2020 (a full Boltzmann and nonlinear run).
Fitting BCemu to one simulation takes 1.7–24 s of L-BFGS on JAX gradients (four starts, compilation included once).

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=01:00:00 slurm/run.sh python scripts/validate_baryons.py
```

![Baryonic suppression of six simulations with the BCemu fit and HMcode-2020; rms residuals of BCemu, A_mod and HMcode for all fifteen; and the convergence-spectrum suppression through shells against CCL](../figures/baryons_validation.png)

*Left: matter-power suppression of six simulations at $z = 0$ (thick) with the fitted BCemu model (dashed) and, for BAHAMAS, HMcode-2020 at its $T_{\rm AGN}$ (dotted). Centre: rms residual of each model for all fifteen simulations; the one-parameter $A_{\rm mod}$ is 7 to 35 times worse than BCemu. Right: the suppression of the convergence spectrum of three source bins, from narcissus shells by the spectrum route (dashed) and the harmonic filter (dotted), on top of CCL (thick).*

## Limits

- **Suppression on the power spectrum, not displacement of matter.** Baryonification proper moves particles around haloes; lognormal shells have no haloes, so the feedback enters through the spectra (exact for the two-point function, approximate for the one-point distribution and higher orders). Field-level baryonification of N-body shells around a halo catalogue is what BaryonForge does, which `narcissus` does not.
- **BCemu's training range.** The emulator was trained for $0.034 < k < 12.5\,h\,{\rm Mpc}^{-1}$, $z \leq 3.04$, one cosmology ($\Omega_m = 0.317$, $\sigma_8 = 0.812$) and parameters within its training box; outside it the values are extrapolated as above. Feedback amplitudes from fits to simulations are degenerate among the eight parameters.
- **Fits at one redshift do not fix the evolution.** The eight parameters are degenerate: two BCemu fits to FLAMINGO at $z = 0$ with equal residuals (0.22% and 0.23% rms) give convergence-spectrum suppressions at $\ell = 2000$ that differ by 1.5% (0.840 against 0.855 for $z_s = 0.4$), because they evolve differently with redshift. Fit several redshifts at once when the suppression at $z > 0$ matters.
- **$A_{\rm mod}$ is a shape, not a model.** It ties the suppression to the nonlinear boost of dark matter alone, and misses the scale dependence of every simulation here at the few-percent level above $k \approx 1\,h\,{\rm Mpc}^{-1}$.
- **The harmonic filter** of `suppress_shells` sets each shell's auto-spectrum exactly; cross-spectra between neighbouring shells come out as the geometric mean of the two shells' suppressions.
