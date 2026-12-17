# `baryons`: baryonic feedback on the matter power spectrum and on shells

Gas expelled from haloes by active galactic nuclei lowers the matter power spectrum by 10% to 25% at $k \approx 5$–$10\,h\,{\rm Mpc}^{-1}$ in current hydrodynamical simulations, which moves cosmic-shear spectra by several percent at $\ell \gtrsim 1000$.
`baryons` applies a feedback suppression $S(k, z) = P_{\rm hydro}/P_{\rm DMO}$ to the matter power spectrum that [`theory`](theory.md) projects onto shells, so [`lognormal`](lognormal.md) shells, [`lensing`](lensing.md) maps and [`clustering`](clustering.md) all carry it and gradients flow from the feedback parameters to the maps.
It provides the BCemu2025 emulator of baryonification (Giri & Schneider; eight physical parameters) ported to JAX, and the one-parameter $A_{\rm mod}$ model of Amon & Efstathiou (2022); HMcode-2020 with $\log_{10} T_{\rm AGN}$ is available through [`theory`](theory.md).

## Usage

```python
import jax.numpy as jnp
from narcissus.cosmology import theory
from narcissus.fields import baryons

emu = baryons.load_bcemu(bcemu_dir)                                   # BCemu's weight files
params = jnp.array([0.3, 13.1, 1.0, 6.0, 0.10, 0.22, 0.028, 0.159])   # order of baryons.BCEMU_PARAMS
s = baryons.bcemu_suppression(emu, params, k, z, h=cosmo.h)           # (Nz, Nk)

pk = theory.make_cloelib_pk(nonlinear_model="mead2020")
pk_bary = baryons.suppressed_pk(pk, lambda c, k, z: baryons.bcemu_suppression(emu, params, k, z, h=c.h))
cls = theory.shell_cls_from_pk(cosmo, shells, lmax, pk_bary)          # then lognormal, lensing as usual
```

`suppressed_pk` wraps any suppression onto any power spectrum; `amod_pk` gives the $A_{\rm mod}$ alternative.
`suppress_shells` applies feedback to shells not drawn from spectra, such as N-body shells, as a per-shell harmonic filter.
The weight files come from `BCemu.download.download_emulators("BCemu2025")` and need `msgpack` to read.

## Validation

- The JAX port reproduces BCemu 2.0.6's NumPy evaluation to $4.4\times10^{-16}$ over 200 random parameter sets, and is 47 times faster on 50 redshifts × 200 wavenumbers (0.95 ms against 45 ms on 8 cores).
- Fitted by gradient descent (1.7–24 s per simulation), BCemu matches the suppression of 15 hydrodynamical simulations (BAHAMAS, FLAMINGO variants, IllustrisTNG, EAGLE, Illustris, Horizon-AGN, MassiveBlack-II) to 0.10%–0.69% rms at $z = 0$ over $0.05 < k < 10\,h\,{\rm Mpc}^{-1}$.
- HMcode-2020 at each BAHAMAS run's $T_{\rm AGN}$, without fitting, reaches 0.63%–0.89% rms; best-fit $A_{\rm mod}$ reaches 2.4%–4.6%.
- Carried through 65 shells of 100 Mpc, the convergence-spectrum suppression of three source bins agrees with CCL to $5.0\times10^{-4}$ for $20 \le \ell \le 3000$; the `suppress_shells` filter agrees with the spectrum route to $3.4\times10^{-4}$.

Numbers from `scripts/validate_baryons.py`.

![Baryonic suppression of six simulations with the BCemu fit and HMcode-2020; rms residuals of BCemu, A_mod and HMcode for all fifteen; and the convergence-spectrum suppression through shells against CCL](../figures/baryons_validation.png)

*BCemu fits every simulation far better than $A_{\rm mod}$, and the suppression carried through shells lands on CCL's.*

## Limits

- Feedback enters through the power spectrum, which is exact for two-point statistics but approximate beyond; lognormal shells have no haloes to move matter around, as [`baryonify`](baryonify.md) does for N-body shells.
- BCemu was trained for $0.034 < k < 12.5\,h\,{\rm Mpc}^{-1}$, $z \leq 3.04$ and one cosmology; outside that range values are held or ramped, not modelled.
- Fits at one redshift do not fix the evolution: two equally good BCemu fits to FLAMINGO at $z = 0$ give convergence suppressions differing by 1.5% at $\ell = 2000$.
- $A_{\rm mod}$ misses the scale dependence of every simulation tested at the few-percent level above $k \approx 1\,h\,{\rm Mpc}^{-1}$.
- `suppress_shells` sets each shell's auto-spectrum exactly; cross-spectra get the geometric mean of the two shells' suppressions.
