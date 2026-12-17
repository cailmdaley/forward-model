# Full-shape 3D clustering estimators and analytic covariance

`narcissus.fullshape.estimators` and `narcissus.fullshape.covariance` provide pure-JAX, GPU-friendly 3D redshift-space clustering estimators ($P_\ell(k)$, $\xi(s, \mu)$, $\xi_\ell(s)$, $w_p(r_p)$) and differentiable analytic multipole covariance matrices ($C_{\ell\ell'}(k_i, k_j)$ and $C_{\ell\ell'}(s_i, s_j)$).

## What it does

- **Mesh assignment & Fourier multipoles (`narcissus.fullshape.estimators`)**:
  - `paint_mesh`: differentiable NGP/CIC/TSC/PCS B-spline mass assignment in JAX.
  - `window_multipoles`: configuration-space window multipoles $Q_\ell(s)$ ($\ell = 0, 2, 4$) of a cut-sky survey from its randoms, with the line of sight at one end of each pair as in the Yamamoto estimator, in the convention `fullshape.window.build_window_matrix` takes. Separations beyond 25 mesh cells come from FFT correlations on a mesh twice the survey's extent; closer in, a shell holds too few mesh points to average $L_\ell$ over directions (at 3 to 20 cells, mesh shells missed an analytic slab window by up to 0.07), so those shells are counted from pairs of a random subsample. Divide by the same normalisation passed to `power_spectrum_multipoles`; $Q_0(s \to 0)$ then measures how far that normalisation is from the survey's own.
  - `power_spectrum_multipoles`: 3D power-spectrum multipoles $P_\ell(k)$ ($\ell = 0, 2, 4$) with Sefusatti et al. (2016) interlacing, Hockney-Eastwood / Jing (2005) window compensation, shot-noise subtraction, and exact `rfftn` Hermitian mode counting. Supports both periodic boxes (fixed line of sight) and cut-sky FKP surveys using the Hand et al. (2017) real-spherical-harmonic Yamamoto FFT factorization (15 FFTs total for $\ell = 0, 2, 4$).
- **Configuration-space multipoles & projected clustering (`narcissus.fullshape.estimators`)**:
  - `correlation_multipoles`: $\xi(s, \mu)$ and exact bin-integrated Legendre multipoles $\xi_\ell(s)$ ($\ell = 0, 2, 4$) via Landy-Szalay (cut-sky) or exact analytic $RR$ (periodic box).
  - `projected_correlation`: $w_p(r_p) = 2 \int_0^{\pi_{\max}} \xi(r_p, \pi)\, d\pi$.
  - Pluggable pair-counting backends: `backend="auto"` uses `Corrfunc` when installed, falling back to zero-dependency `scipy.spatial.cKDTree` (`backend="scipy"`) or chunked pure-JAX (`backend="jax"`).
- **Analytic 3D multipole covariance (`narcissus.fullshape.covariance`)**:
  - `gaussian_pk_covariance`: Grieb et al. (2016) / Wadekar & Scoccimarro (2020) Gaussian covariance for uniform boxes `(volume, shot_noise)` or varying-$\bar{n}(z)$ FKP surveys (`fkp_covariance_integrals`).
  - `ssc_pk_covariance` & `window_coupled_pk_covariance`: supersample covariance ($C^{\mathrm{SSC}} = \sigma_b^2 R_{\ell_1} R_{\ell_2}$) and survey window mixing ($M C M^T$).
  - `gaussian_xi_covariance` & `pk_cov_to_xi_cov`: exact double-Hankel transform with bin-averaged spherical Bessel functions $\bar{j}_\ell(k; s_i)$ and analytic pure-shot-noise diagonal (eliminating high-$k$ Bessel ringing).

## How to call it

```python
import numpy as np
from narcissus.fullshape.estimators import (
    power_spectrum_multipoles,
    correlation_multipoles,
    projected_correlation,
)
from narcissus.fullshape.covariance import multipole_covariance

pk = power_spectrum_multipoles(
    positions,
    k_edges=np.linspace(0.02, 0.30, 29),
    nmesh=128,
    boxsize=500.0,
    ells=(0, 2, 4),
    los="z",            # or "firstpoint" with randoms_positions for cut-sky Yamamoto
    resampler="tsc",
    interlaced=True,
    compensated=True,
)

xi = correlation_multipoles(
    positions, s_edges=np.linspace(5.0, 150.0, 30), n_mu=40, boxsize=500.0
)
wp = projected_correlation(
    positions, rp_edges=np.geomspace(0.5, 40.0, 15), pi_max=40.0, boxsize=500.0
)

cov_pk = multipole_covariance(
    pk.poles, pk.k_edges, space="pk", volume=500.0**3, shot_noise=pk.shot_noise
)
```

## What it was checked against

Benchmarked on 8 CPU cores (`nmesh=128`, 80,000 weighted particles in a $500\,h^{-1}\mathrm{Mpc}$ box, float64) with `scripts/benchmark_fullshape_estimators.py`:

| Check | Reference | Agreement | Wall time (`narcissus` vs ref) |
| --- | --- | --- | --- |
| Periodic $P_\ell(k)$ ($\ell = 0, 2, 4$, TSC + interlacing) | `cosmodesi/pypower` | max rel diff `4.68e-14` | `0.240 s` vs `0.461 s` (1.92× faster) |
| Cut-sky Yamamoto $P_\ell(k)$ ($\ell = 0, 2, 4$) | `cosmodesi/pypower` | max rel diff `3.07e-3` (particle vs cell LOS) | `5.13 s` (incl. JIT) vs `2.60 s` |
| 3D $\xi_\ell(s)$ ($\ell = 0, 2, 4$, 25k particles) | `Corrfunc.theory.DDsmu` | max abs diff `2.13e-15` | `0.114 s` (`corrfunc`) / `0.584 s` (`scipy`) |
| Projected $w_p(r_p)$ (25k particles, $\pi_{\max}=30$) | `Corrfunc.theory.DDrppi` | max abs diff `2.46e-14` | `0.045 s` (`corrfunc`) / `0.253 s` (`scipy`) |
| Window $Q_0, Q_2, Q_4$ (uniform $400 \times 400 \times 150$ Mpc slab, line of sight along the short side, `nmesh=256`) | Analytic $Q_\ell(s) = (2\ell+1)\langle \prod_i (1 - |s_i|/a_i)\, L_\ell(\hat{s}_z) \rangle$ | within 0.01 over 20–140 Mpc, pair-count and mesh shells alike | 55 s (1M randoms) |
| Analytic $C_{\ell\ell'}(k_i, k_j)$ (`84 × 84`) | `scipy.integrate.quad` + 200 mocks | `1e-12` vs quad; empirical closure passes | `3.6 ms` |
| Analytic $C_{\ell\ell'}(s_i, s_j)$ (`84 × 84`) | exact Poisson shot-noise limit + PSD | `1e-12` on shot-noise diagonal | `32.1 ms` |

All 22 unit and physics tests in `tests/test_fullshape_estimators_and_cov.py` pass (`pytest -v tests/test_fullshape_estimators_and_cov.py`).

![Parity check against pypower and Corrfunc](../figures/fullshape_estimators_parity.png)

## Limits

- `power_spectrum_multipoles` currently supports even multipoles $\ell \in \{0, 2, 4\}$ (odd wide-angle dipoles $\ell = 1, 3$ belong to `narcissus.fullshape.window`).
- Cut-sky Yamamoto mode evaluates exact particle-level unit vectors $\hat{\mathbf{r}}$ before painting; `pypower` evaluates $\hat{\mathbf{r}}$ on mesh cell centers after painting, producing an $\mathcal{O}(0.3\%)$ difference at `nmesh=128` that vanishes as `nmesh` increases.
- `gaussian_pk_covariance` and `gaussian_xi_covariance` neglect the connected 4-point trispectrum ($T_{\ell\ell'}$); supersample covariance is included via `sigma_b_sq`.
