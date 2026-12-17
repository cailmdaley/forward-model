# Full-shape 3D clustering estimators and analytic covariance

`fullshape.estimators` measures 3D redshift-space clustering on catalogues: power-spectrum multipoles $P_\ell(k)$ ($\ell = 0, 2, 4$) on periodic boxes or cut-sky surveys, correlation-function multipoles $\xi_\ell(s)$, the projected correlation $w_p(r_p)$, and the window multipoles $Q_\ell(s)$ of a survey's randoms.
Cut-sky power spectra use the Yamamoto estimator with Feldman–Kaiser–Peacock (FKP) weights, factorised into 15 FFTs (Hand et al. 2017), with interlacing and mass-assignment compensation; the mesh painting is differentiable in JAX.
`fullshape.covariance` gives differentiable analytic covariances of these multipoles: Gaussian, supersample and window-coupled, in Fourier and configuration space.

## Usage

```python
import numpy as np
from narcissus.fullshape.estimators import power_spectrum_multipoles, correlation_multipoles
from narcissus.fullshape.covariance import multipole_covariance

pk = power_spectrum_multipoles(
    positions, k_edges=np.linspace(0.02, 0.30, 29), nmesh=128, boxsize=500.0,
    ells=(0, 2, 4), los="z",            # or "firstpoint" with randoms_positions for a cut sky
    resampler="tsc", interlaced=True, compensated=True,
)
xi = correlation_multipoles(positions, s_edges=np.linspace(5.0, 150.0, 30), n_mu=40, boxsize=500.0)
cov_pk = multipole_covariance(pk.poles, pk.k_edges, space="pk", volume=500.0**3, shot_noise=pk.shot_noise)
```

Pair counts use `Corrfunc` when it is installed and fall back to `scipy` or pure JAX (`backend=`).
`window_multipoles` measures $Q_\ell(s)$ from randoms in the convention [`fullshape.window`](fullshape_window.md) takes; divided by the same normalisation as the power spectrum, $Q_0(s \to 0)$ shows how far that normalisation is from the survey's own.

## Validation

On 8 CPU cores, 80,000 weighted particles in a $500\,h^{-1}\mathrm{Mpc}$ box, `nmesh=128`:

| What | Reference | Agreement | Time (narcissus vs reference) |
| --- | --- | --- | --- |
| Periodic $P_\ell(k)$ | `pypower` | $4.68 \times 10^{-14}$ relative | 0.240 s vs 0.461 s |
| Cut-sky Yamamoto $P_\ell(k)$ | `pypower` | $3.07 \times 10^{-3}$ relative | 5.13 s (with compilation) vs 2.60 s |
| $\xi_\ell(s)$, 25k particles | `Corrfunc` | $2.13 \times 10^{-15}$ absolute | |
| Window $Q_0, Q_2, Q_4$ of a uniform slab | analytic | within 0.01 over 20–140 Mpc | |
| Gaussian $C_{\ell\ell'}(k_i, k_j)$ | `scipy.integrate.quad` and 200 mocks | $10^{-12}$; mock closure passes | 3.6 ms |

Numbers from `scripts/benchmark_fullshape_estimators.py`.

![Parity check against pypower and Corrfunc](../figures/fullshape_estimators_parity.png)

*narcissus multipoles (lines) on `pypower` and `Corrfunc` (circles) for a periodic box, a cut sky and $\xi_\ell(s)$.*

## Limits

- `power_spectrum_multipoles` returns even multipoles only; the odd wide-angle ones belong to [`fullshape.window`](fullshape_window.md).
- The cut-sky line of sight is taken per particle before painting, where `pypower` takes it per mesh cell; the 0.3% difference at `nmesh=128` shrinks with resolution.
- The covariances leave out the connected trispectrum; supersample covariance is included through `sigma_b_sq`.
