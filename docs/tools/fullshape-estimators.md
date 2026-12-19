# Full-shape 3D clustering estimators and analytic covariance

`fullshape.estimators` measures 3D redshift-space clustering on catalogs:

- power-spectrum multipoles $P_\ell(k)$ ($\ell = 0, 2, 4$) on periodic boxes or cut-sky surveys,
- correlation-function multipoles $\xi_\ell(s)$,
- the projected correlation $w_p(r_p)$, and
- the window multipoles $Q_\ell(s)$ of a survey's randoms.

For cut-sky power spectra, it uses the Yamamoto estimator with Feldman–Kaiser–Peacock (FKP) weights, factorized into 15 fast Fourier transforms (FFTs) (Hand et al. 2017), with interlacing and mass-assignment compensation.
It paints the mesh differentiably in JAX.
`fullshape.covariance` computes differentiable analytic covariances of these multipoles: Gaussian, supersample, and window-coupled, in Fourier and configuration space.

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

`fullshape.estimators` counts pairs with `Corrfunc` when it's installed and otherwise falls back to `scipy` or pure JAX; choose with `backend=`.
`window_multipoles` measures $Q_\ell(s)$ from randoms in the convention that [`fullshape.window`](fullshape_window.md) takes.
If you divide $Q_\ell(s)$ by the same normalization as the power spectrum, you can read from $Q_0(s \to 0)$ how far that normalization is from the survey's own.

## Validation

We ran these checks on 8 CPU cores, with 80,000 weighted particles in a $500\,h^{-1}\mathrm{Mpc}$ box and `nmesh=128`:

| What | Reference | Agreement | Time (narcissus vs reference) |
| --- | --- | --- | --- |
| Periodic $P_\ell(k)$ | `pypower` | $4.68 \times 10^{-14}$ relative | 0.240 s vs 0.461 s |
| Cut-sky Yamamoto $P_\ell(k)$ | `pypower` | $3.07 \times 10^{-3}$ relative | 5.13 s (with compilation) vs 2.60 s |
| $\xi_\ell(s)$, 25k particles | `Corrfunc` | $2.13 \times 10^{-15}$ absolute | |
| Window $Q_0, Q_2, Q_4$ of a uniform slab | analytic | within 0.01 over 20–140 Mpc | |
| Gaussian $C_{\ell\ell'}(k_i, k_j)$ | `scipy.integrate.quad` and 200 mocks | $10^{-12}$; mock closure passes | 3.6 ms |

`validation/benchmark_fullshape_estimators.py` produces these numbers.

![Parity check against pypower and Corrfunc](../figures/fullshape_estimators_parity.png)

*narcissus multipoles (lines) on `pypower` and `Corrfunc` (circles) for a periodic box, a cut sky, and $\xi_\ell(s)$.*

## Limitations

- `power_spectrum_multipoles` returns even multipoles only; for the odd wide-angle ones, use [`fullshape.window`](fullshape_window.md).
- For a cut sky, `power_spectrum_multipoles` takes the line of sight per particle before painting, where `pypower` takes it per mesh cell; the 0.3% difference at `nmesh=128` shrinks with resolution.
- `fullshape.covariance` leaves out the connected trispectrum and includes supersample covariance through `sigma_b_sq`.
