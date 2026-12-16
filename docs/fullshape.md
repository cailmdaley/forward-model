# Full-shape 3D redshift-space galaxy clustering (`narcissus.fullshape`)

`narcissus.fullshape` extends `narcissus` beyond 2D angular projections to a pure-JAX, end-to-end differentiable 3D redshift-space galaxy clustering stack for spectroscopic surveys (DESI, Euclid), spectrophotometric / narrow-band 3D surveys (SPHEREx, LSx, higher-$z$ $\sigma_{\rm NMAD} \sim 0.01$ samples), and joint 3D full-shape × 2D weak-lensing analyses.

## Modules

| Module | What it provides | Tool page |
| --- | --- | --- |
| `narcissus.fullshape.eft` | 1-loop Eulerian EFTofLSS $P_\ell(k)$ ($\ell = 0, 2, 4$), IR resummation, Alcock–Paczynski distortions, FFTLog $\xi_\ell(s)$, and projected $w_p(r_p)$ | [`tools/fullshape_eft.md`](tools/fullshape_eft.md) |
| `narcissus.fullshape.window` | 3D survey window matrix $W_{\ell\ell'}(k,k')$, global/radial integral constraints, Yamamoto wide-angle expansion, fiber assignment / $\theta$-cuts / PIP, and photo-$z$ radial smearing (Gaussian, Lorentzian, double-Gaussian, Cauchy, catastrophic outliers) | [`tools/fullshape_window.md`](tools/fullshape_window.md) |
| `narcissus.fullshape.estimators` | Differentiable NGP/CIC/TSC/PCS painting, periodic and cut-sky Yamamoto FKP $P_\ell(k)$ (15-FFT factorization), and Landy–Szalay $\xi_\ell(s)$ / $w_p(r_p)$ | [`tools/fullshape-estimators.md`](tools/fullshape-estimators.md) |
| `narcissus.fullshape.covariance` | Differentiable analytic Gaussian + SSC + window-coupled multipole covariances $C_{\ell\ell'}(k_i, k_j)$ and $C_{\ell\ell'}(s_i, s_j)$ | [`tools/fullshape-estimators.md`](tools/fullshape-estimators.md) |
| `narcissus.fullshape.mocks` | Differentiable 3D RSD box & lightcone forward mocks (ZA, 2LPT, FastPM, lognormal+ZA), Lagrangian/Eulerian bias, smooth Zheng07 HOD, masks, $n(z)$, photo-$z$ scatter/outliers, and fiber collisions | [`tools/fullshape-mocks.md`](tools/fullshape-mocks.md) |
| `narcissus.fullshape.joint` | Joint 3D full-shape clustering × 2D weak lensing ($\Delta\Sigma$, $\gamma_t$, 3×2pt) bridge with shared cosmology, 1-loop bias, NLA IA, photo-$z$ smearing, analytic 3D×2D cross-covariance, and Fisher/likelihood tools | [`src/narcissus/fullshape/joint.py`](https://github.com/cailmdaley/narcissus/blob/main/src/narcissus/fullshape/joint.py) |

Submodules are loaded lazily on attribute access (`from narcissus import fullshape; fullshape.eft`, etc.), and the core EFT symbols are also re-exported directly on `narcissus.fullshape`.

## Quickstart

```python
import jax.numpy as jnp
from narcissus.cosmology.theory import Cosmology
from narcissus.fullshape import eft, window, estimators, covariance, mocks, joint

cosmo = Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.8111)
b1 = 1.85
bs2, b3nl = eft.coevolution_bias(b1)
params = eft.EFTParams(b1=b1, b2=-0.45, bs2=bs2, b3nl=b3nl, c0=-2.5, c2=-6.0, P_shot=3000.0)

# 1. 1-loop EFTofLSS multipoles P_0, P_2, P_4 (k in h/Mpc)
k_obs = jnp.linspace(0.01, 0.25, 49)
pk_ells = eft.eft_multipoles_from_cosmology(cosmo, z=0.5, k_obs=k_obs, params=params)

# 2. Apply photo-z radial smearing (e.g. sigma_NMAD = 0.01 at z = 1.0)
sigma_r = window.sigma_r_from_sigma_nmad(sigma_nmad=0.01, z=1.0, H_z=178.0)
S_pz = window.photoz_multipole_matrix(k_obs, sigma_r, f_cat=0.02)
pk_smeared = window.apply_photoz_smearing(pk_ells, S_pz)

# 3. Analytic Gaussian multipole covariance
k_edges = jnp.linspace(0.0075, 0.2525, 50)
cov = covariance.multipole_covariance(pk_smeared, k_edges, space="pk", volume=1e9, shot_noise=3000.0)
```

## Validation summary

Each module was benchmarked against external reference codes, analytic limits, finite-difference gradients, and real-sky data:

| Component | Reference / check | Headline result |
| --- | --- | --- |
| `eft` | `FOLPS-nu` parity ($z=0.5$, with/without AP) + finite-diff `jax.grad` | $<0.022\%$ (no AP) and $<0.091\%$ (with AP) across $P_0, P_2, P_4$; $>30\times$ faster under JIT; `jax.grad` agrees to $\le 2.1 \times 10^{-8}$ |
| `window` | Wilson (2017) / `pypower` conventions, exact Gaussian-Bessel & strong-damping $k\sigma_r \le 50$ limits | Gaunt $<10^{-14}$, photo-$z$ smearing $<10^{-11}$ up to $k\sigma_r = 50$, full-pipeline autodiff $<10^{-4}$ |
| `estimators` & `covariance` | `cosmodesi/pypower`, `Corrfunc`, `scipy.integrate.quad` + 200 mocks | Periodic $P_\ell$ matches `pypower` to $4.7 \times 10^{-14}$ ($1.9\times$ faster); cut-sky Yamamoto to $0.3\%$; $\xi_\ell, w_p$ match `Corrfunc` to $\sim 2 \times 10^{-15}$ |
| `mocks` | 3-axis LOS-averaged $f\sigma_8$ closure (12 mocks) + lightcone benchmark + autodiff | Recovers $f\sigma_8$ to $-2.3\%$ in the high-$z$ $\sigma_{\rm NMAD} = 0.01, f_{\rm cat}=2\%$ regime; 2LPT forward+grad in 13 ms ($32^3$) |
| `joint` | Shared-bias 3D×2D Fisher forecasts + real-sky DESI DR1 LRG NGC (UNIONS shear blinded) | Tightens $S_8$ by $4.8\times$ (DESI spec-$z$) and $\sim 13\times$ ($\sigma_{\rm NMAD}=0.01$ / LSx); recovers DESI DR1 LRG $b_1 = 2.03 \pm 0.20$ |

Run the combined full-shape test suite with:

```bash
pytest -v tests/test_fullshape_*.py
```
