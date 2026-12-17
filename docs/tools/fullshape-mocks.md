# 3D Redshift-Space Forward Mocks (`narcissus.fullshape.mocks`)

## What it does

`narcissus.fullshape.mocks` generates end-to-end differentiable 3D redshift-space galaxy mocks in both periodic-box (plane-parallel) and full lightcone (radial / wide-angle) geometry, reusing `narcissus.fields.nbody` and `narcissus.cosmology.theory` cosmology and unit conventions (Mpc, Mpc$^{-1}$, km/s, degrees):

- **Gravity & peculiar-velocity models:** Zel'dovich (`"za"`), 2LPT (`"2lpt"`), FastPM particle-mesh (`"pm"`), and a positive-definite 3D lognormal + Zel'dovich baseline (`lognormal_za_fields`).
- **Exact RSD displacement:** $\mathbf{s} = \mathbf{x} + \hat{n}(\mathbf{v}\cdot\hat{n})/(aH) = \mathbf{x} + \hat{n}(\frac{d\mathbf{x}}{d\ln a}\cdot\hat{n})$ for plane-parallel (`los="x"|"y"|"z"` or 3-vector) and radial lightcone (`los="radial"`) geometry, with optional reparameterized Finger-of-God dispersion.
- **Differentiable galaxy bias & HOD:** Lagrangian bias (`lagrangian_bias_weights`, $b_1^L = b_1 - 1, b_2, b_{s^2}$), Eulerian bias (`eulerian_bias_field`), and smooth reparameterized 5-parameter Zheng et al. (2007) HOD (`hod_expected_counts`, `sample_hod_galaxies`).
- **Survey realism:** HEALPix RING and RA/Dec angular masks (`apply_angular_mask`), radial $n(z)$ selection + FKP weights (`apply_radial_selection`), SPHEREx/photo-$z$ radial scatter & catastrophic outliers (`apply_photoz_scatter`, `photoz_comoving_sigma`), and spectroscopic fiber-collision incompleteness (`apply_fiber_collisions`, both discrete cKDTree NN-upweighting and smooth differentiable proximity weights).
- **3D multipole measurement & closure:** differentiable periodic-box $P_\ell(k)$ (`measure_pk_multipoles`, with exact Jing 2005 CIC shot-noise correction), $\xi_\ell(s)$ (`measure_xi_multipoles`), and analytic Kaiser + FoG + photo-$z$/outlier-dilution multipoles (`kaiser_pk_multipoles`, `fit_kaiser_fsigma8`).

## How to call it

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.fields import nbody
from narcissus.fullshape import mocks

cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)
k = jnp.geomspace(1e-4, 10.0, 256)
pk0 = theory.linear_matter_power(cosmo, k, jnp.asarray(0.0))
latents = jax.random.normal(jax.random.key(0), (64, 64, 64))

# Discrete 3D redshift-space mock catalogue (e.g. high-z sigma_NMAD = 0.01, f_cat = 2%)
cat = mocks.sample_box_catalog(
    cosmo, latents, k, pk0,
    box_size=1500.0, z=0.8, nbar=4e-4, key=jax.random.key(1),
    model="2lpt", b1=1.8, sigma_z=0.01, f_cat=0.02,
)
delta_s = mocks.paint_cic(cat.pos_rsd, box_size=1500.0, n_mesh=128)
k_eff, pk_ells, _ = mocks.measure_pk_multipoles(
    delta_s, box_size=1500.0, k_edges=np.linspace(0.01, 0.20, 20),
    shot_noise=1500.0**3 / cat.pos_rsd.shape[0],
)
```

## What it was checked against

Validated on 8 CPU cores (`slurm/run_fullshape_mocks.sh`):

- **Unit & autodiff suite (`pytest tests/test_fullshape_mocks.py`):** 18/18 passed in 80.7 s, verifying exact linear-regime Kaiser $P_0, P_2, P_4$ recovery for ZA/2LPT/PM, exact finite-difference parity of reverse-mode `jax.grad` through periodic-box ZA/2LPT/PM $\to P_\ell(k), \xi_\ell(s)$ and through the 2LPT lightcone + HEALPix mask + $n(z)$ + photo-$z$ + fiber-collision pipeline, and HOD gradients across all 5 parameters.
- **3-axis LOS-averaged $f\sigma_8$ closure (`scripts/validate_fullshape_mocks.py`, 12 realizations $\times$ 3 axes, linear Kaiser fit on $k \in [0.015, 0.065]\,\text{Mpc}^{-1}$):**
  - High-$z$ photo-$z$ ($z=0.8, \sigma_{\text{NMAD}}=0.01, f_{\text{cat}}=2\%$): PM $f\sigma_8 = 0.4414 \pm 0.0059$ vs true $0.4518$ ($-2.3\%$, $-1.75\sigma$), $b_1\sigma_8$ $+0.56\%$; 2LPT $f\sigma_8 = 0.4397 \pm 0.0059$ ($-2.7\%$), $b_1\sigma_8$ $-0.32\%$.
  - Low-$z$ LSx ($z=0.3, \sigma_{\text{NMAD}}=0.005, f_{\text{cat}}=1\%$): PM $b_1\sigma_8$ $-0.08\%$, $f\sigma_8$ $-5.8\%$; 2LPT $b_1\sigma_8$ $-0.73\%$, $f\sigma_8$ $-10.1\%$ (expected nonlinear FoG/shell-crossing damping of $P_2$ under pure linear Kaiser).
  - Spec-$z$ ($z=0.5, \sigma_z=0$): PM $b_1\sigma_8$ $-1.02\%$, $f\sigma_8$ $-4.00\%$ (linear Kaiser to $k=0.065$; $<0.1\%$ at $k\le 0.08$ where nonlinear growth cancels FoG); lognormal+ZA $f\sigma_8$ $-5.04\%$; 2LPT/ZA $f\sigma_8$ $-9.7\%/-11.1\%$.
- **Lightcone benchmark ($z \in [0.15, 0.35]$, $48^3$ box):** 2.34M particles in 6.2 s, 83,384 survey-realistic galaxies (HEALPix mask + $n(z)$ + $\sigma_z=0.01, f_{\text{cat}}=2\%$ + $62''$ fiber collisions) in 5.1 s, measured $\sigma_{\text{NMAD}} = 0.01017$.
- **JIT autodiff speed ($32^3$, 8 CPUs):** 13 ms/call (2LPT) and 205 ms/call (5-step PM) for full forward + reverse-mode `jax.grad`.

## Limits

- Pure linear Kaiser fits to nonlinear 2LPT/ZA/PM mocks show $O(3\text{–}10\%)$ $f\sigma_8$ shifts on quasi-linear scales ($k \gtrsim 0.05\,\text{Mpc}^{-1}$) due to 1-loop RSD / shell-crossing velocity damping; full-shape inference beyond $k \approx 0.05\,\text{Mpc}^{-1}$ should pair these mocks with `narcissus.fullshape.eft`.
- `lightcone_particles(..., model="pm")` evolves the periodic box to the mid-lightcone scale factor and drifts along linear-growth trajectories to crossing; for very deep lightcones spanning $\Delta z \gtrsim 1$, prefer `nbody.pm_shells` or multi-snapshot lightcone slicing.
- Discrete Poisson sampling (`sample_box_catalog`, `extract_lightcone_catalog`) and exact cKDTree fiber collisions (`differentiable=False`) are non-differentiable; use continuous-weight painting (`paint_cic` + `lagrangian_bias_weights` / `sample_hod_galaxies` + `apply_fiber_collisions(..., differentiable=True)`) for gradient-based inference.
