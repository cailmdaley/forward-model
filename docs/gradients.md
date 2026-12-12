# Float64 Adjoint & Finite-Difference Gradient Gate (`tests/test_gradients.py`)

[tests/test_gradients.py](../tests/test_gradients.py) runs a single parametrized `float64` gradient gate across every differentiable primitive in `fwdmodel` (`79` primitive cases across `sht`, `lognormal`, `lensing`, `condition`, `cmb`, `catalog`, `theory`, and `contracts`) plus a unit check on the curved-sky Kaiser–Squires sign convention.

For each primitive $f(x) \to y$ under `jax.jit`:

1. **JVP / VJP adjoint transpose (`rtol = 1e-12`, `atol = 1e-14`):** verifies $\langle \mathrm{JVP}(f)(x, dx), u \rangle = \langle dx, \mathrm{VJP}(f)(x, u) \rangle$ on an independent random cotangent $u$ normalized per output leaf so every leaf of a multi-output primitive contributes equally.
2. **Scalar VJP vs central finite difference (`rtol = 1e-10`, `atol = 1e-12`):** verifies $\langle dx, \mathrm{VJP}(f)(x, u_{\rm fd}) \rangle = \langle (f(x + h\,dx) - f(x - h\,dx)) / (2h), u_{\rm fd} \rangle$ with elementwise subtraction before contracting and $h$ chosen so both floating-point roundoff ($\sim \epsilon |f| / (2h)$) and truncation ($\sim h^2 |f'''| / 6$) stay below $10^{-10}$.
3. **Per-leaf L2 FD vs JVP (`rtol = 1e-9`):** checks the worst-case relative L2 norm across every output leaf individually.

## Measured Agreement (`pytest tests/test_gradients.py`, 80/80 passed)

| Module | Primitives | Max JVP–VJP rel. err | Max VJP–FD rel. err | Max per-leaf L2 FD rel. err |
|---|---:|---:|---:|---:|
| `sht` (HEALPix, rings, GL, off-grid, filters) | 25 | `5.82e-15` | `3.60e-11` | `4.56e-11` |
| `lognormal` (incl. `ensure_positive_definite`) | 12 | `1.67e-14` | `2.44e-11` | `7.65e-11` |
| `lensing` (incl. `stream_born_lensing` on HPX/GL) | 16 | `5.08e-15` | `3.92e-11` | `8.43e-11` |
| `condition` (incl. `condition_hr_masked_resid`, `pinv`) | 10 | `8.52e-15` | `5.27e-11` | `8.06e-11` |
| `cmb` | 4 | `1.03e-14` | `4.55e-11` | `9.00e-11` |
| `catalog` (`paint_sources`, `inject_systematics`) | 4 | `7.55e-15` | `8.57e-12` | `8.13e-11` |
| `theory` (analytic, `PowerSpectrumCorrection`, `cloelib`) | 7 | `4.56e-15` | `7.45e-11` | `1.82e-10` |
| `contracts` (`ParametricTransferBaseline`) | 1 | `3.46e-16` | `6.88e-11` | `2.87e-10` |
| **All primitives** | **79** | **`1.67e-14`** (med `4.47e-16`) | **`7.45e-11`** (med `3.10e-12`) | **`2.87e-10`** (med `2.18e-11`) |

![Float64 adjoint and finite-difference gradient gate summary](plots/gradient_gate_summary.png)

## Implementation Notes

- **Rank-deficient pseudoinverse differentiation (`condition._safe_pinv_spd`):** `condition.min_norm_cross_cov(..., eigenvalue_rtol=...)` implements a `jax.custom_jvp` using the exact constant-rank symmetric Golub–Pereyra Moore–Penrose derivative $d(A^+ b) = A^+(db - dA\,x) + A^+ A^+ dA\,(b - P b) + (I - P)\,dA\,A^+ x$ (with $x = A^+ b$ and $P = A A^+$), avoiding `eigh` eigenvector-derivative singularities on zero or repeated eigenvalues. Verified on both zero-$\ell_{0,1}$ (`JVP-VJP = 1.47e-15`, `VJP-FD = 2.22e-11`) and rank-1-out-of-2 $\ell \ge 2$ projections (`JVP-VJP = 0.00e+00`, `VJP-FD = 1.72e-11`, `L2-FD = 4.50e-11`).
- **Curved-sky Kaiser–Squires sign convention (`lensing.kappa_to_shear_factor`, `lensing.kappa_alm_to_shear_alm`):** applies $E_{\ell m} = -\sqrt{(\ell + 2)(\ell - 1) / (\ell(\ell + 1))}\,\kappa_{\ell m}$ ($\ell \ge 2$, $B_{\ell m} = 0$), matching `GLASS` and `KaRMMa` in the HEALPix spin-2 convention. `jax-fli` (`_src/lensing/_kaiser_squires.py`) uses the opposite $+$ sign; account for this sign flip when cross-checking against `jax-fli` or `BornRaytrace`.
- **Finite-difference conditioning:** perturbations on power-law spectra (`cl_tail`, `noise_cl`, `target_cross`) are scaled elementwise proportionally to the primal amplitude so high-$\ell$ modes do not suffer $O(10)$ relative perturbations inside $\sqrt{C_\ell}$.
