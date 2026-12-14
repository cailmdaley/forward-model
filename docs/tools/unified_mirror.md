# Unified 3D-2D Cross-Covariance & UNIONS Mirror (`narcissus.unified_mirror`)

`narcissus.unified_mirror` connects `narcissus.nbody`, `narcissus.beyond2pt`,
`narcissus.fullshape.joint`, and `narcissus.population_mirror` on shared 3D
particle-mesh realizations so that the exact same 3D density field generates both
3D spectroscopic power spectrum multipoles $P_0(k), P_2(k)$ and 2D tomographic
lensing + beyond-2pt statistics.

## Key functions

- `pm_redshift_space_multipoles`: Evolves the same 3D linear field `delta` used by
  `nbody.pm_shells` to $a = 1/(1+z_{\rm eff})$ via `nbody.pm_particles`, constructs
  the exact Kaiser + nonlinear PM velocity-dispersion redshift-space galaxy field
  $\delta_g^s = (b_1 - 1)\delta_m^{\rm real} + \delta_m^{\rm RSD}$ along the survey
  line of sight, deconvolves CIC, adds optional shot noise, and measures $P_0(k), P_2(k)$.
- `analytic_cross_cov_pk3d_cl2d`: Analytic Gaussian transverse ($k_\parallel = 0$)
  Wick cross-covariance between 3D $P_\ell(k)$ and 2D $C_L^{g\kappa}, C_L^{\kappa\kappa}$
  (reproducing the exact $(2\ell+1)L_\ell(0)$ sign flip: $+1$ for $P_0$, $-5/2$ for $P_2$).
- `ssc_variance_sphere` / `ssc_covariance_3d2d`: Takada & Hu (2013) rank-1
  super-sample covariance coupling 3D $P_\ell(k)$ and 2D lensing / beyond-2pt.
- `assemble_joint_3d2d_covariance`: PSD-verified joint covariance assembly comparing
  block-diagonal, analytic Gaussian, empirical N-body (Ledoit-Wolf / Hartlap),
  empirical + SSC, and shuffled-seed null controls.
- `joint_fisher_and_bias`: Full joint Fisher matrix and linear parameter bias over
  all cosmology, 2D systematic, and 3D EFT nuisance parameters without block-diagonal
  factorization.
