# `narcissus.sbi_mirror`

Pure-JAX + Optax Simulation-Based Inference (Neural Posterior Estimation) and Simulation-Based Calibration (SBC) / TARP coverage diagnostics for the unified 3D + 2D + beyond-2pt UNIONS mirror.

## Key APIs

- **`moped_compression_matrix(jac, prec, cov=None)`**: Gram-Schmidt orthonormalized MOPED score compression (`B @ C @ B.T = I`, 100% Fisher preservation).
- **`PolynomialMeanEmulator`**: Ridge-regularized degree-2/3 polynomial mean emulator for exact matched Gaussian-likelihood posterior evaluation.
- **`gaussian_posterior_grid_2d(...)`**: Exact 2D gridded Gaussian-likelihood posterior over `(S_8, Omega_m)` prior bounds (zero MCMC error).
- **`CosmologyCovarianceEmulator`** & **`gaussian_posterior_grid_2d_cosmo_cov(...)`**: Smooth, strictly SPD Log-Euclidean covariance emulator `C(theta)` (factorized log-std + matrix-log correlation) and exact 2D gridded cosmology-dependent-covariance Gaussian likelihood (`log|C(theta)| + (d - mu)^T C(theta)^{-1} (d - mu)`).
- **`fit_multiparam_moped_compressor(...)`**: Fits a regularized polynomial mean emulator and residual covariance strictly on training mocks to construct a multi-parameter (cosmology + nuisance) MOPED compressor.
- **`ConditionalMDNEnsemble`**: Ensemble of pure-JAX full-covariance conditional Mixture Density Networks trained with AdamW + cosine decay + early stopping.
- **`sbc_rank_test(...)`**, **`tarp_coverage_test(...)`**, & **`posterior_summary_metrics(...)`**: Talts et al. (2018) rank-histogram SBC, Lemos et al. (2023) TARP random-point joint coverage, empirical RMSE, epistemic broadening ratio, and 2D FoM diagnostics.
- **`compare_sbi_vs_gaussian(...)`**: Side-by-side SBI vs matched Gaussian coverage, width ratio, correlation ratio, FoM ratio, and bias diagnostics.
