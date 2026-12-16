# `narcissus.sbi_mirror`

Pure-JAX + Optax Simulation-Based Inference (Neural Posterior Estimation) and Simulation-Based Calibration (SBC) / TARP coverage diagnostics for the unified 3D + 2D + beyond-2pt UNIONS mirror.

## Key APIs

- **`moped_compression_matrix(jac, prec, cov=None)`**: Gram-Schmidt orthonormalized MOPED score compression (`B @ C @ B.T = I`, 100% Fisher preservation).
- **`PolynomialMeanEmulator`**: Ridge-regularized degree-2/3 polynomial mean emulator for exact matched Gaussian-likelihood posterior evaluation.
- **`gaussian_posterior_grid_2d(...)`**: Exact 2D gridded Gaussian-likelihood posterior over `(S_8, Omega_m)` prior bounds (zero MCMC error).
- **`CosmologyCovarianceEmulator`** & **`gaussian_posterior_grid_2d_cosmo_cov(...)`**: Smooth, strictly SPD Log-Euclidean covariance emulator `C(theta)` (factorized log-std + matrix-log correlation) and exact 2D gridded cosmology-dependent-covariance Gaussian likelihood (`log|C(theta)| + (d - mu)^T C(theta)^{-1} (d - mu)`).
- **`fit_multiparam_moped_compressor(...)`**: Fits a regularized polynomial mean emulator and residual covariance strictly on training mocks to construct a multi-parameter (cosmology + nuisance) MOPED compressor.
- **`ConditionalMDNEnsemble`**: Ensemble of pure-JAX full-covariance conditional Mixture Density Networks trained with AdamW + cosine decay + early stopping.
- **`ConditionalSplineFlowEnsemble`** & **`MarginalSplineFlow`**: Pure-JAX Rational-Quadratic Neural Spline Flow (RQ-NSF, Durkan et al. 2019) ensembles with interleaved orthogonal rotations, optional exact logit prior-box bijection (`use_logit_prior=True`), latent base-distribution temperature scaling (`temperature=tau`), exact analytical forward log-density, and exact 1-pass inverse sampling for expressive conditional NPE `q_tau(theta | x)` and marginal density `p(x)`.
- **`calibrate_flow_temperature_tarp(...)`**: Strictly validation-only post-hoc latent-temperature calibration scanning `tau` on `(x_val, theta_val)` to minimize joint TARP calibration error subject to an epistemic-width cap (zero test-set peeking).
- **`NeuralSummaryCompressor`**: Lightweight pure-JAX nonlinear MLP summary compressor trained via heteroscedastic Gaussian NLL strictly on training mocks with validation early stopping.
- **`PreUnblindingOODGuard`** & **`compute_roc_metrics(...)`**: Zero-shot automated pre-unblinding OOD / model-misspecification guard combining compressed-space Mahalanobis distance, marginal normalizing-flow `-log p(x)`, posterior-predictive whitened `chi2` + energy-distance checks, and a dedicated first-class `probe_tension` alarm channel (`evaluate_alarms(...)` with validation-calibrated 5% FPR thresholds for `combined_max_z`, `probe_tension`, and `dual_gate_z`).
- **`EuclidDR1BlendPrior`**: Euclid-DR1-calibrated unrecognized-blend multiplicative shear bias prior (`Delta m_blend = -1.235% to -3.954%` across `S1-S4`, anchored strictly to Euclid DR1 Wide North MER/VIS `183.9 deg²` co-shear + `R_sel` calibration, zero Q1) with uncertainty amplitude sampling and per-bin shear response helper.
- **`sbc_rank_test(...)`**, **`tarp_coverage_test(...)`**, & **`posterior_summary_metrics(...)`**: Talts et al. (2018) rank-histogram SBC, Lemos et al. (2023) TARP random-point joint coverage, empirical RMSE, epistemic broadening ratio, and 2D FoM diagnostics.
- **`compare_sbi_vs_gaussian(...)`**: Side-by-side SBI vs matched Gaussian coverage, width ratio, correlation ratio, FoM ratio, and bias diagnostics.
