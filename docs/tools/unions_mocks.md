# `unions_mocks` & `surveys.unions_sky`

## What it does

Connects `narcissus`'s pure-JAX spherical lightcone engine (`lognormal`, `lensing`, `sht`, `catalog`) to real UNIONS HEALPix survey-property maps (`HealpixSkyConditions`, implementing `narcissus.contracts.SkyConditions`) to generate fast, systematics-injected UNIONS 3×2pt mocks on the exact UNIONS footprint (`nside=1024`, 5,386 deg²).

- `HealpixSkyConditions.from_unions_maps_npz` loads UNIONS ShapePipe v2.0.0 HEALPix survey-property, star-PSF, and residual maps (`psf_e1/2`, `star_dg1/2`, `psf_q1/2`, `star_m41/42_psf`, `star_dT`, `seeing_fwhm`, `ebv_dust`, `star_density`, `sigma_e1_pix`, `sigma_e2_pix`).
- `HealpixSkyConditions.from_unions_parquet` loads River 1's 49-field sparse HEALPix Parquet survey-property table (`unions_v2_survey_properties_nside1024.parquet`).
- `synthesize_unions_3x2pt_mock` projects correlated lognormal matter shells and Born convergence/shear maps onto the UNIONS footprint with per-pixel shape noise, multi-term spin-2 PSF leakage (`alpha * e_PSF + beta * de_PSF + eta * q_PSF + gamma_m4 * m4_PSF`), optional coherent additive B-mode fields, and biased + magnified + survey-property-modulated lens overdensity maps with photo-$z$ scatter (`LensBinSpec`).

## Checked against

- Unit tests (`tests/test_unions_mirror.py`): `SkyConditions` protocol conformance, query round-trip, photo-$z$ scatter normalization, and exact spin-2 PSF injection recovery.
- UNIONS v2.0.0 1-pt & 2-pt systematics closure (`scripts/validate_unions_systematics_closure.py`, `results/unions_systematics_closure.json`, 20 full `nside=1024` mocks at `3.34 s/mock`):
  - 1-pt joint 16-map $\chi^2$ (`dof=16`): observed `330.3 / 320.0` (`e1 / e2`) $\to$ `63.7 / 80.6` after PSF `(\alpha, \beta_{\rm 1pt})` (closing `star_dg1/2` from `16.7σ/16.2σ` to `<0.6σ`) $\to$ `56.6 / 57.8` after PSF + $M_4$ (`PTE ~ 1–2e-6`). Unclosed residuals remain in `cat_s2n` (`3.0σ`), `star_dT` (`e2 = 3.6σ`), `star_m41_psf` (`+3.4σ` from isotropic `γ_M4` overshoot), plus the PSF lead's 12 Dec Opus 5.5 finding of an unexplained `~5σ` 1-pt `e1` signal in `maglim` + mean-detected-magnitude.
  - 2-pt $\rho/\tau$ PSF added $\xi_+$ budget: $\max |\Delta\xi_+^{\rm PSF}| = 1.45 \times 10^{-7}$ on `12'–83'`.
  - Mock 1-pt scatter vs 200 reference mocks: median ratio `1.057`.

## Limits

- Strictly blind-safe: never computes real-data cosmic-shear auto-spectra ($C_\ell^{EE}, C_\ell^{BB}, \xi_\pm$), and `from_unions_parquet` refuses galaxy-shear columns by default.
- Injecting 2-pt $\tau/\rho$-fitted $\beta = 0.737$ directly onto noisy per-pixel star-averaged `star_dg` maps amplifies star measurement noise (exploding 1-pt $\chi^2$ to `~2.6e4` and producing a flat `~2.9e-12` white-noise floor in both $C_\ell^{EE}$ and $C_\ell^{BB}$); pixel-level injection requires Wiener-filtered PSF-residual maps or $\beta_{\rm 1pt} = 0.0756$.
- Pass `kappa_lenses` explicitly to `synthesize_unions_3x2pt_mock` when lens and source $n(z)$ differ, so lens magnification uses lens-plane convergence rather than falling back to `kappa_sources`.
