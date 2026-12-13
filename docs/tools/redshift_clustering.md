# `redshift_clustering`: clustering redshifts and marginalised $n(z)$ likelihood

## What it does

`redshift_clustering` measures cross-correlations between an unknown photometric sample and a spectroscopic reference sample in narrow true-redshift slices at fixed physical scales, and evaluates a pure-JAX, differentiable likelihood for parametrised $n(z)$ models following DES Y6 (d'Assignies et al. 2025, arXiv:2510.23565).
It is built as an experimentation tool for the UNIONS 3×2pt analysis and end-to-end lightcone mocks; it is not a replacement for official production cosmic-shear redshift calibrations.

- **`measure_clustering_redshifts`** runs TreeCorr `NNCorrelation` across redshift slices `[z_edges[i], z_edges[i+1]]` at fixed comoving (`"cMpc"`, `"cMpc/h"`), physical (`"pMpc"`), or angular (`"arcmin"`, `"deg"`) scales, supporting both Landy-Szalay (`"LS"`) and Davis-Peebles (`"DP"`) estimators and both bin-integrated (`weight_mode="bin"`, DES Y6) and pair-weighted (`weight_mode="pair"`, Schmidt et al. 2013 / `yet_another_wizz`) angular weighting. It computes the reference auto-correlation $w_{rr}(z_i)$, propagates both $w_{ur}$ and $w_{rr}$ through exact delete-one-patch jackknife resampling to obtain `nz_bias = w_ur / sqrt(w_rr * dz * w_mm)` and its covariance.
- **`matter_correlation_kernel`** and **`build_wz_operators`** precompute the dark-matter correlation kernel $w_{mm}(z)$ from [`theory.nonlinear_matter_power`](theory.md) (optionally matched to a mock's `lmax` and HEALPix pixel window) and the linear projection matrices (`R_mat`, `M_r_to_u`, `M_u_to_r`, `M_kk`) for clustering and lensing magnification.
- **`wz_log_likelihood_nz`**, **`fit_nz_shift_stretch`**, and **`fit_nz_modes`** evaluate the marginalised log-likelihood $\ln P(\text{data} \mid n_u)$ for shift-and-stretch (`shift_stretch_nz`) or basis-mode (`mode_amplitude_nz`) parametrisations, marginalising over smooth unknown-sample bias evolution (`"powerlaw"`, `"poly"`, or DES Y6 `"exp_poly"`) and source lensing magnification $C_{{\rm mag},u} = 2(\alpha_u - 1)$ (with analytic Schur complement over linear amplitudes and adaptive Gauss-Hermite quadrature over nonlinear bias slopes), plus optional reference magnification $C_{{\rm mag},r}(z)$.

## Use it

```python
import numpy as np
from narcissus import redshift_clustering as wz, theory

cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, sigma_8=0.811, A_s=None)
z_edges = np.linspace(0.10, 1.30, 25)
z_grid = np.linspace(0.0, 1.50, 301)

# 1. Measure w_ur, w_rr, and jackknife covariance with TreeCorr
meas = wz.measure_clustering_redshifts(
    ra_u, dec_u, ra_r, dec_r, z_r, ra_rand, dec_rand, z_edges,
    cosmo=cosmo, scale_range=(1.5, 5.0), scale_unit="cMpc",
    n_rad_bins=10, estimator="DP", weight_mode="bin", r_power=-1.0,
    n_patch=64, bin_slop=0.01, num_threads=8,
)

# 2. Precompute forward clustering & magnification operators
ops = wz.build_wz_operators(
    cosmo, z_edges, z_grid, scale_range=(1.5, 5.0), scale_unit="cMpc",
    n_rad_bins=10, weight_mode="bin", r_power=-1.0,
)

# 3. Shift-and-stretch fit marginalising over b_u(z) and source magnification
fit = wz.fit_nz_shift_stretch(
    meas, ops, nz_fid,
    bias_model="powerlaw", alpha_prior=(1.0, 1.0),
    include_magnification=True, c_mag_u_prior=(0.0, 4.0),
    diagonal_cov=True,
)
# fit.z_mean_post, fit.z_mean_std, fit.dz_mean, fit.ln_stretch_mean, fit.nz_map

# 4. Or basis-mode amplitudes (e.g. WL-modes / PCA) with exact JAX gradients
mfit = wz.fit_nz_modes(
    meas, ops, nz_mean, modes,
    bias_model="powerlaw", alpha_prior=(1.0, 1.0),
    include_magnification=True, diagonal_cov=True,
)
```

**Covariance handling.** Pass `diagonal_cov=True` when fitting narrow ($\Delta z \approx 0.05$) slices whose jackknife covariance has many slices relative to the patch count (matching DES Y6 / UNIONS practice). When `diagonal_cov=False`, `hartlap=True` (default) scales the inverse jackknife covariance by $(N_{\rm patch} - N_z - 2) / (N_{\rm patch} - 1)$ and raises if $N_{\rm patch} \le N_z + 2$.

**Differentiable likelihood.** `wz_log_likelihood_nz(nz_u, data, cov, ops, ...)` is pure JAX and supports `jax.grad` / `jax.vmap` with respect to `nz_u` (and therefore any upstream $n(z)$ parameters).

## Checked against

### 1. Pair counter and jackknife parity against `yet_another_wizz`

Checked head-to-head against `jlvdb/yet_another_wizz` (v3.1.2) on identical catalogues and 24 shared spatial patches over a $2500\ \text{deg}^2$ cap (`nside = 256`, `lmax = 512`, 10 slices $z \in [0.2, 1.2]$, $71{,}532$ reference and $72{,}123$ unknown galaxies, `2–8 pMpc`, 25 log radial bins, $r^{-1}$ pair-weighting; Slurm job `12203650`, `results/redshift_clustering_yaw.json`). Note that `yet_another_wizz`'s `"Mpc/h"` scale label divides by `astropy.cosmology.comoving_distance(z)` in Mpc rather than $\text{Mpc}/h$, so parity is checked in physical Mpc (`"pMpc"` vs `unit="Mpc"`).

| Quantity | Estimator / `bin_slop` | Agreement vs `yet_another_wizz` | Source |
|---|---|---|---|
| $w_{ur}(z)$ | LS, `bin_slop = 0` | max `0.0139σ` (`rms = 3.27e-5`) | `results/redshift_clustering_yaw.json` |
| $\sigma(w_{ur})$ (24-patch JK) | LS, `bin_slop = 0` | `0.21%` rel RMS | same |
| $w_{rr}(z)$ | LS, `bin_slop = 0` | max `0.0147σ` (max rel `0.40%`) | same |
| $\sigma(w_{rr})$ (24-patch JK) | LS, `bin_slop = 0` | `0.16%` rel RMS | same |
| $w_{ur} / (\Delta z \sqrt{w_{rr}})$ | LS, `bin_slop = 0` | max `0.0156σ`, JK err `0.25%` rel RMS | same |
| $w_{ur}(z)$, $w_{rr}(z)$ | LS, `bin_slop = 0.01` | max `0.0145σ`, `0.0147σ` | same |
| $w_{ur}(z)$ | DP, `bin_slop = 0` | max `0.0123σ`, JK err `0.25%` rel RMS | same |
| Linear & power-law marginal log-likelihoods and JAX gradients | Closed-form MVN, 2001-pt Riemann integral, finite differences | `< 1e-11` (MVN), `< 1e-7` (quadrature), `< 1e-4` rel (grad) | `tests/test_redshift_clustering.py` (`12208234`) |

![Cross-correlation, reference auto-correlation, and bias-corrected estimate against yet_another_wizz](../figures/redshift_clustering_yaw.png)

*Head-to-head comparison of `measure_clustering_redshifts` (TreeCorr, `weight_mode="pair"`, `bin_slop=0`) against `yet_another_wizz` on identical catalogues and 24 shared spatial patches across 10 redshift slices ($2$–$8\ \text{pMpc}$).*

### 2. Twelve-sky UNIONS-footprint mock closure test and systematic ablations

Twelve independent $4800\ \text{deg}^2$ skies (`nside = 1024`, `lmax = 2048`, 28 tophat shells $\Delta z = 0.05$ over $z \in [0.05, 1.45]$, Born convergence $\kappa_s$, 24 reference slices $z \in [0.10, 1.30]$ with $b_r(z) = 1.2 + 0.7 z$ and $\bar n_r = 0.020\ \text{arcmin}^{-2}$, 4 skewed DES/UNIONS-like source bins with $\bar n_u = 0.012\ \text{arcmin}^{-2}$/bin, $b_u(z) = b_0 ((1+z)/(1+\bar z))^{\alpha_{\rm true}}$ with $\alpha_{\rm true} = 1$, source magnification $\alpha_u = (0.7, 1.4, 2.0, 2.4)$, 64 jackknife patches; Slurm jobs `12208222`–`12208233`, merged in `12211489`, `results/redshift_clustering_closure.json`). Entries show mean $\langle z \rangle_{\rm rec} - \langle z \rangle_{\rm true} \pm \text{SE}$ over 12 skies, with $r = \text{mock scatter} / \text{mean posterior std}$ where noted.

| Configuration | Bin 1 ($\bar z = 0.328$) | Bin 2 ($\bar z = 0.556$) | Bin 3 ($\bar z = 0.804$) | Bin 4 ($\bar z = 1.026$) |
|---|---|---|---|---|
| Shift-stretch, 1.5–5 cMpc (diag JK, full marg.) | `+0.0062 ± 0.0033` ($r = 0.82$) | `-0.0009 ± 0.0034` ($r = 0.59$) | `-0.0007 ± 0.0083` ($r = 1.29$) | `+0.0052 ± 0.0060` ($r = 0.74$) |
| Shift-stretch, 1.5–5 cMpc (full 64-patch cov + Hartlap) | `+0.0051 ± 0.0029` ($r = 0.69$) | `-0.0004 ± 0.0057` ($r = 0.92$) | `-0.0022 ± 0.0098` ($r = 1.40$) | `+0.0020 ± 0.0078` ($r = 0.87$) |
| Shift-stretch, 1.5–5 cMpc (full 64-patch cov, no Hartlap) | `+0.0054 ± 0.0030` ($r = 0.80$) | `-0.0007 ± 0.0059` ($r = 1.07$) | `-0.0028 ± 0.0100` ($r = 1.67$) | `+0.0025 ± 0.0086` ($r = 1.14$) |
| Mode amplitudes, 1.5–5 cMpc (diag JK, full marg.) | `+0.0040 ± 0.0019` ($r = 0.58$) | `-0.0045 ± 0.0033` ($r = 0.72$) | `-0.0033 ± 0.0060` ($r = 1.08$) | `+0.0136 ± 0.0055` ($r = 0.72$) |
| Shift-stretch, 5–15 cMpc (UNIONS scales, full marg.) | `+0.0035 ± 0.0033` ($r = 0.70$) | `+0.0013 ± 0.0047` ($r = 0.82$) | `-0.0093 ± 0.0072` ($r = 1.09$) | `-0.0025 ± 0.0044` ($r = 0.68$) |
| Mag ON mock, mag ignored (1.5–5 cMpc) | `+0.0059 ± 0.0034` | `-0.0007 ± 0.0036` | `-0.0023 ± 0.0085` | `-0.0034 ± 0.0067` |
| Mag ON mock, mag ignored (5–15 cMpc) | `+0.0034 ± 0.0033` | `+0.0023 ± 0.0046` | `-0.0117 ± 0.0074` | `-0.0089 ± 0.0046` |
| UNIONS recipe ($\alpha = 1 \pm 1$, no mag, 1–99% $\pm 0.15$), 1.5–5 cMpc | `+0.0056 ± 0.0033` | `-0.0015 ± 0.0035` | `-0.0027 ± 0.0080` | `-0.0040 ± 0.0062` |
| Same, omitting $w_{mm}(z)$ (raw $w_{ur}/\sqrt{\Delta z\,w_{rr}}$) | `+0.0044 ± 0.0032` | `-0.0079 ± 0.0034` | `-0.0114 ± 0.0077` | `-0.0138 ± 0.0064` |
| Same, linear $P(k)$ $w_{mm}(z)$ instead of Halofit | `+0.0072 ± 0.0033` | `-0.0036 ± 0.0034` | `-0.0064 ± 0.0079` | `-0.0078 ± 0.0063` |
| Continuous Halofit $w_{mm}$ (ignoring `nside=1024` pixwin) | `+0.0095 ± 0.0033` | `-0.0017 ± 0.0034` | `-0.0042 ± 0.0081` | `+0.0011 ± 0.0061` |
| Mag OFF mock, full marg. (1.5–5 cMpc) | `+0.0009 ± 0.0022` | `-0.0020 ± 0.0042` | `-0.0074 ± 0.0073` | `-0.0039 ± 0.0056` |

**Bias evolution ablation** (12 skies, 1.5–5 cMpc, magnification OFF to isolate $b_u(z) \propto (1+z)^{\alpha_{\rm true}}$):

| $\alpha_{\rm true}$ | Bin 2 fixed $\alpha=0$ | Bin 2 UNIONS $\alpha=1\pm 1$ | Bin 2 marg $\alpha=0\pm 2.5$ | Bin 3 fixed $\alpha=0$ | Bin 3 UNIONS $\alpha=1\pm 1$ | Bin 3 marg $\alpha=0\pm 2.5$ |
|---|---|---|---|---|---|---|
| `-0.5` | `-0.0104 ± 0.0042` | `-0.0206 ± 0.0040` | `-0.0093 ± 0.0043` | `-0.0013 ± 0.0055` | `-0.0147 ± 0.0053` | `-0.0032 ± 0.0055` |
| `0.0` | `-0.0051 ± 0.0050` | `-0.0166 ± 0.0047` | `-0.0035 ± 0.0061` | `-0.0036 ± 0.0021` | `-0.0156 ± 0.0017` | `-0.0024 ± 0.0017` |
| `1.0` | `+0.0101 ± 0.0047` | `-0.0011 ± 0.0043` | `+0.0106 ± 0.0051` | `+0.0073 ± 0.0075` | `-0.0065 ± 0.0064` | `+0.0031 ± 0.0068` |
| `2.0` | `+0.0327 ± 0.0066` | `+0.0194 ± 0.0059` | `+0.0320 ± 0.0072` | `+0.0320 ± 0.0051` | `+0.0174 ± 0.0042` | `+0.0297 ± 0.0044` |

**ELG reference magnification and combined flat-bias + source-magnification ablations** (12 skies, 1.5–5 cMpc):

| Ablation | Bin 2 $\Delta\langle z \rangle$ | Bin 3 $\Delta\langle z \rangle$ |
|---|---|---|
| ELG ref mag ($\alpha_r = 2.2$ for $z > 0.8$), unmodelled (UNIONS recipe) | `+0.0013 ± 0.0028` | `+0.0013 ± 0.0059` |
| ELG ref mag, marginalised with known $C_{{\rm mag},r}(z)$ | `+0.0003 ± 0.0027` | `-0.0024 ± 0.0061` |
| Flat source bias ($\alpha_{\rm true} = 0$) + source mag ON: full marg. ($\alpha = 0\pm 2.5$ + mag) | `+0.0065 ± 0.0045` | `+0.0025 ± 0.0042` |
| Same, UNIONS recipe ($\alpha = 1 \pm 1$, no mag, with $w_{mm}$) | `-0.0088 ± 0.0041` | `-0.0119 ± 0.0045` |
| Same, UNIONS recipe omitting $w_{mm}(z)$ (raw $w_{ur}/\sqrt{\Delta z\,w_{rr}}$) | `-0.0148 ± 0.0038` | `-0.0203 ± 0.0045` |

![12-sky WZ closure and error-bar calibration across four tomographic bins](../figures/wz_closure_bins.png)

*Left: recovered minus true $\langle z \rangle$ across 12 skies for shift-and-stretch (`1.5–5` and `5–15 cMpc`) and mode amplitudes (`1.5–5 cMpc`) with bias and magnification marginalised. Right: mock-to-mock scatter against mean jackknife posterior standard deviation (64 patches, diagonal JK covariance).*

![Dependence of recovered mean redshift on bias evolution, magnification, and scale cuts / w_mm](../figures/wz_systematics_ablations.png)

*Left: $\Delta\langle z \rangle$ in Bin 3 versus true source bias slope $\alpha_{\rm true}$ under fixed $\alpha = 0$, the UNIONS prior $\alpha = 1 \pm 1$, and a wide $\alpha = 0 \pm 2.5$ marginalisation. Centre: source magnification ON versus OFF, modelled versus ignored. Right: scale cuts, UNIONS clustering-alone recipe, and $w_{mm}(z)$ mis-specification against the DES Y6 low-reading band (`-0.082` to `-0.035`).*

### 3. Diagnosis of the DES Y6 clustering-alone low reading (`-0.035` to `-0.082`)

Running UNIONS's shift-and-stretch clustering-alone recipe (`alpha = 1 ± 1`, shift $\sigma = 0.1$, ln-stretch $\sigma = 0.2$, `1–99% ± 0.15` window, no magnification) on DES Y6 source bins 2–3 read low by `-0.035 ± 0.048` and `-0.075 ± 0.018` with DESI (and `-0.082 ± 0.012`, `-0.079 ± 0.011` on `1.5–5 Mpc`), whereas DES's own SOMPZ+WZ shifted those bins up by `+0.013` and `+0.007`. Our mocks give a quantitative split of what causes a negative bias and how large each piece is:

1. **Bias-evolution prior mismatch ($\approx -0.012$ to $-0.021$).** Because $b_u(z) \propto (1+z)^\alpha$ tilts a unimodal $n(z)$ nearly collinearly with a mean shift ($\Delta\langle z \rangle \approx -(\alpha_{\rm prior} - \alpha_{\rm true})\,\sigma_z^2 / (1 + \bar z) \approx -0.013\,(\alpha_{\rm prior} - \alpha_{\rm true})$), imposing $\alpha = 1 \pm 1$ on bins whose true source bias is flat or weakly declining ($\alpha_{\rm true} \in [-0.5, 0]$) pulls $\langle z \rangle$ down by `-0.015` to `-0.021` (e.g. Bin 3 at $\alpha_{\rm true} = 0$: `-0.0156 ± 0.0017`). Widening the $\alpha$ prior to `0 ± 2.5` does not break the degeneracy — it centers the bias on the prior mean and doubles the honest posterior width (`0.021 -> 0.036`).
2. **Omitting $w_{mm}(z)$ ($\approx -0.006$ to $-0.010$).** Raw $w_{ur}/\sqrt{\Delta z\,w_{rr}}$ retains $\sqrt{w_{mm}(z)}$, which falls with redshift (steepest on nonlinear `1.5–5 cMpc` scales). Omitting $w_{mm}(z)$ pulls every bin negative (`-0.0064`, `-0.0087`, `-0.0098` in Bins 2–4); using linear $P(k)$ for $w_{mm}$ accounts for roughly half of that (`-0.0021` to `-0.0038`).
3. **Unmodelled source magnification ($\approx -0.002$ to $-0.009$).** Positive source magnification ($\alpha_u > 1$) adds a positive $g_r \times \kappa_u$ signal at $z_r < z_u$, pulling $\langle z \rangle$ down monotonically with $\alpha_u$ and redshift (`-0.0016` in Bin 3 at $\alpha_u = 2.0$, `-0.0086` in Bin 4 at $\alpha_u = 2.4$ on `1.5–5 cMpc`). By contrast, positive ELG reference magnification ($\alpha_r = 2.2$ for $z > 0.8$) adds foreground-source $\times$ background-ELG signal above bins 2–3 and pushes $\langle z \rangle$ slightly **up** (`+0.003` to `+0.004`), so it does not explain a downward shift.
4. **What our mocks reproduce — and what they do not.** Together, flat source bias ($\alpha_{\rm true} = 0$), unmodelled source magnification, and omitted $w_{mm}(z)$ produce **`-0.0148 ± 0.0038`** (Bin 2) and **`-0.0203 ± 0.0045`** (Bin 3) — reaching **`-0.025` to `-0.032`** for $\alpha_{\rm true} = -0.5$. That matches the sign and size of the UNIONS-vs-SOM offset (`0.023–0.035`), **but falls short of the full `-0.075` to `-0.082`** seen on DES Y6 with DESI at `1.5–5 Mpc`. Reaching `-0.06` to `-0.08` requires effects outside linear-bias lognormal mocks with matched templates: either (a) inverting a rank-stressed sample jackknife covariance without diagonalisation or Hartlap correction (which in a 32-patch, 24-slice test biased Bin 4 by `-0.065 ± 0.013` and inflated `scatter/post_std` to `2.4–7.7`, vanishing completely with `diagonal_cov=True` or 64-patch Hartlap), or (b) real-data systematics absent here — nonlinear scale-dependent 1-halo galaxy bias on `1.5–5 cMpc`, SOM template shape mismatch, or reference-sample transition effects across the DESI LRG→ELG boundary at $z \approx 0.8$.

```bash
# Part A: head-to-head parity against yet_another_wizz
sbatch --account=<account> --cpus-per-task=8 --mem=24G --time=00:15:00 slurm/run.sh \
  python scripts/validate_redshift_clustering.py --part yaw --threads 8

# Part B: 12-sky UNIONS-footprint closure test (supports --sky-start/--sky-end/--merge-chunks)
sbatch --account=<account> --cpus-per-task=16 --mem=28G --time=00:35:00 slurm/run.sh \
  python scripts/validate_redshift_clustering.py --part closure --n-skies 12 --threads 16
```

## Limits

- **Pair counting is not differentiable.** TreeCorr runs on discrete catalogues; only the forward operators and `wz_log_likelihood_nz` / `fit_nz_*` are pure JAX and differentiable.
- **Limber & linear-bias forward model.** `matter_correlation_kernel` and `build_wz_operators` use Limber projection and scale-independent linear bias $b_u(z)$, $b_r(z)$ on top of nonlinear Halofit $P(k, z)$. Scale-dependent nonlinear bias (1-halo / HOD), redshift-space distortions, and finite-slice boundary cross-correlations between adjacent shells are not modelled.
- **Shift–bias degeneracy for clustering alone.** For a unimodal $n(z)$, a smooth power-law bias tilt $(1+z)^\alpha$ is nearly degenerate with a mean redshift shift $\Delta z$; clustering redshifts alone cannot determine $\Delta\langle z \rangle$ better than the prior on unknown-sample bias evolution without an independent anchor (such as SOMPZ or multi-probe calibration).
- **Jackknife covariance conditioning.** Inverting a full $N_z \times N_z$ sample jackknife covariance requires $N_{\rm patch} \gg N_z$ (and Hartlap correction); when $N_{\rm patch}$ is modest, use `diagonal_cov=True`.
- **Scope.** Built for UNIONS 3×2pt exploratory work and `narcissus` forward-model closure tests, not for official production cosmic-shear $n(z)$ calibration.
