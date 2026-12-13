# `redshift`: SOM calibration, 3sDir and weak-lensing modes

## What it does

`redshift` provides survey-agnostic, array-level tools in JAX for photometric-redshift calibration and compression:

1. **Self-organising maps.** Batch training (`train_som`) and hard or soft assignment (`assign_som`, `asinh_distance_sq`, `fuzzy_prob`, `soft_cell_weights`) with either a Euclidean metric or DES's noise-aware `NoiseSOM` asinh flux metric (marginalising or minimising over an overall flux scale). Soft assignment and `fuzzy_prob` are differentiable, so zero-point and selection derivatives flow cleanly through JAX autodiff without finite-difference cell jumps.
2. **Single-SOM direct calibration (KiDS / UNIONS).** Hierarchical clustering of map cells (`group_som_cells`), gold quality selection (`gold_threshold`, `gold_selection`), moment-conserving linear deposition (`deposit_nz`), cell weight ratios (`direct_cell_weights`), and tomographic $n(z)$ (`direct_calibrate`, `direct_nz_from_group_weights`).
3. **Two-SOM calibration and 3sDir (DES SOMPZ / Euclid).** Weighted deep-to-wide transfer matrices (`transfer_matrix`, accepting hard indices or soft probabilities), deep-cell redshift distributions (`deep_cell_nz`, from point redshifts or full per-object $p(z)$), tomographic $n(z)$ with optional bin conditioning (`twosom_nz`, `twosom_calibrate`), theoretical patch sample variance from [`theory`](theory.md) (`sample_variance_lambda`), and three-step Dirichlet sampling (`sample_3sdir`, `sample_3sdir_nz`) that separates large-scale sample variance from phenotype shot noise.
4. **Weak-lensing modes (`WL-modes`).** Likelihood-aware principal components of an $n(z)$ ensemble weighted by an observable's Fisher metric (`fit_nz_modes`, `NzModes`, `fisher_metric`, `observable_metric`), taking directional derivatives exactly with `jax.jvp` instead of finite differences. `cosmic_shear_cls`, `cosmic_shear_metric`, and `gaussian_shear_covariance` provide the cosmic-shear case on top of [`theory`](theory.md).

This module is a playground for UNIONS 3×2pt and forward-modelling tests; it is not for the production cosmic-shear $n(z)$ and does not replace any survey's official redshift calibration.

## Use it

```python
import jax, jax.numpy as jnp
from narcissus import redshift as rz, theory

# 1. Train and assign a SOM (Euclidean or DES noise-aware asinh)
som = rz.train_som(features, (32, 32), metric="euclidean", epochs=60, key=key)
cells, dsq = rz.assign_som(som, wide_features)                             # hard BMUs
probs = rz.assign_som(som, wide_features, soft=True, temperature=0.5)      # differentiable

deep_som = rz.train_som(deep_flux, (64, 64), metric="asinh", errors=deep_err, epochs=25, key=key2)
deep_cells, _ = rz.assign_som(deep_som, deep_flux, errors=deep_err, min_error=0.01)
# Bounded-memory differentiable cell weights (for d n(z) / d delta_ZP)
cw = rz.soft_cell_weights(deep_som, deep_flux, weights, errors=deep_err, use_fuzzy_prob=True)

# 2. Single-SOM direct calibration (KiDS / UNIONS)
groups = rz.group_som_cells(som, n_groups=2000)
direct = rz.direct_calibrate(
    groups[wide_cells], wide_bins, wide_weights, cal_z, groups[cal_cells],
    n_bins=4, n_groups=2000, z_grid=z_grid,
    source_photoz=wide_zb, cal_bins=cal_bins, cal_photoz=cal_zb,
)

# 3. Two-SOM calibration and 3sDir (DES SOMPZ / Euclid)
two = rz.twosom_calibrate(
    wide_cells, wide_bins, pair_deep_cells, pair_wide_cells, deep_cells, deep_z,
    n_deep=4096, n_wide=1024, n_bins=4,
    wide_weights=wide_w, pair_weights=balrog_w, deep_weights=overlap_w,
    deep_wide_bins=cal_wide_bins, z_edges=z_edges,
)
sup = rz.build_superphenotypes(counts_cz, z_mid, n_super=10)
lam_z, sv_z = rz.sample_variance_lambda(cosmo, z_edges, area_deg2=6.0, counts_z=counts_cz.sum(0))
nz_draws = rz.sample_3sdir_nz(
    counts_cz, sup, lam_z, two.p_c_given_b, key3, n_draws=2000, z_edges=z_edges,
)

# 4. Likelihood-aware weak-lensing modes with exact JAX JVP
cls = rz.cosmic_shear_cls(cosmo, z_mid, nz_draws.mean(0), ell, pk_fn=pk_cloe)
cov = rz.gaussian_shear_covariance(cls, ell, f_sky=0.12, n_gal_arcmin2=jnp.full(4, 1.5))
metric = rz.cosmic_shear_metric(cosmo, z_mid, ell, cov, pk_fn=pk_cloe)
modes = rz.fit_nz_modes(z_mid, nz_draws, metric, threshold=0.01)
nz_model = modes.decode(u)      # n(z | u) = mean + sum_k u_k d_k
```

**Conventions.** `transfer_matrix(..., normalize="wide")` returns the column-normalised $p(c | \hat{c})$ of DES SOMPZ; `normalize="none"` keeps raw weighted counts $M_{c,\hat{c}}$ as used by Euclid's two-SOM script. `deposit_nz` conserves both the zeroth and first trapezoid moments on any grid. `sample_3sdir` returns `(n_draws, n_deep, n_z)` joint probabilities; for large deep maps and thousands of draws, use `sample_3sdir_nz`, which streams chunks straight into `(n_draws, n_bins, n_z)` in bounded memory.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Euclidean batch SOM training (15×15, 11 features, 30 epochs, identical initial code) | `sp_validation.nz.calibration.train` | 1.33e-14 max abs code diff; 100% BMU match; 9.55e-14 max distance diff | `results/redshift_validation.json` (job `12203161`) |
| Ward grouping (40 groups), gold threshold, gold mask, cell weights and 4-bin $n(z)$ | `sp_validation.nz.calibration` | 100% group & gold-mask match; $n(z)$ 2.22e-15 max abs; $\langle z \rangle$ 1.11e-16; calibrator weights 0.0 | same |
| `AsinhMetric` distance squared & BMU (16×16 SOM, 500 noisy objects incl. negative flux & S/N 2000) | `sompz_y6` `NoiseSOM.AsinhMetric` | 1.28e-14 max rel diff (2.98e-8 abs at $d^2 \sim 10^6$); 100% BMU match | same |
| `fuzzy_prob` (marginalised and `max_scale=True`) | `sompz_y6` `NoiseSOM.fuzzyProb` | 5.37e-13 max rel diff (7.70e-13 abs); 3.77e-13 max abs (`max_scale`) | same |
| Transfer matrix $p(c|\hat{c})$ and 4-bin two-SOM $n(z)$ | `sompz_y6` `calculate_pcchat` & histogram algebra | 1.73e-17 max abs ($p(c|\hat{c})$); 7.77e-16 max abs ($n(z)$) | same |
| Zero-point derivatives $\partial\langle z\rangle / \partial\delta_{\rm ZP}$ (4 bands) | Central finite differences ($h = 10^{-6}$ mag) | 1.54e-9 (soft Euclidean), 5.40e-10 (soft asinh), 7.14e-10 (`fuzzy_prob`) max rel diff | same |
| 4-bin multi-band mock recovery (8-band deep 16×16, 4-band wide 8×8, brightness-dependent shear weight) | Mock truth catalogue | Weighted + bin-conditioned 2-SOM: $\Delta\langle z\rangle = (+1.8, -3.5, +4.0, -1.0)\times 10^{-3}$; 1-SOM: $(+4.7, -4.8, +1.8, +1.0)\times 10^{-3}$; unweighted 2-SOM biases by $+0.013$ to $+0.029$ | same |
| Empirical patch sample variance on a 16-shell `narcissus.lognormal` lightcone (`nside = 128` averaged to `16`, 13.43 deg²) | `sample_variance_lambda` (`narcissus.theory`) | Median empirical / theory ratio 0.9903 across 16 shells ($z \in [0.1, 1.7]$) | same |
| 3sDir moments (20,000 draws, $\lambda_z = 1$ and $\lambda_z \in [1.4, 44.0]$) | Exact closed-form 3sDir mean & variance | $\langle f_z \rangle$ max abs err $1.9\times 10^{-5}$ (shot) / $9.6\times 10^{-5}$ (SV); $\sigma(f_z)$ max rel err 1.22% / 0.91%; conditional $\mathrm{Var}(f_{c|z})$ ratio SV/shot 0.9991 while $\mathrm{Var}(f_z)$ inflates 12.0× | same |
| `cosmic_shear_cls` (4 bins, $\ell \in [30, 1500]$) | CAMB `mead2020` (`source_type="lensing"`) | 0.054% median, 0.70% max rel diff with `cloelib` `mead2020` (4.9% median, 7.5% max with built-in Halofit) | same |
| WL-modes (`fisher_metric` and `cosmic_shear_metric` with exact `jax.jvp`) | `sp_validation.nz.modes` | `fisher_metric` 3.78e-15 max rel eigenvalue diff; `cosmic_shear_metric` 3.54e-10 vs FD ($h=10^{-4}$), 3.11e-4 vs default FD ($h=0.1$); min mode cosine 1.0000 across all 4 kept modes | same |

![Validation of two-SOM recovery, 3sDir variance separation, WL-mode compression and zero-point derivatives](../figures/redshift_validation.png)

*Top left: 4-bin mock recovery, showing weighted + bin-conditioned two-SOM tracking truth within $0.004$ in $\langle z \rangle$ while dropping transfer and overlap weights shifts every bin high by $0.013$–$0.029$. Top right: empirical 3sDir scatter over 20,000 draws against closed-form analytic curves for pure shot noise ($\lambda_z = 1$) and sample variance ($\lambda_z > 1$). Bottom left: discarded expected $\Delta\chi^2$ fraction under cosmic shear, matching `sp_validation`. Bottom right: zero-point response $\partial\langle z\rangle / \partial\delta_{\rm ZP}$ from JAX autodiff against central finite differences — soft asinh and `fuzzy_prob` marginalise over overall brightness and therefore respond to colour (positive for blue bands, negative for red).*

```bash
sbatch --account=<account> --cpus-per-task=16 --mem=24G --time=00:30:00 \
       slurm/run.sh python -u scripts/validate_redshift.py
```

### CPU scaling

Measured on 16 CPU cores (Narval `nc10316` / `nc11018`, `float32`, jobs `12205134` and `12207407`, `results/redshift_bench.json`):

| Workload | $N = 10^5$ | $N = 10^6$ | $N = 10^7$ | $N = 10^8$ | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Euclidean 32×32 (11 features, hard BMU) | — | 0.64 s | 5.56 s | 51.1 s | 1.49 GB |
| Euclidean 101×101 (11 features, hard BMU) | — | 5.55 s | 53.6 s | 538.3 s | 2.07 GB |
| Gaussian `fuzzy_prob` 32×32 (4 bands, 60 scales, soft) | — | 101.3 s | 788.9 s | — | 2.07 GB |
| `AsinhMetric` 32×32 (4 bands, 60 scales, hard BMU) | 24.4 s | 236.7 s | — | — | 2.07 GB |

Streaming keeps peak memory flat around 1.5–2.1 GB up to $10^8$ objects. Euclidean 101×101 assignment on $10^8$ galaxies takes 2.39 core-h; exact 60-scale `AsinhMetric` sustains 4,225 objects/s on 16 cores ($\sim 105$ core-h for $10^8$ galaxies, linearly scalable across Slurm tasks or accelerated on a GPU). Generating 10,000 tomographic `3sDir` realisations on a 64×64 deep SOM × 40 $z$ bins × 4 tomographic bins via `sample_3sdir_nz` (`batch_size=200`) takes 391.4 s (25.5 draws/s) in 1.57 GB RSS.

![CPU wall time and sustained throughput for SOM assignment from 1e5 to 1e8 objects](../figures/redshift_scaling.png)

*Left: CPU wall time in `float32` on 16 cores scales linearly with catalogue size $N$. Right: sustained throughput stays flat across decades of $N$ (1.96M obj/s for Euclidean 32×32, 186k obj/s for Euclidean 101×101, 12.7k obj/s for 60-scale Gaussian `fuzzy_prob`, and 4.2k obj/s for 60-scale `AsinhMetric`).*

```bash
sbatch --account=<account> --cpus-per-task=16 --mem=24G --time=00:50:00 \
       slurm/run.sh python -u scripts/bench_redshift.py --fuzzy-max 10000000 --asinh-max 1000000
```

## Limits

- **Not a survey pipeline.** Functions take plain arrays and do not read survey catalogues, run forced photometry, or apply survey-specific quality flags.
- **Hard assignment has zero gradient.** Use `assign_som(..., soft=True)`, `fuzzy_prob`, or `soft_cell_weights` when differentiating with respect to zero points or selection; the softmax `temperature` sets the bias–variance trade-off between smooth gradients and sharp cell boundaries.
- **Scale-marginalised flux weights matter.** Because `AsinhMetric` marginalises over overall brightness, any brightness-dependent shear or detection weight varies *within* a deep SOM cell: pass `deep_weights` and `deep_wide_bins` into `twosom_calibrate` (matching DES's `overlap_weighted_pzc` and bin conditioning) or bin means can bias by $0.01$–$0.03$.
- **3sDir neglects redshift bin-to-bin correlations.** As in Sánchez et al. (2020), the Dirichlet draws treat distinct redshift bins as uncorrelated beyond $\sum f = 1$, which understates coherent large-scale structure below $\Delta z \approx 0.05$.
- **Cosmic shear uses the Limber approximation.** `cosmic_shear_cls` is accurate to $< 1\%$ against CAMB for $\ell \ge 30$ with `cloelib`, and omits non-Limber low-$\ell$ corrections, magnification, and source clustering.
- **CPU cost of `AsinhMetric` at $10^8$ objects.** Evaluating 60 flux scales across 1,024 cells requires $\sim 105$ core-h on CPU for $10^8$ galaxies; coarsening `ln_scale_step` or running on GPU cuts this by an order of magnitude or more.
