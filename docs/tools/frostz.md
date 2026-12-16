# `narcissus.redshift.frostz` — Differentiable Template-Fitting Photo-z Forward Model

`narcissus.redshift.frostz` is a pure-JAX implementation of the **`frostz`** (formerly `zsed`) likelihood-based template-fitting photometric redshift forward model. It makes the entire chain **photometry $\to P(z \mid f, m) \to$ tomographic $n(z) \to$ 2D/3D clustering** end-to-end differentiable with respect to fluxes, per-band zero-points, error parameters, template basis corrections, and redshift priors.

## The Six-Equation Forward Model

1. **Corrected template SEDs** on a rest-frame log-wavelength linear hat basis $H(\lambda)$ (`template_spectra`):

   $$T_k(\lambda) = T_{0,k}(\lambda)\,\exp\!\bigl(H(\lambda)\,(a_0 + a_k)\bigr)$$

2. **Redshifted band-averaged fluxes** with Madau (1995) Lyman-series IGM transmission and per-band log zero-points $g_b$ (`template_fluxes`):

   $$\Phi_{z,k,b} = \exp(g_b)\sum_\lambda R_{z,b,\lambda}\,T_{k,\lambda}$$

3. **Effective per-band flux variances** with error scaling $\alpha_b = \exp(\ln\alpha_b)$ and fractional flux floor $s_b = \exp(\ln s_b)$ (`prepare_photometry`):

   $$V_{i,b} = (\alpha_b e_{i,b})^2 + \bigl(s_b \max(f_{i,b}, 0)\bigr)^2$$

4. **Amplitude-marginalized template log-likelihood** integrating over $\mathrm{d}\ln A$ (`log_likelihood_zk`):

   $$\hat{A} = \max\!\left(\frac{\text{num}}{\text{den}},\,\sigma_A\right), \quad \sigma_A = \text{den}^{-1/2}, \quad \ln p(f_i \mid z, k) = -\frac{1}{2}\chi^2(\hat{A}) + \ln\operatorname{clip}\!\left(\frac{\sigma_A}{\hat{A}},\,10^{-5},\,1\right)$$
5. **Redshift and template prior** $\ln\pi(z, k \mid m)$ (`log_prior_zk`):
   - `prior="flat"`: template weights $\operatorname{log\_softmax}(\ln w_k)$, flat in $z$.
   - `prior="learnt"`: colour-group softmax $P(g \mid m)$ and generalized Benítez/BPZ-style $p(z \mid g, m) \propto z^{\alpha_g}\exp(-(z/z_{0,g}(m))^{\beta_g})$.
   - Optional pure **geometric comoving-volume prior** (`GeometricVolumePrior(z_cap=0.10, gamma=2.0)`): $P_{\mathrm{vol}}(z) \propto \min(z / z_{\mathrm{cap}}, 1)^\gamma$, suppressing low-$z$ multimodal shelf and downward plume collapse with zero magnitude or colour dependence.
6. **Posterior $P(z \mid f, m)$, summaries, and tomographic stacking** (`log_posterior_z`, `posterior_summaries`, `tomographic_nz`, `training_loss`):
   - Normalized posterior density $\sum_z p(z \mid f, m)\,w_z = 1$.
   - Differentiable `zmean`, `zstd`, piecewise-linear quantiles (`z025`, `z16`, `z50`, `z84`, `z975`), mode `z_ml`, BPZ-style `odds`, and PIT.
   - Smooth sigmoid tomographic bin assignment (`tomographic_nz(..., temperature=...)`) enabling exact `jax.jacrev` derivatives $\partial n_b(z) / \partial g_b$ and $\partial n_b(z) / \partial f_{i,b}$.

## Tomographic Weights from the Full $p(z)$

A point estimate puts each galaxy in one bin. `tomographic_weights` instead gives galaxy $g$ the weight

$$w_{gb} = \int_{z_b}^{z_{b+1}} p_g(z)\,\mathrm{d}z$$

in bin $b$, the probability that it lies there. It takes posteriors on a redshift grid from any photo-z code, and the bin edges need not fall on the grid. The redshift distribution of bin $b$ is then the stack $\sum_g w_{gb}\,p_g(z)$, and other per-galaxy weights multiply $w_{gb}$.

Bins defined this way share galaxies, so their shot noise is correlated. `shot_noise_matrix` gives the constant that Poisson sampling adds to each clustering spectrum $C_\ell^{ab}$ over a survey of area $\Omega$,

$$N_{ab} = \Omega\,\frac{\sum_g w_{ga} w_{gb}}{\sum_g w_{ga}\,\sum_g w_{gb}},$$

which is diagonal, $1/\bar n_b$, when each galaxy is in one bin.

```python
from narcissus.cosmology import spectra

weights = frostz.tomographic_weights(pz, zg, bin_edges)       # (N, n_bins), from pz of shape (N, n_z)
lenses = spectra.NumberCounts(zg, weights.T @ pz, bias=b)     # n(z) is normalised inside
cls = spectra.angular_cls(cosmo, [lenses], ell, pk, pk_lin_fn=pk_lin)
observed = cls + frostz.shot_noise_matrix(weights, area_sr)[..., None]
```

## Minimal Usage

```python
import jax
import jax.numpy as jnp
from narcissus.redshift import frostz

# Build grid from rest-frame templates and filter transmission curves
grid = frostz.build_grid(wave_um, t0_templates, filters, n_groups=6)
params = frostz.FrostzParams.from_npz("params.npz")
vol = frostz.GeometricVolumePrior(z_cap=0.10, gamma=2.0)

# Batched JIT-compiled catalog inference
res = frostz.evaluate_catalog(
    grid, params, flux, err, ok, ref_mag,
    prior="learnt", volume_prior=vol, batch_size=1024,
)

# Exact Jacobian of tomographic mean-z with respect to band zero-points g
tw = jnp.exp(grid.lntw)
def mean_z_from_zp(g):
    p = frostz.FrostzParams(**{**params.__dict__, "g": g})
    ln_pz = frostz.log_posterior_z(grid, p, flux, err, ok, ref_mag, prior="learnt")
    sm = frostz.posterior_summaries(ln_pz, grid.zg, tw)
    nz_bins, _ = frostz.tomographic_nz(jnp.exp(ln_pz), tw, sm["zmean"], bin_edges, temperature=0.04)
    return jnp.sum(nz_bins * tw[None, :] * grid.zg[None, :], axis=1)

jac_g = jax.jacrev(mean_z_from_zp)(params.g)
```

## Real-Sky Validation (UNIONS + DESI)

Benchmarked on Nibi Slurm (job `30300801`, 4 CPU cores, `JAX 0.11.1`) against standalone PyTorch `frostz` (`p3_deep_akl`, `spec_learnt.parquet`) on **50,000 real UNIONS validation galaxies** (36,040 DESI; $K=1000$ templates, $n_z=188$, 6 bands `u g r i z z2`, 53 log-wavelength knots):

| Check | `narcissus.redshift.frostz` (JAX) | Standalone `frostz` (PyTorch) | Agreement / Note |
|---|---:|---:|---|
| Median $\lvert z_{50,\text{JAX}} - z_{50,\text{Torch}} \rvert$ | — | — | **$7.75 \times 10^{-7}$** (p99 $1.81 \times 10^{-5}$) |
| Median $\lvert z_{\text{mean,JAX}} - z_{\text{mean,Torch}} \rvert$ | — | — | **$5.51 \times 10^{-7}$** (p99 $2.15 \times 10^{-5}$) |
| `k_best` template match | — | — | **99.98%** (49,990 / 50,000) |
| $\sigma_{\text{NMAD}}$ | `0.040431` | `0.040431` | $\Delta = 1.3 \times 10^{-7}$ |
| Outlier fraction ($\lvert \Delta z \rvert / (1+z) > 0.15$) | `14.284%` | `14.284%` | Identical |
| Throughput (50k galaxies, $K=1000$) | `0.886 ms/obj` (1,129 obj/s, 4 CPU) | `0.103 ms/obj` (CUDA) | Pure-JAX XLA (GPU-ready with CUDA `jaxlib`) |
| `jax.jacrev` $\partial\langle z\rangle_b / \partial g_{\text{band}}$ (512 real UNIONS galaxies, 4 tomo bins, `f64`) | `6.92 s` | N/A | Max abs err vs central FD **$1.26 \times 10^{-8}$** (rel $1.83 \times 10^{-8}$); row sums $\approx 0$ (global scale invariance) |
| Geometric volume prior (`z_cap=0.10, gamma=2.0`, 20k flat-prior galaxies) | `0.000%` low-$z$ shelf | `0.025%` (flat) | **-100%** shelf reduction |

Reproduced by Slurm job `30300801` (`pytest -v tests/test_frostz.py` + `bench_frostz_unions.py 50000 1024`).

### Tomographic weights and shot noise

Checked on 48 full-sky mock catalogues of 2 million galaxies, Poisson-sampled from lognormal matter shells (bias 1) with Gaussian photo-z errors of median $0.05(1+z)$ that differ between galaxies, in four bins with edges 0.2, 0.45, 0.65, 0.85 and 1.4:

| Check | Reference | Agreement |
|---|---|---|
| $n_b(z)$ stacked from weighted posteriors | true redshifts with the same weights | $\chi^2 = 172$ for 181 histogram bins; mean redshifts within $2 \times 10^{-5}$ |
| `shot_noise_matrix` | healpy spectra of the same weighted galaxies at random positions | bins with themselves and with neighbours within 0.15% (errors 0.05% to 0.13%); the other pairs, whose noise is at most 3% correlated, within $2\sigma$ |
| Spectra of the clustered galaxies, $8 \le \ell < 288$ | theory for the stacked $n_b(z)$ plus `shot_noise_matrix` | $\chi^2 = 129$ for 120 band powers; $1.9 \times 10^6$ without the off-diagonal noise |

![Tomographic weights](../figures/tomographic_weights.png)

*Left: redshift distribution of each bin from the stacked posteriors (lines) and the true redshifts (circles); shading marks the bins. Middle: correlation of the shot noise between bins, 0.27 to 0.37 for neighbours. Right: cross-spectra between bins measured on the mocks (points) against theory with the shot-noise matrix (solid) and without (dashed).*

Command: `sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=1:00:00 slurm/run.sh python scripts/validate_tomographic_weights.py` (numbers in `results/tomographic_weights.json`).

## Limits

- **Tomographic weights trust the posteriors.** The stacked $n_b(z)$ is right only if each $p_g(z)$ is calibrated and has the sample's redshift distribution as its prior; the mocks have both by design. `shot_noise_matrix` needs neither, but is Poisson: halo exclusion and satellites are `p_shot` of [`spectra.NumberCounts`](spectra.md).

- **Single-template amplitude marginalization:** Matches broadband `frostz` (`zsed_unions` / `frostz_des`) with one amplitude per template and no linear template mixing or low-rank Woodbury mode covariance (SPHEREx 102-channel `L11` low-rank mode covariance is not yet included).
- **Kinks at `flux == 0` and `z == z_cap`:** `prepare_photometry` clamps negative fluxes at `0` for the fractional error floor, and `GeometricVolumePrior` clamps `z / z_cap` at `1`; both are sub-differentiable everywhere and smooth away from the boundary.
- **Hard vs. soft tomographic binning:** `tomographic_nz(..., temperature=None)` uses hard indicator assignment (non-differentiable wrt `z_point`); pass `temperature > 0` for smooth sigmoid membership when taking `jax.jacrev` through bin selection.


