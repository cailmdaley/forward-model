# `frostz`: differentiable template-fitting photometric redshifts

`narcissus.redshift.frostz` is a JAX implementation of the `frostz` template-fitting photometric-redshift model: it fits redshifted galaxy templates to a galaxy's fluxes, marginalising over each template's amplitude, and combines the likelihood with a redshift and template prior into a posterior $p(z)$.
The whole chain from photometry through $p(z)$ to tomographic $n(z)$ is differentiable with respect to fluxes, per-band zero-points, flux-error parameters, template corrections and the prior.
`tomographic_weights` assigns each galaxy to bins by the probability mass of its $p(z)$, from any photo-z code, and `shot_noise_matrix` gives the correlated shot noise that such overlapping bins add to clustering spectra.

## Usage

```python
import jax
from narcissus.redshift import frostz

grid = frostz.build_grid(wave_um, t0_templates, filters, n_groups=6)
params = frostz.FrostzParams.from_npz("params.npz")
res = frostz.evaluate_catalog(grid, params, flux, err, ok, ref_mag,
                              prior="learnt", batch_size=1024)       # p(z) and summaries

weights = frostz.tomographic_weights(pz, zg, bin_edges)               # (N, n_bins)
noise = frostz.shot_noise_matrix(weights, area_sr)                    # add to C_ell^{ab}

jac = jax.jacrev(mean_z_from_zero_points)(params.g)   # any function of params.g built from the calls above
```

`prior="learnt"` uses a magnitude-dependent prior in the style of BPZ; `prior="flat"` uses template weights alone, and `GeometricVolumePrior` suppresses spurious low-redshift solutions.
`tomographic_nz(..., temperature=...)` assigns bins with a smooth sigmoid so that gradients pass through bin selection; the [API reference](../api/redshift.md) gives the full model.

## Validation

Against the standalone PyTorch `frostz` on 50,000 real UNIONS galaxies (36,040 with DESI redshifts; 1,000 templates, 6 bands):

| Check | Agreement |
|---|---|
| Median $\lvert \Delta z_{50} \rvert$ | $7.75 \times 10^{-7}$ (p99 $1.81 \times 10^{-5}$) |
| Best-fitting template | identical for 99.98% of galaxies |
| $\sigma_{\text{NMAD}}$ and outlier fraction | 0.040431 and 14.284% in both |
| `jax.jacrev` of bin mean redshifts with respect to zero-points, 512 galaxies | within $1.26 \times 10^{-8}$ of central finite differences |

On 48 full-sky lognormal mocks of 2 million galaxies with Gaussian photo-z errors, the $n_b(z)$ stacked from weighted posteriors matches the true redshifts ($\chi^2 = 172$ for 181 histogram bins), and the clustered spectra match theory with `shot_noise_matrix` ($\chi^2 = 129$ for 120 band powers; $1.9 \times 10^6$ without the off-diagonal noise).
Numbers from `tests/test_frostz.py`, `bench_frostz_unions.py` and `scripts/validate_tomographic_weights.py`.

![Tomographic weights](../figures/tomographic_weights.png)

*Stacked posteriors reproduce each bin's true $n(z)$ (left), the shot-noise correlation between neighbouring bins is 0.27 to 0.37 (middle), and the measured cross-spectra need the off-diagonal noise term (right).*

## Limits

- Speed: 0.886 ms per galaxy on 4 CPU cores, against 0.103 ms for the PyTorch code on a GPU.
- One amplitude per template, with no linear template mixing; the low-rank mode covariance used for SPHEREx is not included.
- Stacked $n_b(z)$ is right only if each $p(z)$ is calibrated and carries the sample's redshift distribution as its prior; `shot_noise_matrix` is Poisson only.
- Hard bin assignment (`temperature=None`) is not differentiable with respect to the point estimate.
