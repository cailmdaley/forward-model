# `frostz`: differentiable template-fitting photometric redshifts

`narcissus.redshift.frostz` implements the `frostz` template-fitting photometric-redshift model in JAX.
It fits redshifted galaxy templates to a galaxy's fluxes, marginalizing over each template's amplitude, and combines the likelihood with a redshift and template prior into a posterior $p(z)$.
You can differentiate the whole chain, from photometry through $p(z)$ to tomographic $n(z)$, with respect to fluxes, per-band zero-points, flux-error parameters, template corrections, and the prior.
`tomographic_weights` assigns each galaxy to bins by the probability mass of its $p(z)$, and accepts $p(z)$ from any photo-z code.
`shot_noise_matrix` returns the correlated shot noise that such overlapping bins add to clustering spectra.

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

With `prior="learnt"`, `frostz` uses a magnitude-dependent prior in the style of BPZ (Bayesian Photometric Redshifts); with `prior="flat"`, it uses template weights alone.
`GeometricVolumePrior` suppresses spurious low-redshift solutions.
`tomographic_nz(..., temperature=...)` assigns bins with a smooth sigmoid, so that you can differentiate through bin selection.
The [API reference](../api/redshift.md) describes the full model.

## Validation

We compared against the standalone PyTorch `frostz` on 50,000 real UNIONS galaxies (36,040 with DESI redshifts; 1,000 templates, 6 bands):

| Check | Agreement |
|---|---|
| Median $\lvert \Delta z_{50} \rvert$ | $7.75 \times 10^{-7}$ (p99 $1.81 \times 10^{-5}$) |
| Best-fitting template | identical for 99.98% of galaxies |
| $\sigma_{\text{NMAD}}$ and outlier fraction | 0.040431 and 14.284% in both |
| `jax.jacrev` of bin mean redshifts with respect to zero-points, 512 galaxies | within $1.26 \times 10^{-8}$ of central finite differences |

On 48 full-sky lognormal mocks of 2 million galaxies with Gaussian photo-z errors, the $n_b(z)$ stacked from weighted posteriors matches the true redshifts ($\chi^2 = 172$ for 181 histogram bins).
With `shot_noise_matrix`, the clustered spectra match theory ($\chi^2 = 129$ for 120 band powers; $1.9 \times 10^6$ without the off-diagonal noise).
We computed the numbers with `tests/test_frostz.py`, `bench_frostz_unions.py`, and `validation/validate_tomographic_weights.py`.

![Tomographic weights](../figures/tomographic_weights.png)

*Stacked posteriors reproduce each bin's true $n(z)$ (left), the shot-noise correlation between neighboring bins is 0.27 to 0.37 (middle), and the measured cross-spectra need the off-diagonal noise term (right).*

## Limitations

- Speed: 0.886 ms per galaxy on 4 CPU cores, against 0.103 ms for the PyTorch code on a GPU.
- One amplitude per template, with no linear template mixing; `frostz` doesn't include the low-rank mode covariance used for SPHEREx.
- Stacked $n_b(z)$ is right only if each $p(z)$ is calibrated and uses the sample's redshift distribution as its prior.
- `shot_noise_matrix` models Poisson noise only.
- Hard bin assignment (`temperature=None`) isn't differentiable with respect to the point estimate.
