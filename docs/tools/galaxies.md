# `galaxies`: clustered galaxy positions and redshifts

## What it does

`galaxies` draws discrete galaxy catalogues tracing the matter shells of a `narcissus` lightcone.
Given HEALPix matter overdensity shells $\delta_s(\hat n)$, radial shell windows $W_s(z)$, a target redshift distribution $n(z)$, a galaxy bias model $b(z)$ and a surface density $\bar n$, `sample_galaxies` restricts $n(z)$ to each shell ($n_s(z) = W_s(z)\,n(z)$), Poisson-samples galaxy counts per pixel from the biased density, places each galaxy uniformly in solid angle inside its HEALPix pixel using the exact equal-area projection, and draws true redshifts from $n_s(z)$ by exact piecewise-linear CDF inversion.

Optionally, passing Born convergence shells $\kappa_s(\hat n)$ from [`lensing`](lensing.md) and a magnification slope $\alpha(z)$ applies lensing magnification of the number counts, multiplying the expected pixel density by $\max(1 + 2(\alpha - 1)\kappa_s, 0)$ (where $2(\alpha - 1) = 5s - 2$).
`sample_positions_from_delta` runs the single-shell position draw, and `sample_uniform_randoms` draws unclustered random catalogues on the same visibility mask for clustering estimators.
Every draw is deterministic given an explicit JAX PRNG key.

## Use it

```python
import jax
from narcissus import galaxies, lensing, lognormal, sht, theory

# deltas: (S, npix) matter shells from lognormal; kappa: (S, npix) from lensing.born_convergence
cat = galaxies.sample_galaxies(
    deltas, shells, z_grid, nz,
    ngal=0.05,                                      # total expected density in arcmin^-2
    key=jax.random.key(0),
    bias=lambda z: 1.0 + 0.8 * z,                   # scalar, callable b(z), or length-S array
    bias_model="loglinear",                         # "linear" or "loglinear"
    kappa_shells=kappa,                             # optional (S, npix) convergence maps
    mag_alpha=2.0,                                  # optional alpha(z); C_mag = 2*(alpha - 1)
    visibility=mask,                                # optional (npix,) or (S, npix) in [0, 1]
)
# cat: GalaxyCatalog with ra, dec (degrees), z, shell, shell_counts

ra_r, dec_r, z_r = galaxies.sample_uniform_randoms(
    ngal=0.5, key=jax.random.key(1), visibility=mask, z_nz=z_grid, nz=nz
)
```

**Bias models.** `bias_model="linear"` sets $\delta_g = b\,\delta$ (matching `glass.linear_bias`, clipped at $\delta_g \ge -1$); `bias_model="loglinear"` sets $1 + \delta_g = (1 + \delta)^b$ (matching `glass.loglinear_bias`, strictly positive wherever $\delta > -1$).
When `bias` is callable, its effective value in shell $s$ is the $n_s(z)$-weighted average over that shell (`effective_bias`).

**Magnification.** The expected pixel count is $\bar n_{s,\rm pix}\,\max(1 + \delta_{g,s}, 0)\,\max(1 + 2(\alpha_s - 1)\kappa_s, 0)\,\text{vis}_p$, so magnification scales the local galaxy density rather than adding galaxies into empty voids. Set $\alpha = 1$ (or omit `kappa_shells`) for no magnification.

**3×2pt lens and source catalogues.** Pass the sampled `(cat.ra, cat.dec)` directly into [`catalog.paint_sources`](catalog.md) to attach off-grid lensing shear to clustered source positions, or into [`redshift_clustering`](redshift_clustering.md) to measure galaxy clustering and clustering redshifts.

## Checked against

Validated head-to-head against GLASS (`glass.positions_from_delta`, `glass.restrict`, `glass.redshifts_from_nz`) and input theory over 20 correlated lognormal skies (`nside = 256`, `lmax = 512`, 6 triangular shells to $z = 1.5$, evolving linear bias $b(z) = 1 + 0.8 z$, $\bar n = 0.015\ \text{arcmin}^{-2}$ per shell, $\approx 2.23\times 10^6$ galaxies per shell per sky; Slurm job `12203343`, `results/galaxies_validation.json`):

| What | Reference | Agreement | Source |
|---|---|---|---|
| Shell auto-spectra $C_\ell^{gg}$ (shot-noise subtracted, $\ell \in [20, 400]$, 6 shells) | Input theory $b_s^2 C_\ell^{\delta_s\delta_s}$ | `0.9987` to `1.0041` ($\pm 0.0019$–$0.0029$) | `results/galaxies_validation.json` |
| Same 6 shell auto-spectra | `glass.positions_from_delta` (same skies) | `1.0017` to `1.0095` ($\pm 0.0019$–$0.0038$) | same |
| Adjacent-shell cross-spectra $C_\ell^{g_s g_{s+1}}$ ($\ell \in [20, 400]$, 5 pairs) | Input theory $b_s b_{s+1} C_\ell^{\delta_s\delta_{s+1}}$ | `0.9913` to `1.0073` ($\pm 0.0084$–$0.0108$) | same |
| Same 5 adjacent cross-spectra | `glass.positions_from_delta` | `0.9844` to `1.0167` ($\pm 0.0066$–$0.0137$) | same |
| Sub-pixel power at `nside = 512` (shell 2, $\ell \in [20, 400]$) | `glass.positions_from_delta` | `1.0039 ± 0.0042` | same |
| Magnification cross-spectrum (shell 0 $\times$ shell 4, $\alpha_{\rm bg} = 2.8$, $\ell \in [20, 300]$) | Born convergence theory $b_{\rm fg}(b_{\rm bg} C_\ell^{\delta\delta} + 2(\alpha_{\rm bg}-1)C_\ell^{\delta\kappa})$ | `1.010 ± 0.024` | same |
| Sampled $n(z)$ ($5.94\times 10^6$ galaxies across 6 shells) | Exact target $n(z)$; `glass.redshifts_from_nz` | mean `0.64661` vs `0.64663`; $p_{\rm KS} = 0.86$ (exact), `0.88` (GLASS) | same |
| Sub-pixel HEALPix projection (`nside = 32`) | `ducc0` `ang2pix` round-trip | 0 mismatches across 49,152 points | `tests/test_galaxies.py` |
| `restrict_nz` and `effective_bias` | `glass.restrict`, `glass.effective_bias` | `< 1e-12` relative | `tests/test_galaxies.py` |

Sampling all 6 shells ($\approx 1.34\times 10^7$ galaxies per sky) takes `2.19 s/sky` in `narcissus.galaxies` against `1.95 s/sky` in GLASS on 8 CPUs.

![Shell auto-spectra, magnification cross-spectrum, and redshift distribution against theory and GLASS](../figures/galaxies_validation.png)

*Left: shot-noise-subtracted auto-spectra of three shells over input theory $b_s^2 C_\ell^{\delta_s\delta_s}$, tracking GLASS to sampling error. Centre: cross-spectrum between a foreground shell ($z = 0.15$) and a magnified background shell ($z = 0.92$, $\alpha_{\rm bg} = 2.8$) against Born convergence theory. Right: sampled redshift histogram of $5.94\times 10^6$ galaxies against GLASS and the exact target distribution.*

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=24G --time=00:25:00 slurm/run.sh python scripts/validate_galaxies.py
```

## Limits

- **Not differentiable.** Discrete Poisson counts and galaxy positions have dynamic shapes and zero pathwise gradients.
- **Pixel-scale resolution.** Positions are drawn uniformly inside each HEALPix pixel of the input matter map, which smooths the continuous point field by the HEALPix pixel window $w_{\rm pix}(\ell)$ on scales below the pixel size (matching GLASS). Choose `nside` fine enough to resolve the smallest angular scale of interest.
- **Linear magnification response.** Counts scale by $\max(1 + 2(\alpha - 1)\kappa, 0)$ without lensing position deflection $\delta\vec\theta = \nabla\psi$ or shear-induced ellipticity selection.
- **No redshift-space distortions or halo-occupation physics.** Bias is local in the shell matter overdensity (`linear` or `loglinear`); nonlinear scale-dependent bias and small-scale Finger-of-God effects are not modelled. Note that `loglinear` bias on high-variance lognormal shells with $b \gtrsim 2$ raises the mean density by $\exp(\tfrac{1}{2}b(b-1)\sigma_g^2)$ and produces extreme high-count spikes in rare peaks; prefer `linear` bias (or `remove_monopole=True`) when matching linear theory $b^2 C_\ell^{\delta\delta}$ at high bias.
