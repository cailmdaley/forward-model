# `sources`: the shear a source sample measures

## What it does

A shear catalogue averages the shapes of the galaxies in it, so the shear field of a tomographic bin is not simply the Born shear projected over its redshift distribution, $\gamma_b = \sum_s p_{bs}\gamma_s$ (with $p_{bs}$ the fraction of bin $b$'s sources in shell $s$).
Three second-order effects enter every cosmic-shear and galaxy-galaxy-lensing analysis at the percent level on small scales, and a fourth comes from the shape measurement:

- **reduced shear**: shapes respond to $g = \gamma/(1-\kappa)$, not to $\gamma$;
- **magnification bias of the sources**: lensing changes the number of galaxies that pass the flux and size cuts by $\mu^{\alpha-1} \approx 1 + 2(\alpha-1)\kappa$, with $\alpha$ the slope of the cumulative number counts;
- **source clustering**: sources sit where the matter is, so the average over a bin is weighted by $1 + b\,\delta$, and that weight is correlated with the shear from the matter in front;
- **multiplicative shear bias that follows the density**: blending makes measured shapes respond to shear by a factor $1 + m$, and $m$ changes from place to place with the density of objects that blend.

`source_shear_maps` forms the number-weighted mean shape of each bin in every pixel,
$\bar e_b = \sum_s n_{bs} (1 + m_{bs}) e_s / \sum_s n_{bs}$ with $n_{bs} = p_{bs}\max(1 + b_s\delta_s, 0)\max(1 + 2(\alpha_b - 1)\kappa_s, 0)$ and $e_s = g_s + \gamma^I_s$, each effect switchable, and optionally with the intrinsic-alignment shear $\gamma^I_s$ of [`alignments`](alignments.md).
It is the expectation of a catalogue drawn with [`clustering.sample_galaxies`](clustering.md) (same bias and slope) and lensed per galaxy, where magnification acts on fluxes and sizes and the flux cut produces the bias; on maps it has no Poisson noise, which is what the two-point signatures below need.
It is map algebra on any grid and differentiable with respect to every input.

On lognormal mocks (65 shells to $z = 3$, $\ell \le 768$, three Gaussian source bins at $z = 0.4, 0.75, 1.1$), in a per-pixel mean shear map at $\ell \approx 665$: reduced shear raises $C_\ell^{EE}$ by 0.21%–0.23%; source clustering with $b = 1$ lowers it by 2.3% in the lowest bin, 0.28% and 0.08% in the others, and makes B modes at 0.12% of E in the lowest bin; magnification bias with $\alpha = 2$ changes it by less than 0.05%.
A shear bias $m = -0.1\,x$, with $x$ the projected overdensity of all the sources, lowers it by 0.11% to 0.14% and makes B modes below 0.004% of E.
A bias proportional to a zero-mean density thus changes the spectrum by about 1% of its slope, where a constant bias $m_0$ changes it by $2 m_0$: what matters most for two-point statistics is the mean bias, and the density dependence belongs in a separate term with zero mean.
Which estimator measures the field matters: a per-pixel average divides out a common change in source counts, a pair-count estimator does not, so magnification bias moves $\xi_+$ at 37 arcmin by 0.04%–0.05% when pairs are weighted by the counts and by less than 0.005% in a per-pixel map.

## Use it

```python
import jax.numpy as jnp
from narcissus.fields import alignments, lensing, sht
from narcissus.galaxies import sources

# kappa_alm: (S, nalm) convergence of sources on each shell plane, from the Born weight matrix
w_shell = lensing.born_weights(chi, z_eff, w_lens, chi, h_over_h0, omega_m)      # (S, S)
kappa_alm = w_shell @ delta_alm
kappa = jnp.stack([sht.alm2map_gl(a, lmax, ntheta=nt, nphi=nphi) for a in kappa_alm])
gamma = jnp.stack([sht.alm2map_gl(lensing.kappa_alm_to_shear_alm(a), lmax, spin=2, ntheta=nt, nphi=nphi)
                   for a in kappa_alm])
p = alignments.shell_nz_weights(shells, z, nz)                                   # (B, S)

e_bar = sources.source_shear_maps(
    kappa, gamma, p,
    reduced_shear=True,                    # g = gamma / (1 - kappa)
    delta_shells=delta, bias=1.0,          # source clustering
    mag_alpha=2.0,                         # magnification bias, alpha per bin or per bin and shell
    shear_bias=m0 + m1 * x,                # multiplicative bias; x: overdensity map of the objects that blend
)                                          # (B, 2, ntheta, nphi), HEALPix spin-2 convention
```

Pass `kappa_shells` from `lensing.born_lensing(..., return_shells=True)` when the shells are maps already.
Products of fields carry power above the band limit of their factors, so synthesise the factors on a grid at least 1.5 times oversampled (`sht.gl_shape(lmax, oversample=1.5)`) before analysing the result at `lmax`.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Each effect alone and all together, on 50 random pixels | direct NumPy evaluation of the weighted mean | $10^{-12}$ relative | `tests/test_sources.py` |
| Gradient with respect to the bias and to the slope of the shear bias | central finite differences | $10^{-6}$ relative | same |
| Two-point signatures, 10 lognormal mocks, paired with the plain projected shear | itself with the effect switched off (no external code models them on a lightcone) | the numbers above; E-mode changes resolved to $\le 0.01\%$ above $\ell = 100$ | `results/sources_validation.json` |
| E and B spectra with $m = -0.5\,x$, $x$ a projected overdensity independent of the shear (rms 0.064), 40 Gaussian shear maps, nine bands in $10 \le \ell < 384$ | mode coupling by the map $1 + m$ ([`selection.expected_cls`](selection.md)) | $C^{BB}/C^{EE}$ rises from 0.009% to 0.047% and agrees within 0.9% of its value, the largest deviation being 2.6σ; the E-mode change (up to 0.05%) agrees within 1.6σ | same |
| Pair-count $\xi_+$, $\theta$ = 30–300 arcmin | TreeCorr 5.1.4 on HEALPix `nside = 256` pixel centres, weighted by the source number or uniform | changes below 0.6% at all separations, noisy above 100 arcmin | same |

The size of each signature depends on the bispectrum of the convergence and the density, which lognormal fields get only approximately; these are the signatures of `narcissus` mocks, not predictions for the real sky.

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=64G --time=01:00:00 slurm/run.sh python scripts/validate_sources.py
```

![Change of the shear spectrum and correlation function from reduced shear, magnification bias, source clustering and density-dependent shear bias](../figures/sources_validation.png)

*Top: change of the E-mode spectrum of a per-pixel mean shear map (solid) and B over E (dotted) for each effect, three source bins, 10 paired lognormal mocks. Source clustering dominates the lowest bin. Bottom: the same effects in $\xi_+$ measured by TreeCorr, with pairs weighted by the source number (solid, the usual catalogue estimator) or the per-pixel mean (dashed); magnification bias appears only in the former.*

## Limits

- **Expectation, not a catalogue.** The output is the mean shape per pixel; shape noise and Poisson sampling of the sources come from a catalogue ([`clustering`](clustering.md), [`catalog`](catalog.md)).
- **The shear bias is an input.** Its slope with density comes from image simulations or injections, for example [`response_split`](response.md) in bins of density. Crowding also removes sources and adds shape noise; those act through the source counts ([`selection`](selection.md), [`transfer`](transfer.md)).
- **Thin-shell source clustering.** Sources are weighted by the density of their own shell, so clustering along the line of sight inside a shell is absent; the weight is only correlated with the shear through shells in front.
- **Linear in $\kappa$ for magnification** and linear bias clipped at $1 + b\delta \geq 0$; no size or flux response (that is the catalogue's job, through the fluxes and sizes of the sources).
- **Born shear.** Lens-lens coupling and other post-Born terms are not included ([`lensing`](lensing.md)).
