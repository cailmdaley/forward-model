# `sources`: the shear a source sample measures

A shear catalogue averages the shapes of the galaxies in it, so the shear field of a tomographic bin is not exactly the Born shear projected over its redshift distribution.
`narcissus.galaxies.sources` builds, on maps, the number-weighted mean shape of each bin with four second-order effects that matter at the percent level on small scales: reduced shear $g = \gamma/(1-\kappa)$, magnification bias of the sources, source clustering (sources sit where the matter is, and that weight correlates with the shear from the matter in front), and multiplicative shear bias $m$ that varies with the local density of blending objects.
The result is the expectation of a catalogue drawn with [`clustering`](clustering.md) and lensed per galaxy, without Poisson noise; it is map algebra on any grid, differentiable with respect to every input.

## Usage

```python
from narcissus.fields import alignments
from narcissus.galaxies import sources

p = alignments.shell_nz_weights(shells, z, nz)  # (B, S) fraction of each bin's sources per shell

e_bar = sources.source_shear_maps(
    kappa, gamma, p,                  # per-shell convergence and shear maps
    reduced_shear=True,
    delta_shells=delta, bias=1.0,     # source clustering
    mag_alpha=2.0,                    # slope of the cumulative number counts
    shear_bias=m0 + m1 * x,           # x: overdensity of the objects that blend
)                                     # (B, 2, ntheta, nphi), HEALPix spin-2 convention
```

Each effect is switched on by its argument; the intrinsic-alignment shear of [`alignments`](alignments.md) can be added.
Products of fields carry power above the band limit of their factors, so synthesise the inputs on a grid at least 1.5 times oversampled (`sht.gl_shape(lmax, oversample=1.5)`) before analysing at `lmax`.

## Validation

Numbers from `scripts/validate_sources.py`, on 10 paired lognormal mocks (65 shells to $z = 3$, $\ell \le 768$, source bins at $z = 0.4, 0.75, 1.1$), each compared with itself with the effect switched off.

- **Exactness:** each effect alone and all together match a direct NumPy evaluation to $10^{-12}$ relative; gradients match finite differences to $10^{-6}$.
- **Reduced shear** raises $C_\ell^{EE}$ by 0.21%–0.23% at $\ell \approx 665$.
- **Source clustering** ($b = 1$) lowers $C_\ell^{EE}$ by 2.3% in the lowest bin and creates B modes at 0.12% of E there.
- **Magnification bias** ($\alpha = 2$) changes $C_\ell^{EE}$ by less than 0.05% in a per-pixel map, but moves pair-count $\xi_+$ at 37 arcmin by 0.04%–0.05%, because a per-pixel average divides out a common change in counts and a pair count does not.
- **Density-dependent shear bias** ($m = -0.1\,x$) lowers $C_\ell^{EE}$ by 0.11% to 0.14%; a zero-mean $m$ matters far less than a constant one, which changes the spectrum by $2 m_0$.
- **Mode coupling:** with $m = -0.5\,x$, the B/E ratio agrees with the mode-coupling prediction of [`selection.expected_cls`](selection.md) within 0.9% of its value.

These are signatures of `narcissus` mocks, not predictions for the real sky: their size depends on the bispectrum of convergence and density, which lognormal fields get only approximately.

![Change of the shear spectrum and correlation function from reduced shear, magnification bias, source clustering and density-dependent shear bias](../figures/sources_validation.png)
*Source clustering dominates the lowest bin; magnification bias appears in $\xi_+$ only when pairs are weighted by source number.*

## Limits

- The output is the mean shape per pixel; shape noise and Poisson sampling come from a catalogue ([`clustering`](clustering.md), [`catalog`](catalog.md)).
- The density slope of the shear bias is an input, from image simulations or injections such as [`response`](response.md).
- Sources are weighted by the density of their own shell, so line-of-sight clustering inside a shell is absent.
- Magnification is linear in $\kappa$ and bias is linear, clipped at $1 + b\delta \geq 0$.
- Shear is Born; post-Born terms are not included ([`lensing`](lensing.md)).
