# `catalog`: shear at galaxy positions

`narcissus.galaxies.catalog` puts a simulated lensing field onto a real galaxy catalogue.
`paint_sources` evaluates convergence and shear from their harmonic coefficients exactly at each galaxy's `(ra, dec)`, with no HEALPix pixel and therefore no pixel window, rotates each galaxy's intrinsic ellipticity to a random orientation, and combines the two into an observed ellipticity.
`inject_systematics` then adds PSF leakage and additive bias.
Both are pure functions, differentiable with respect to the fields and the systematics parameters.

## Usage

```python
from narcissus.galaxies import catalog

painted = catalog.paint_sources(
    ra, dec, e_mod, weight,                     # positions (deg), |e|, weights
    kappa_alm=kappa_alm, shear_alm=shear_alm,   # one bin, or (B, ...) per bin
    tomo_bin=tomo_bin, key=key,
    reduced_shear=True, composition="seitz_schneider", spin2="IAU",
)
e1_obs, e2_obs, e1_inj, e2_inj = catalog.inject_systematics(
    painted.e1, painted.e2, psf=(e1_psf, e2_psf), alpha=0.02,
    additive=(c1, c2), tomo_bin=tomo_bin)
```

`spin2="IAU"` follows ShapePipe, metadetect, TreeCorr and GalSim ($e_2 = -\gamma_2^{\rm HEALPix}$); `spin2="HEALPix"` follows `healpy`, GLASS and `ducc0`.
`composition` chooses the exact $(\epsilon + g)/(1 + g^* \epsilon)$ or the linear $\epsilon + g$.
Shear is evaluated at the positions you pass, and those are the positions in the output: for a catalogue at observed positions, paint there, and do not paint at true positions and then move the galaxies, which raises shear power by 1–2% at $\ell \approx 1000$–3000 (see the [Born versus ray-tracing study](../studies/born-vs-raytrace.md)).

## Validation

Numbers from `results/catalog_validation.json`, with `ducc0 0.42.0`.

| Check | Reference | Agreement |
|---|---|---|
| Spin-0 and spin-2 fields at `nside = 128` pixel centres | `hp.alm2map`, `hp.alm2map_spin` | 9.3e-12 relative RMS (`float64`), 2.7e-7 (`float32`) |
| Painted shear, reduced and linear | `glass.galaxy_shear` | 2.2e-16 RMS |
| All columns, 100,000 points, all `spin2` and shear choices | `sp_validation` mocks | below 2.2e-16; shape noise identical |
| Pseudo-$C_\ell^{EE}$ of 4 million painted galaxies, $\ell \le 2048$ | input realisation | flat; 1.0021 in $\ell \in [1900, 2048]$ |
| Gradients with respect to `kappa_alm` | finite differences | 2.8e-9 at step $10^{-5}$ |

At UNIONS scale (`lmax = 8192`, $1.4 \times 10^8$ galaxies in 4 bins, 16 threads), painting reduced shear takes 35.7 s and 20.2 GB in `float32`.

![Pseudo-Cl of 4 million painted galaxies, off-grid against nearest-pixel lookup](../figures/paint_pseudo_cl_pixel_window.png)
*Off-grid painting keeps the input power to $\ell = 2048$; nearest-pixel lookup on HEALPix maps loses it with the pixel window.*

## Limits

- Gradients flow through fields, shapes and systematics, not through `(ra, dec)`; galaxies are not moved or magnified by lensing.
- Orientations are uniform and independent unless you pass `intrinsic_shear` per galaxy ([`alignments`](alignments.md)); source clustering is whatever catalogue you supply ([`sources`](sources.md) gives its expected signature).
- Systematics are linear templates; multiplicative bias and anything a template cannot express need the [image path](images.md).
- Accuracy is set by `epsilon`: $10^{-10}$ in `float64`, $10^{-5}$ in `float32` by default.
