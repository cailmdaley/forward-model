# `catalog`: shear at galaxy positions

## What it does

`catalog` puts a simulated lensing field onto a real galaxy catalogue.
`paint_sources` evaluates convergence and shear from their harmonic coefficients exactly at each galaxy's `(ra, dec)`, with no HEALPix pixel and therefore no pixel window, rotates each galaxy's intrinsic ellipticity modulus to a random orientation, and combines the two into an observed ellipticity.
`inject_systematics` then adds PSF leakage and additive bias to those shapes.
Both are pure functions, differentiable with respect to the fields and the systematics parameters, and their output is the input a shear two-point measurement expects.

## Use it

```python
from narcissus.galaxies import catalog

painted = catalog.paint_sources(
    ra, dec, e_mod, weight,                        # real positions (degrees), |e|, weights
    kappa_alm=kappa_alm, shear_alm=shear_alm,      # from lensing: (nalm,) and (2, nalm), or (B, ...) per bin
    tomo_bin=tomo_bin,                             # 0-indexed bin per galaxy, when several bins
    key=key,                                       # random orientations; or rotation_angle= in radians
    reduced_shear=True, composition="seitz_schneider", spin2="IAU",
)
# painted: PaintedCatalog with ra, dec, e1, e2, weight, e1_noise, e2_noise, g1_true, g2_true, kappa_true, tomo_bin

e1_obs, e2_obs, e1_inj, e2_inj = catalog.inject_systematics(
    painted.e1, painted.e2, psf=(e1_psf, e2_psf), alpha=0.02, additive=(c1, c2), tomo_bin=tomo_bin)
```

**Conventions are explicit.** `spin2="IAU"` gives $e_2 = -\gamma_2^{\rm HEALPix}$, the convention of ShapePipe, metadetect, TreeCorr and GalSim; `spin2="HEALPix"` keeps the sign of `healpy`, GLASS and `ducc0`.
`reduced_shear=True` uses $g = \gamma / (1 - \kappa)$ and needs `kappa_alm`; `composition="seitz_schneider"` applies $(\epsilon + g)/(1 + g^* \epsilon)$, `"linear"` applies $\epsilon + g$.

**Paint at the positions you hand over.** The `(ra, dec)` you pass are where the shear is evaluated and where the galaxies end up in the catalogue, so they must be the same point. For a catalogue at observed (lensed) positions, evaluate the field at those observed positions; Born shear there matches ray-traced shear power to $10^{-4}$. Do not paint the shear of a galaxy's true position and then move it to where it is seen (for example with `raytrace.lens_positions`): that raises the shear power by up to 0.6% on large scales and 1–2% at $\ell \approx 1000$–3000, $\Delta\chi^2 \approx 2.6$ for one Stage-IV bin at $z = 1$ and 10–15 at $z = 2$ ([ray-tracing validation](../validation/raytrace.md#which-positions-to-paint-shear-at)). Either paint at the drawn positions and keep them, or move the galaxies first (`raytrace.lens_positions`, or `clustering.lens_galaxies`) and paint at the new positions.

**Systematics.** `inject_systematics` computes $e_{\rm obs} = e + c + \alpha\, e_{\rm PSF} + \beta\, \delta e_{\rm PSF} + \eta\, q_{\rm PSF}$, where the PSF templates are pairs of arrays per galaxy and each coefficient is a scalar, one value per bin, or one per galaxy.

**Large catalogues.** With `tomo_bin`, each bin's fields are evaluated only at that bin's galaxies, one transform call per bin.
Leave `block_size=None`: it is the fastest, and the only differentiable path.
A finite `block_size` streams a bin in row blocks: the Legendre transform and azimuthal FFT run once per field per bin (`sht.prepare_synthesis_points`, on `ducc0.totalconvolve.ConvolverPlan`) and only the interpolation runs per block (`sht.eval_prepared_points`).
It buys little at high `lmax`, where the fixed grid dominates memory: at `lmax = 8192` with $10^8$ galaxies in `float32`, 8M-row blocks take 16.7 s and 11.4 GB against 9.7 s and 12.9 GB in one call; at `lmax = 2048` in `float64`, 16M-row blocks take 11.9 s and 10.3 GB against 6.9 s and 15.3 GB.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Spin-0 and spin-2 fields at all `nside = 128` pixel centres | `hp.alm2map`, `hp.alm2map_spin` | 9.3e-12 relative RMS (`epsilon = 1e-10`), 2.7e-7 (`float32`) | `results/catalog_validation.json` |
| Painted shear at the same points, reduced and linear | `glass.galaxy_shear` | 2.2e-16 RMS | same |
| All columns, 100,000 points, all four `spin2` and shear choices | `sp_validation` `mocks/painted.py` | below 2.2e-16 maximum; shape noise identical | same |
| Chunked against one call, `lmax = 8192`, 24 million galaxies in 8M-row blocks | `block_size=None` | below 1.1e-13 maximum in `float64`, 8.9e-8 in `float32`; one Legendre pass per field | `results/bench_catalog_parity.jsonl` (`scripts/bench_catalog_parity.py`) |
| Gradients with respect to `kappa_alm`, 2 bins | forward against reverse mode; finite differences | 8.7e-14; 2.8e-9 at step $10^{-5}$ | same |
| Pseudo-$C_\ell^{EE}$ of 4 million painted galaxies, $\ell \le 2048$ | input realisation | flat; 1.0021 in $\ell \in [1900, 2048]$ | same |
| Shape-noise level, $\sigma_e = 0.26$ | analytic $N_\ell$ | B-mode within 0.09% of it | same |
| Nearest-pixel lookup on HEALPix maps, for comparison | HEALPix pixel window $w_0(\ell)^2$ | follows it: 0.7067 at `nside = 1024`, 0.9187 at 2048, in $\ell \in [1900, 2048]$ | same |

All with `ducc0 0.42.0`.
At UNIONS scale (`lmax = 8192`, $1.4 \times 10^8$ galaxies in 4 bins, 16 threads), painting reduced shear takes 35.7 s and 20.2 GB in `float32` and 44.8 s and 30.2 GB in `float64` (`results/bench_catalog.jsonl`, figure [`paint_scaling.png`](../figures/paint_scaling.png)).

![Pseudo-Cl of 4 million painted galaxies, off-grid against nearest-pixel lookup](../figures/paint_pseudo_cl_pixel_window.png)

*Measured shear E-mode power of 4 million galaxies over the input. Off-grid painting stays at one up to $\ell = 2048$; nearest-pixel lookup on HEALPix maps falls with the pixel window, by 29% at `nside = 1024` and 8% at `nside = 2048` near the band limit.*

## Limits

- **Positions are fixed.** Gradients flow through the fields, shapes and systematics, not through `(ra, dec)`, and galaxies do not move with lensing (no magnification or position deflection).
- **Intrinsic alignments are an input.** Orientations are uniform and independent unless you pass `intrinsic_shear=(g1, g2)` per galaxy ([`alignments`](alignments.md)), which is added to the shape noise before the lensing shear; positions, and so any source clustering, are whatever catalogue you supply ([`sources`](sources.md) gives the expected signature).
- **Systematics are linear templates.** Multiplicative bias and anything a template cannot express need [the pixel path](images.md).
- **Accuracy is set by `epsilon`**: $10^{-10}$ in `float64`, $10^{-5}$ in `float32` by default.
