# `skymaps`: survey-property maps, foregrounds, footprints and a synthetic survey

`narcissus.survey.skymaps` builds the sky-level conditions that modulate what an imaging survey detects, as HEALPix maps: depth, seeing, exposure count and dust extinction, the footprint and its bright-star holes, and random points inside it.
Survey-property maps come from per-CCD exposure tables: each CCD polygon is rasterised once at a fine resolution, and every map is a weighted sum over the resulting (CCD, pixel, covered fraction) table, written in JAX and differentiable with respect to the per-CCD quantities.
Foreground templates include SFD dust reddening, band extinction coefficients by the Schlafly & Finkbeiner (2011, SF11) recipe and Gaia stellar density; a synthetic dithered survey with weather lets every downstream tool, including [`selection`](selection.md), run without survey data.

## Usage

```python
import jax
from narcissus.survey import skymaps
from narcissus.survey.surveys.legacy_surveys import read_legacy_ccds

cols, ra, dec = read_legacy_ccds("ccds-annotated-90prime-dr9.fits.gz", band="r")
cov = skymaps.ccd_coverage(ra, dec, nside=1024, nside_render=32768)
maps = skymaps.property_maps(cov, cols, psf_beta=4.0)       # fracarea, nexp, psfdepth_mag, psf_fwhm, ...
depth = skymaps.to_healpix(cov.pixels, maps["psfdepth_mag"], 1024)

camera = skymaps.camera_grid(9, 4, naxis1=2048, naxis2=4612, pixel_scale=0.187, gap=(13.0, 80.0))
ra0, dec0, _ = skymaps.dither_pointings((150.0, 160.0), (20.0, 26.0), field=camera.size, n_pass=3)
survey = skymaps.observe(ra0, dec0, camera, key=jax.random.key(0), band="r", exptime=200.0, zeropoint=26.2)

r_band = skymaps.extinction_coefficient(wavelength, throughput, sed=sed)   # A_r / E(B-V)_SFD
```

Depth is the Legacy Surveys `psfdepth`: the inverse variance of PSF-weighted point-source flux, using a Gaussian or Moffat (`psf_beta`) noise-equivalent area.
`ccd_coverage_by_region` streams a large survey one 54 deg² region at a time; `bright_star_mask`, `in_pixels` and `uniform_randoms` handle footprints and randoms.
`survey.surveys.site_metadata` builds UNIONS exposure tables from public CADC metadata, which carry exposure counts, times and air mass but not per-exposure image quality or depth.
External templates (SFD, CSFD, Planck dust, HI4PI, Gaia counts) are downloaded by the user; the [API reference](../api/survey.md) lists the readers.

## Validation

Numbers from `scripts/validate_skymaps.py` and `scripts/bench_skymaps.py`.

- **Depth maps** from the DESI DR9 north CCD tables at nside 256, as a per-position median, match DESI `pixweight` `PSFDEPTH` to −0.0008 / +0.0003 / −0.0022 mag median in g / r / z, with 16th–84th percentile scatter ±0.011 / ±0.013 / ±0.009 mag.
- **Per-CCD depth** with a Moffat PSF ($\beta$ = 3.9 / 4.1 / 3.7) matches Legacy Surveys PSFEx `psfdepth` to −0.07 to +0.06 mag.
- **Extinction coefficients** reproduce SF11 Table 6 over 15 SDSS, DECam and Pan-STARRS bands to +0.08% mean, 0.59% rms, and the Legacy Surveys DR9 DECam g, r, z values (3.214, 2.165, 1.211) as 3.214, 2.166, 1.211.
- **SFD and Gaia:** `sfd_ebv` matches `dustmaps` to $6\times10^{-8}$ relative; Gaia DR2 stellar density with the DESI cut is identical to `pixweight` `STARDENS` in 98.7% of pixels.
- **Against `decasu`** (the DES and Rubin survey-property code), on the same 990 BASS r-band CCDs at nside 32768, the maps are identical on all 21.5 million pixels, in 19 s on one core against 1,970 s for `decasu` with eight processes.
  For the whole band (66,741 CCDs, nside 4096), streamed by region, `narcissus` takes 171 s and 1.2 GB on one core against 1,681 s and 0.32 GB per process for `decasu` on eight.

![Validation](../figures/skymaps_validation.png)
*A Moffat PSF removes the 0.2 mag depth offset of a Gaussian; depth maps agree with DESI `pixweight` to 0.01 mag; extinction coefficients agree with SF11 and Legacy Surveys DR9 to about a per cent.*

## Limits

- Depth needs a PSF model: from a FWHM alone a Gaussian overstates point-source depth by 0.2 mag; pass `psf_beta` or a measured PSF norm. Galaxy depth is not built.
- `property_maps` reports the area mean of inverse variance; DESI reports the median over positions, which differs by ±0.04 mag at nside 256.
- CCDs are convex polygons with great-circle edges; there are no per-exposure masks (bad columns, streaks, bleed trails) or per-amplifier geometry, which `decasu` has.
- Stellar density must use Gaia DR2 to match DESI; the DESI point-source cut removes 5% more stars in DR3.
- From public metadata, UNIONS u coverage reaches 76% of DR6 tiles (98% in r), and seeing and depth maps cannot be made.
- `ccd_coverage` holds the whole table in memory (6.6 GB for 66,741 CCDs at nside 4096); use `ccd_coverage_by_region` for large surveys.
- The weather model is simple (no moon, season or scheduler), and there is no zodiacal-light template.
- Geometry, masks, randoms, readers and `observe` are not differentiable.
