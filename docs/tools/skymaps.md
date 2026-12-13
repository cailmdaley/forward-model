# `skymaps`: survey-property maps, foregrounds, footprints and a synthetic survey

## What it does

`skymaps` builds the sky-level conditions that modulate what an imaging survey detects, as HEALPix maps the catalogue-level tools can read: how deep, with what seeing and through how much dust each part of the sky was observed, where the footprint and its bright-star holes are, and random points inside it.

**Survey-property maps from exposures.** Every CCD of every exposure is a polygon on the sky. `ccd_coverage` rasterises each polygon once, at a fine resolution `nside_render`, and records for every pixel of the output map (at a coarser `nside`) which CCDs cover it and what fraction $a_{ip}$ of pixel $p$ each CCD $i$ covers; it also records the fraction $f_p$ covered by at least one CCD. A fine pixel belongs to a CCD when its centre lies inside the polygon, the rule of `decasu` and HealSparse. The rasterisation is kept as runs of consecutive NEST pixel indices and never expanded, so its cost grows with the CCD's perimeter, not its area, and `nside_render` can be $2^{15}$ or finer while the map is at 4096.

Every property map is then a weighted sum over that table, written in JAX and differentiable with respect to the per-CCD quantities (but not the CCD geometry):

- the mean over the covered area of a per-position sum, $\sum_i a_{ip} v_i / f_p$ (`coverage_sum`): exposure count, total exposure time, depth;
- a weighted mean $\sum_i a_{ip} w_i v_i / \sum_i a_{ip} w_i$ (`coverage_mean`): seeing, airmass, sky brightness;
- the extremes over the CCDs touching the pixel (`coverage_min`, `coverage_max`).

**Depth** is defined as the inverse variance of the optimally (PSF-) weighted flux of a point source, summed over exposures: on CCD $i$ with per-pixel noise $\sigma_i$ (nanomaggies), $\mathrm{ivar}_i = 1 / (\sigma_i^2\,\mathrm{NEA}_i)$, where the noise-equivalent area $\mathrm{NEA} = 1/\!\int\!\mathrm{PSF}^2$ in pixels is $\pi\,\mathrm{FWHM}^2 / (2\ln 2)$ for a Gaussian PSF and $\pi\,\mathrm{FWHM}^2 (2\beta-1) / [4 (2^{1/\beta}-1)(\beta-1)^2]$ for a Moffat PSF of index $\beta$ (`flux_ivar`). The $n\sigma$ limiting magnitude is $m = 22.5 - 2.5\log_{10}(n/\sqrt{\mathrm{ivar}})$ (`depth_mag`). This is the Legacy Surveys `psfdepth`; `decasu`'s `maglim` is the same formula with a fixed aperture's area in place of the NEA (`flux_ivar(..., aperture_diameter=2.0)`), which ignores seeing. `property_maps` returns the standard set for one band: `fracarea`, `nexp`, `exptime`, `psfdepth`, `psfdepth_mag`, ivar-weighted `psf_fwhm`, `airmass` and `sky_mag`, and `psf_fwhm_min`/`psf_fwhm_max`.

**Foreground templates** (`skymaps.foregrounds`): the Fitzpatrick (1999) extinction curve in JAX, differentiable in $R_V$, and its average through any bandpass, $R_b = A_b / E(B-V)_{\rm SFD}$ (`fitzpatrick99`, `extinction_coefficient`); SFD (Schlegel, Finkbeiner & Davis 1998) reddening interpolated from the original polar maps at any position (`sfd_ebv`); any HEALPix template (the corrected SFD map CSFD, Planck dust, HI4PI neutral hydrogen) rotated to equatorial coordinates and brought to a requested `nside` (`read_healpix_template`); point-evaluated templates averaged over pixels rather than sampled at their centres (`pixel_average`); and stellar density from positions or from Gaia counts binned on the Gaia archive (`star_density`, `gaia_star_density`).

**Geometry** (`skymaps.geometry`): footprints are sorted NEST pixel sets. `tile_corners` gives square survey tiles (pass them to `ccd_coverage` to map a tile list), `covering_rows` the tiles or CCDs touching a pixel set, `bright_star_mask` the pixels within a magnitude-dependent radius of stars, `in_pixels` membership of positions, and `uniform_randoms` a Poisson process of a given density inside a pixel set (optionally weighted by `fracarea`), each point the centre of a uniformly drawn equal-area sub-pixel at nside $2^{29}$ (0.4 milliarcseconds).

**Synthetic survey** (`skymaps.synthetic`): `camera_grid` lays out a focal plane of CCDs, `dither_pointings` tiles an RA–Dec rectangle in offset passes, and `observe` schedules the exposures into nights under `Weather`: log-normal seeing correlated from exposure to exposure within a night and growing as airmass$^{0.6}$, extinction $kX$, cloudy nights with exponential extra losses, and a per-night sky brightening. It returns an [`ExposureTable`](contracts.md) with a TAN WCS header and `psf_fwhm` for every CCD, plus the CCD corners, so every downstream tool can run without survey data.

## Use it

```python
import jax
from narcissus import skymaps
from narcissus.surveys.legacy_surveys import read_legacy_ccds

cols, ra, dec = read_legacy_ccds("ccds-annotated-90prime-dr9.fits.gz", band="r")   # or an ExposureTable + skymaps.ccd_corners
cov = skymaps.ccd_coverage(ra, dec, nside=1024, nside_render=32768)                # Coverage: pixels, row, index, area, fracarea
maps = skymaps.property_maps(cov, cols, psf_beta=4.0)                             # dict of arrays aligned with cov.pixels
depth = skymaps.to_healpix(cov.pixels, maps["psfdepth_mag"], 1024)                  # dense RING map; or to_healsparse

camera = skymaps.camera_grid(9, 4, naxis1=2048, naxis2=4612, pixel_scale=0.187, gap=(13.0, 80.0))   # MegaCam-like
ra0, dec0, _ = skymaps.dither_pointings((150.0, 160.0), (20.0, 26.0), field=camera.size, n_pass=3)
survey = skymaps.observe(ra0, dec0, camera, key=jax.random.key(0), band="r", exptime=200.0, zeropoint=26.2)
cov = skymaps.ccd_coverage(survey.ra, survey.dec, nside=4096, nside_render=2**16)
maps = skymaps.property_maps(cov, survey.exposures)

ebv = skymaps.pixel_average(lambda a, d: skymaps.sfd_ebv(a, d, ngp=ngp_path, sgp=sgp_path), 1024)
r_band = skymaps.extinction_coefficient(wavelength, throughput, sed=sed)          # A_r / E(B-V)_SFD
holes = skymaps.bright_star_mask(star_ra, star_dec, 1630.0 / 3600.0 * 1.396 ** -gmag, nside=16384)
ra_r, dec_r = skymaps.uniform_randoms(cov.pixels, nside=4096, density=2000.0, key=jax.random.key(1),
                                      weight=cov.fracarea)
keep = ~skymaps.in_pixels(ra_r, dec_r, holes, nside=16384)
```

Public data the readers take (download once; nothing is vendored):

| Template | File | Source |
|---|---|---|
| SFD $E(B-V)$ | `SFD_dust_4096_{ngp,sgp}.fits` (64 MB each) | `https://github.com/kbarbary/sfddata` |
| SFD, HEALPix | `lambda_sfd_ebv.fits` (25 MB) | `https://lambda.gsfc.nasa.gov/data/foregrounds/SFD/` |
| CSFD (Chiang 2023) | `csfd_ebv.fits` (nside 2048, Galactic, 201 MB) | `https://lambda.gsfc.nasa.gov/data/foregrounds/CSFD/`, Zenodo 8207175 |
| Planck 2013 dust | `HFI_CompMap_ThermalDustModel_2048_R1.20.fits` (`EBV` column, 1.6 GB) | IRSA Planck release 1 |
| HI4PI $N_{\rm HI}$ | `NHI_HPX.fits` (nside 1024) | CDS `J/A+A/594/A116` |
| Gaia DR3 star counts | CSV of `(hpx8, n)` | Gaia archive ADQL, below |
| Legacy Surveys CCDs | `ccds-annotated-*-dr9.fits.gz` | `https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/` |

The Gaia query (run asynchronously with `MAXREC=1000000`, about five minutes) bins the whole catalogue server-side with the DESI stellar-density selection:

```sql
SELECT GAIA_HEALPIX_INDEX(8, source_id) AS hpx8, COUNT(*) AS n FROM gaiadr3.gaia_source
WHERE phot_g_mean_mag >= 12 AND phot_g_mean_mag < 17
  AND (astrometric_excess_noise = 0 OR LOG10(astrometric_excess_noise) < 0.3*phot_g_mean_mag - 5.3)
GROUP BY hpx8
```

## Checked against

All numbers are from `scripts/validate_skymaps.py` (`results/skymaps_validation.json`), run with `sbatch --cpus-per-task=4 --mem=32G slurm/run.sh python scripts/validate_skymaps.py`; ranges are 16th–84th percentiles unless noted.

| What | Reference | Agreement |
|---|---|---|
| `ccd_coverage` areas and covered fractions, 40 random quadrilaterals | `hpgeom.query_polygon` pixel by pixel at `nside_render` | exact (`tests/test_skymaps.py`) |
| Polygon area from coverage, 0.5° tile at render 65536 | spherical area | 0.2% |
| Gaussian per-CCD depth, 340,353 BASS g, r and MzLS z CCDs | Legacy Surveys `gausspsfdepth` | +0.0022 mag, constant (they take FWHM/σ = 2.35 rather than 2.3548) |
| Gaussian per-CCD depth | Legacy Surveys PSFEx `psfdepth` | +0.20 / +0.18 / +0.21 mag median in g / r / z (Gaussian is too optimistic) |
| Moffat per-CCD depth, $\beta$ = 3.9 / 4.1 / 3.7 | Legacy Surveys PSFEx `psfdepth` | median 0 by construction; −0.07 to +0.06 mag |
| Depth maps at nside 256 from the DR9 north CCD tables, per-position median, 92,600 fully covered pixels per band | DESI `pixweight-1-dark` `PSFDEPTH` (median over coadd randoms) | −0.0008 / +0.0003 / −0.0022 mag median; ±0.011 / ±0.013 / ±0.009 mag |
| Same, area-mean estimator of `property_maps` | same | +0.011 / +0.011 / +0.004 mag median; ±0.04 mag |
| Seeing maps (PSFEx-norm-equivalent Gaussian FWHM) | `pixweight` `PSFSIZE` | −0.02 arcsec median; −0.07 to +0.01 arcsec |
| Covered fraction (minimum over g, r, z) | `pixweight` `FRACAREA` | +0.004 median; ±0.02 |
| `sfd_ebv`, 200,000 random positions | `dustmaps` `SFDQuery` | $6\times10^{-8}$ relative, maximum |
| SFD HEALPix map, nside 512, 4×4 sub-pixel average | LAMBDA HEALPix SFD map | −0.05% median; ±1.1% |
| SFD at nside 256, 16×16 sub-pixel average | `pixweight` `EBV` | +0.15% median; ±1.0% |
| `fitzpatrick99`, 1150–30,000 Å | `extinction` 0.4.10 / `dust_extinction` 1.6 F99 | $5\times10^{-15}$ / $1.4\times10^{-3}$ relative, maximum |
| `extinction_coefficient`, 15 SDSS, DECam and Pan-STARRS bands, 7000 K blackbody | Schlafly & Finkbeiner (2011) Table 6 | 0.68% rms, 1.5% maximum (PS1 y) with the default normalisation 0.88 |
| BASS g, r, MzLS z coefficients | Legacy Surveys DR9 (3.214, 2.165, 1.211) | +0.7%, +0.2%, −1.0% |
| Landolt V (Bessell curve) | SF11 Table 6 (2.742) | −2.1% |
| CFHT MegaCam u, g, r, i, z (UNIONS) | none: not in SF11 Table 6 | computed from the `speclite` `cfht_megacam` curves, 7000 K blackbody, default normalisation: 4.135, 3.232, 2.177, 1.630, 1.248 |
| Gaia DR3 stellar density, $12 \le G < 17$ | `pixweight` `STARDENS` (Gaia DR2) | ratio 0.95 median; 0.90–1.00 |
| `uniform_randoms`, 62,277 points | Poisson counts per pixel; uniformity inside pixels | variance/mean 1.03; children fractions 0.248–0.252 |
| Gradient of a depth map with respect to per-CCD noise | central finite differences | $10^{-6}$ relative (`tests/test_skymaps.py`) |

![Validation](../figures/skymaps_validation.png)

*Left: per-CCD 5σ point-source depth from the CCD's FWHM and noise, minus the depth from its PSFEx model, for BASS g, r and MzLS z; a Gaussian PSF overstates depth by about 0.2 mag, a Moffat profile with β ≈ 4 removes the offset. Centre: depth maps accumulated from the CCD tables minus the DESI pixweight maps; the per-position median, which pixweight uses, agrees to 0.01 mag, while the area mean differs by its definition. Right: band extinction coefficients over Schlafly & Finkbeiner's (2011) Table 6 and the Legacy Surveys DR9 values.*

![Maps](../figures/skymaps_maps.png)

*Left and centre: r-band 5σ depth in a 920 deg² window of the BASS footprint at nside 256, from the whole band's 66,741 CCDs (56 s on one core), and the DESI pixweight map built from randoms on the coadds. Right: a synthetic three-pass MegaCam-like survey at nside 4096, with CCD gaps, dither overlaps and nights of different weather.*

Against `decasu`, the DES and Rubin survey-property code, on the same 990 BASS CCDs at nside 32768 the maps are identical on all 21.5 million pixels and narcissus is about 100 times faster (19 s on one core against 1,970 s on eight), at a higher memory cost; the full benchmark, with HealSparse randoms and `dustmaps`, is on the [landscape page](../validation/landscape/survey-maps.md).

## Limits

- **Depth needs a PSF model.** From a FWHM alone the Gaussian NEA overstates point-source depth by 0.2 mag on real data; pass `psf_beta` (≈ 4 fits BASS and MzLS) or, better, build `flux_ivar` from a measured PSF norm when the table has one (`read_legacy_ccds` returns `psf_norm`). Galaxy depth (an extended-source NEA) is not built.
- **Two definitions of a coarse depth.** `property_maps` reports the mean inverse variance over the covered area, which is linear and differentiable; the DESI maps report the median over positions, which differs pixel to pixel by ±0.04 mag at nside 256. The median is computable by mapping at `nside = nside_render` and reducing, as the validation script does.
- **Polygons, not WCS edges.** CCDs are polygons with great-circle edges between their corners; optical distortion along an edge is ignored. Polygons must be convex, smaller than a hemisphere and non-degenerate: `hpgeom` returns the whole sphere for a polygon whose corners coincide (see the [upstream notes](../validation/landscape/survey-maps-upstream.md)).
- **No masking inside CCDs.** Bad columns, bleed trails, satellite streaks and saturated stars are not removed per exposure (`decasu` reads such mask tables); apply them as `bright_star_mask`-style pixel sets.
- **Extinction normalisation.** The default `sfd_scale = 0.88` reproduces SF11's Table 6 to 0.7% rms; SF11's own recalibration factor is 0.86, which gives coefficients 1.5–3.6% lower. Coefficients are evaluated at vanishing reddening for a 7000 K blackbody; pass `ebv` and `sed` for others.
- **Stellar density** from Gaia DR3 is 5% below the DESI (DR2) map; the cause (magnitude system or astrometric selection between releases) is not established.
- **Zodiacal light** has no template: no machine-readable Leinert et al. (1998) table was found. For ground-based surveys it is part of the measured sky brightness (`sky_mag`).
- **The weather model is simple**: no moon geometry, no seasonal or wind dependence, no explicit scheduler; airmass comes from a random hour angle.
- **Not differentiable**: the geometry (`ccd_coverage`, masks, randoms), the readers and `observe`.
