# `skymaps`: survey-property maps, foregrounds, footprints and a synthetic survey

## What it does

`skymaps` builds the sky-level conditions that modulate what an imaging survey detects, as HEALPix maps the catalogue-level tools can read: how deep, with what seeing and through how much dust each part of the sky was observed, where the footprint and its bright-star holes are, and random points inside it.

**Survey-property maps from exposures.** Every CCD of every exposure is a polygon on the sky. `ccd_coverage` rasterises each polygon once, at a fine resolution `nside_render`, and records for every pixel of the output map (at a coarser `nside`) which CCDs cover it and what fraction $a_{ip}$ of pixel $p$ each CCD $i$ covers; it also records the fraction $f_p$ covered by at least one CCD. A fine pixel belongs to a CCD when its centre lies inside the polygon, the rule of `decasu` and HealSparse. The rasterisation is kept as runs of consecutive NEST pixel indices and never expanded, so its cost grows with the CCD's perimeter, not its area, and `nside_render` can be $2^{15}$ or finer while the map is at 4096. `ccd_coverage_by_region` builds the same table one sky region (an nside-8 pixel, 54 deg²) at a time, so a survey of any size maps in the memory of its largest region.

Every property map is then a weighted sum over that table, written in JAX and differentiable with respect to the per-CCD quantities (but not the CCD geometry):

- the mean over the covered area of a per-position sum, $\sum_i a_{ip} v_i / f_p$ (`coverage_sum`): exposure count, total exposure time, depth;
- a weighted mean $\sum_i a_{ip} w_i v_i / \sum_i a_{ip} w_i$ (`coverage_mean`): seeing, airmass, sky brightness;
- the extremes over the CCDs touching the pixel (`coverage_min`, `coverage_max`).

**Depth** is defined as the inverse variance of the optimally (PSF-) weighted flux of a point source, summed over exposures: on CCD $i$ with per-pixel noise $\sigma_i$ (nanomaggies), $\mathrm{ivar}_i = 1 / (\sigma_i^2\,\mathrm{NEA}_i)$, where the noise-equivalent area $\mathrm{NEA} = 1/\!\int\!\mathrm{PSF}^2$ in pixels is $\pi\,\mathrm{FWHM}^2 / (2\ln 2)$ for a Gaussian PSF and $\pi\,\mathrm{FWHM}^2 (2\beta-1) / [4 (2^{1/\beta}-1)(\beta-1)^2]$ for a Moffat PSF of index $\beta$ (`flux_ivar`). The $n\sigma$ limiting magnitude is $m = 22.5 - 2.5\log_{10}(n/\sqrt{\mathrm{ivar}})$ (`depth_mag`). This is the Legacy Surveys `psfdepth`; `decasu`'s `maglim` is the same formula with a fixed aperture's area in place of the NEA (`flux_ivar(..., aperture_diameter=2.0)`), which ignores seeing. `property_maps` returns the standard set for one band: `fracarea`, `nexp`, `exptime`, `psfdepth`, `psfdepth_mag`, ivar-weighted `psf_fwhm`, `airmass` and `sky_mag`, and `psf_fwhm_min`/`psf_fwhm_max`.

**Foreground templates** (`skymaps.foregrounds`): the Fitzpatrick (1999, F99) extinction curve in JAX, differentiable in $R_V$, and band coefficients $R_b = A_b / E(B-V)_{\rm SFD}$ by the recipe of Schlafly & Finkbeiner (2011, SF11): the F99 curve normalised to its value at 1 µm, averaged over the bandpass and a 7000 K source, and scaled so that $A(1\,\mu{\rm m}) = N \times 1.3194\,E(B-V)_{\rm SFD}$ with SF11's $N = 0.78$ (`fitzpatrick99`, `extinction_coefficient`). The 1.3194 is not fitted: it is the 1-µm extinction per unit SFD reddening of the law SFD assumed, O'Donnell (1994) at $R_V = 3.1$ ($A_{1\mu{\rm m}}/A_V = 0.4040$) times $A_V/E(B-V) = 3.315/1.015$ for SFD's normalisation of reddening to the colours of elliptical galaxies (SFD Table 6, Landolt V); SFD (Schlegel, Finkbeiner & Davis 1998) reddening interpolated from the original polar maps at any position (`sfd_ebv`); any HEALPix template (the corrected SFD map CSFD, Planck dust, HI4PI neutral hydrogen) rotated to equatorial coordinates and brought to a requested `nside` (`read_healpix_template`); point-evaluated templates averaged over pixels rather than sampled at their centres (`pixel_average`); and stellar density from positions or from Gaia counts binned on the Gaia archive (`star_density`, `gaia_star_density`).

**Geometry** (`skymaps.geometry`): footprints are sorted NEST pixel sets. `tile_corners` gives square survey tiles (pass them to `ccd_coverage` to map a tile list), `covering_rows` the tiles or CCDs touching a pixel set, `bright_star_mask` the pixels within a magnitude-dependent radius of stars, `in_pixels` membership of positions, and `uniform_randoms` a Poisson process of a given density inside a pixel set (optionally weighted by `fracarea`), each point the centre of a uniformly drawn equal-area sub-pixel at nside $2^{29}$ (0.4 milliarcseconds).

**Synthetic survey** (`skymaps.synthetic`): `camera_grid` lays out a focal plane of CCDs, `dither_pointings` tiles an RA–Dec rectangle in offset passes, and `observe` schedules the exposures into nights under `Weather`: log-normal seeing correlated from exposure to exposure within a night and growing as airmass$^{0.6}$, extinction $kX$, cloudy nights with exponential extra losses, and a per-night sky brightening. It returns an [`ExposureTable`](contracts.md) with a TAN WCS header and `psf_fwhm` for every CCD, plus the CCD corners, so every downstream tool can run without survey data. `project_camera` places any `Camera` at any boresights; the real-survey loaders use it too.

**UNIONS exposures from public metadata** (`survey.surveys.site_metadata`). The CADC archive publishes, for every CFHT MegaCam exposure of the CFIS (UNIONS u and r) programmes, the pointing, filter, start time, exposure time and telescope elevation (CAOM2 tables, TAP service), each exposure's FITS headers (air mass, SkyProbe transparency, a zeropoint per camera run) and the Maunakea Weather Center publishes the site DIMM and MASS seeing. `fetch_cadc_exposure_ids` lists a band's exposures, `fetch_cadc_tap_metadata` fetches their metadata, `megacam_focal_plane` builds the 40-CCD `FocalPlaneLayout` from one exposure's public headers, and `cadc_exposure_table` places it at every pointing, giving an `ExposureTable` with air mass from the elevation (Kasten & Young 1989) and the CCD corners; `attach_site_metadata` adds the site seeing and header columns. The public metadata do not contain each exposure's image quality, photometric zeropoint, sky level or sky noise: those columns are `NaN`, so UNIONS exposure count, exposure time, air mass, transparency and site seeing can be mapped, but image quality and depth cannot.

These maps are what [`selection`](selection.md) consumes: its templates and per-pixel observing conditions are `skymaps` outputs passed as plain HEALPix arrays.

## Use it

```python
import jax
from narcissus.survey import skymaps
from narcissus.survey.surveys.legacy_surveys import read_legacy_ccds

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

# A large survey, one 54 deg^2 region at a time: the regions' pixels are disjoint.
parts = [(c.pixels, skymaps.property_maps(c, cols))
         for c in skymaps.ccd_coverage_by_region(ra, dec, nside=4096, nside_render=32768)]

# UNIONS r band from the public CADC metadata (fetch once, on a node with internet).
from narcissus.survey.surveys import site_metadata as sm
sm.fetch_cadc_exposure_ids("cfis_r_ids.csv", bandpass="r.MP9602")                       # about 22,600 exposures
sm.fetch_cadc_tap_metadata(sm.load_cadc_exposure_ids("cfis_r_ids.csv"), "cfis_r_meta.csv")
sm.fetch_megacam_ccd_headers(2074312, "2074312p.hdr")                                  # one exposure's 41 headers
tap = sm.load_cadc_tap_metadata("cfis_r_meta.csv")
sm.fetch_maunakea_seeing(tap["mjd_start"], "mkwc.npz")
table, ra, dec = sm.cadc_exposure_table(tap, sm.megacam_focal_plane("2074312p.hdr"), band="cfis_megacam_r")
table = sm.attach_site_metadata(table, seeing=sm.load_maunakea_seeing("mkwc.npz"))
```

Public data the readers take (download once; nothing is vendored):

| Template | File | Source |
|---|---|---|
| SFD $E(B-V)$ | `SFD_dust_4096_{ngp,sgp}.fits` (64 MB each) | `https://github.com/kbarbary/sfddata` |
| SFD, HEALPix | `lambda_sfd_ebv.fits` (25 MB) | `https://lambda.gsfc.nasa.gov/data/foregrounds/SFD/` |
| CSFD (Chiang 2023) | `csfd_ebv.fits` (nside 2048, Galactic, 201 MB) | `https://lambda.gsfc.nasa.gov/data/foregrounds/CSFD/`, Zenodo 8207175 |
| Planck 2013 dust | `HFI_CompMap_ThermalDustModel_2048_R1.20.fits` (`EBV` column, 1.6 GB) | IRSA Planck release 1 |
| HI4PI $N_{\rm HI}$ | `NHI_HPX.fits` (nside 1024) | CDS `J/A+A/594/A116` |
| Gaia star counts | CSV of `(hpx8, n)` | Gaia archive ADQL, below |
| UNIONS exposures | CSV per band | CADC TAP `https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync` (`fetch_cadc_exposure_ids`, `fetch_cadc_tap_metadata`) |
| Maunakea seeing | DIMM and MASS per night | `http://mkwc.ifa.hawaii.edu` (`fetch_maunakea_seeing`) |
| MegaCam focal plane | `<odometer>p.hdr` | `https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/<odometer>p.fits.fz?fhead=true` |
| Filter curves | ASCII | SVO filter service (`CFHT/MegaCam.u`, `.r`, `Subaru/HSC.g`, `.z`, `PAN-STARRS/PS1.i`, `.z`); `speclite` for the others |
| Legacy Surveys CCDs | `ccds-annotated-*-dr9.fits.gz` | `https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/` |

The Gaia query (run asynchronously with `MAXREC=1000000`, about five minutes) bins the whole catalogue server-side with the DESI stellar-density selection; DESI's DR9 maps used Gaia DR2 (`gaiadr2.gaia_source`), and the selection was tuned on it (see below):

```sql
SELECT GAIA_HEALPIX_INDEX(8, source_id) AS hpx8, COUNT(*) AS n FROM gaiadr2.gaia_source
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
| `extinction_coefficient`, SF11 recipe, Castelli–Kurucz 7000 K, $\log g = 4.5$, [M/H] = −1 model (the atmosphere grid behind SF11's Munari spectrum), 15 SDSS, DECam and Pan-STARRS bands | SF11 Table 6 | +0.08% mean, 0.59% rms, 1.6% maximum (PS1 y); SDSS g, r, i within 0.12% |
| Same, DECam g, r, z | Legacy Surveys DR9 coefficients (3.214, 2.165, 1.211; used for DECam, BASS and MzLS) | 3.214, 2.166, 1.211 |
| Same, BASS g, r, MzLS z curves | Legacy Surveys DR9 | +1.4%, +0.5%, −1.0% (LS DR9 apply the DECam values to these cameras) |
| Same, Landolt V (Bessell curve) | SF11 Table 6 (2.742) | −1.7% |
| Plain F99 coefficients for HSC g, r, i (5500 K, $E(B-V) = 1$, the recipe of arXiv:2609.16476) | that paper's 3.111, 2.238, 1.603 | theirs are 0.878–0.885 × ours, that is the SF11 normalisation (0.881): their coefficients apply to SFD reddening, as SF11's do (inferred) |
| Gaia DR2 stellar density, $12 \le G < 17$, DESI point-source cut | `pixweight` `STARDENS` | identical in 98.7% of pixels (ratio 1.0000 from the 1st to the 99th percentile) |
| Gaia DR3, same query | same | ratio 0.95 median; 0.90–1.00 |
| `uniform_randoms`, 62,277 points | Poisson counts per pixel; uniformity inside pixels | variance/mean 1.03; children fractions 0.248–0.252 |
| Gradient of a depth map with respect to per-CCD noise | central finite differences | $10^{-6}$ relative (`tests/test_skymaps.py`) |

**Why SF11's 0.86 is not the coefficient scale.** With this recipe the SFD-calibrated coefficients equal $0.881\times$ the plain F99 ones: $N \times 1.3194 / 1.1683$, where 1.1683 is F99's own $A(1\,\mu{\rm m})/E(B-V)$. SF11's "$E(B-V) = 0.86\,E(B-V)_{\rm SFD}$" is consistent with a statement about broad-band reddening (our inference; SF11 do not spell it out): through Bessell B and V, a 7000 K star reddened by F99 has $E(B-V)_{\rm broad\text{-}band} = 0.968\,E(B-V)_{\rm F99}$, and $0.881 \times 0.968 = 0.853$.

**Why Gaia DR3 is 5% below DESI's map.** DESI's DR9 stellar-density map was built from Gaia DR2, and the identical query on DR2 reproduces it pixel for pixel. In the footprint, DR3 has 0.8% more stars than DR2 with $12 \le G < 17$ before the point-source cut, but the cut ($\log_{10}$ astrometric excess noise $< 0.3G - 5.3$, tuned on DR2) keeps 91.4% of DR2 stars and only 86.3% of DR3's, whose excess-noise values are distributed differently. Use DR2 to match DESI; with DR3 the cut would need retuning.

![Validation](../figures/skymaps_validation.png)

*Left: per-CCD 5σ point-source depth from the CCD's FWHM and noise, minus the depth from its PSFEx model, for BASS g, r and MzLS z; a Gaussian PSF overstates depth by about 0.2 mag, a Moffat profile with β ≈ 4 removes the offset. Centre: depth maps accumulated from the CCD tables minus the DESI pixweight maps; the per-position median, which pixweight uses, agrees to 0.01 mag, while the area mean differs by its definition. Right: band extinction coefficients from the SF11 recipe over SF11's Table 6 (teal) and the Legacy Surveys DR9 values (orange, which apply DECam coefficients to BASS and MzLS), in per cent.*

![Maps](../figures/skymaps_maps.png)

*Left and centre: r-band 5σ depth in a 920 deg² window of the BASS footprint at nside 256, from the whole band's 66,741 CCDs (56 s on one core), and the DESI pixweight map built from randoms on the coadds. Right: a synthetic three-pass MegaCam-like survey at nside 4096, with CCD gaps, dither overlaps and nights of different weather.*

**UNIONS from public metadata** (`scripts/validate_unions_exposures.py`, `results/unions_exposures_validation.json`; `sbatch --cpus-per-task=2 --mem=32G slurm/run.sh python scripts/validate_unions_exposures.py`). The CADC queries return 22,616 r and 24,047 u exposures (2017–2026), 904,640 and 961,880 CCD rows; mapping each band at nside 1024 (rendered at 16384, streamed by region) takes 240–270 s on one core. Primary headers were fetched for 2,228 r exposures (those in the DR6 test patch and a first batch elsewhere; 16 more are proprietary), at about 2 s each.

| What | Reference | Agreement |
|---|---|---|
| Focal plane from one exposure's headers, placed at 22 other exposures (2017–2024, u and r) | each exposure's own per-CCD WCS | corner offsets 12.7″ median, 23.8″ 90th percentile; after removing a rigid shift per exposure (the pointing offset, 11.3″ median) 4.2″ median, 9.1″ 90th percentile, 17″ maximum |
| Air mass from the CAOM elevation (Kasten & Young) | header `AIRMASS`, 2,228 r exposures | +0.0007 median, 0.0026 at the 99th percentile |
| r exposure times | Gwyn et al. (2025, arXiv:2503.13783): mean 145 s, range 100–300 s | mean 142.8 s; but 1,492 exposures (6.6%) are 30 s, which the paper does not mention |
| u exposure times | same: fixed 80 s | 23,432 of 24,047 at 80 s |
| r area covered, at least 1 / 2 / 3 exposures | same, Table 2: 5,638 deg² (January 2025) | 5,761 / 5,513 / 3,828 deg² (to late 2026) |
| u area covered | same: 8,327 deg², of which 3,233 deg² outside the core regions | 6,685 / 6,064 / 4,125 deg²: the selection misses u data from other programmes that UNIONS includes |
| UNIONS DR6 five-band tiles (19,672) whose centre has an exposure | DR6 tile list | r 98.1% (≥ 2: 95.2%), u 76.4%; half the r tiles missed lie at the Dec ≈ 29–37° edge, the rest in the southern Galactic cap and above Dec 75° |
| Exposure time against DR6 catalogue depth (5σ GAaP, median per nside-256 pixel, 199 deg², 3,900 pixels) | background-limited scaling $1.25\log_{10}T$ | r: slope 0.23, correlation 0.29; u: slope 0.48, correlation 0.50 |
| Median DR6 5σ GAaP depth in that patch | Gwyn et al.: 10σ 2″-aperture depth r 24.2, u 23.7 (5σ: +0.75) | r 24.90, u 24.14 |
| Site DIMM seeing at each exposure (72% of r exposures have one), scaled to 6425 Å ($\lambda^{-0.2}$) and the exposure's air mass ($X^{0.6}$) | published r image quality: 0.60 / 0.71 / 0.82″ (10th / 50th / 90th percentile) | 0.43 / 0.65 / 1.04″: 0.06″ sharper in the median and nearly three times as broad; the queue only observes r in sub-arcsecond seeing as it judges it, which the site monitor does not see |
| Site-seeing map, mean over exposures per nside-256 pixel, 166 pixels of the DR6 patch with site seeing for at least half the exposures | DR6 point-source FWHM (2 × median half-light radius, $18 < r < 21$) | correlation 0.25; the catalogue sizes are 15% larger (coadd PSF, dome and telescope contributions) |
| SkyProbe absorption per exposure (headers) | — | 0.08 mag median, 0.35 mag at the 99th percentile |

The depth comparison is the reason the missing columns matter: CFHT's queue adapts the r exposure time to the seeing and transparency to reach a fixed depth (Gwyn et al.), so exposure time barely predicts r depth (slope 0.23, against 1 for a fixed sky), and the u band, at fixed 80 s, varies with the exposure count and the conditions. Site seeing does not replace it: it correlates only weakly (0.25) with the sizes of stars in the coadd. Exposure-level image-quality and depth maps for UNIONS need the image quality, zeropoint and sky noise that only the survey's own processing records; the public headers carry a zeropoint per camera run (`PHOT_C`, in the processed files) and the SkyProbe transparency, not the sky noise.

![UNIONS](../figures/skymaps_unions.png)

*Top: exposures per position in CFIS u and r from the public metadata (Mollweide, RA increasing to the left; compare Gwyn et al. 2025, Fig. 1), and a 4 × 2 deg window at nside 8192 showing the three-pass dither pattern, the CCD gaps covered by fewer exposures, and fields observed more than three times. Middle: the site-seeing map, its distribution per exposure against the published r image quality, and against the size of stars in the DR6 coadd. Bottom: DR6 catalogue depth against total exposure time per nside-256 pixel in u and r (the line is the background-limited scaling), and the SkyProbe absorption over the DR6 patch.*

Against `decasu`, the DES and Rubin survey-property code, on the same 990 BASS CCDs at nside 32768 the maps are identical on all 21.5 million pixels and narcissus is about 100 times faster (19 s on one core against 1,970 s on eight); for the whole band, streamed by region, it takes 171 s and 1.2 GB on one core against 450–1,700 s for `decasu` on eight; the full benchmark, with HealSparse randoms and `dustmaps`, is on the [landscape page](../validation/landscape/survey-maps.md).

## Limits

- **Depth needs a PSF model.** From a FWHM alone the Gaussian NEA overstates point-source depth by 0.2 mag on real data; pass `psf_beta` (≈ 4 fits BASS and MzLS) or, better, build `flux_ivar` from a measured PSF norm when the table has one (`read_legacy_ccds` returns `psf_norm`). Galaxy depth (an extended-source NEA) is not built.
- **Two definitions of a coarse depth.** `property_maps` reports the mean inverse variance over the covered area, which is linear and differentiable; the DESI maps report the median over positions, which differs pixel to pixel by ±0.04 mag at nside 256. The median is computable by mapping at `nside = nside_render` and reducing, as the validation script does.
- **Polygons, not WCS edges.** CCDs are polygons with great-circle edges between their corners; optical distortion along an edge is ignored. Polygons must be convex, smaller than a hemisphere and non-degenerate: `hpgeom` returns the whole sphere for a polygon whose corners coincide.
- **No masking inside CCDs.** Bad columns, bleed trails, satellite streaks and saturated stars are not removed per exposure (`decasu` reads such mask tables); apply them as `bright_star_mask`-style pixel sets.
- **Extinction coefficients** follow SF11's recipe and reproduce their Table 6 to 0.6% rms; the remaining differences (up to 1.6% in PS1 y, 1.7% in Landolt V) come from the filter curves (SF11 used their own throughputs, here `speclite` and SVO curves) and the source spectrum (a Castelli–Kurucz model for SF11's Munari one). Coefficients are for vanishing reddening; pass `ebv_sfd` and `sed` for others. The UNIONS values (MegaCam u 4.125, r 2.185; PS1 i 1.682, z 1.323; HSC g 3.228, z 1.261) are computed, not published: no published coefficients for the 2015 MegaCam filters were found.
- **Stellar density** must use Gaia DR2 to match DESI's maps; the DESI point-source cut removes 5% more stars in DR3.
- **UNIONS u-band coverage.** The archive selection (`CFIS_PROGRAMMES`: CAOM2 `proposal_project = 'CFIS'`, or `proposal_title` containing CFIS or UNIONS, with `energy_bandpassName = 'u.MP9302'` and Elixir-processed planes) reaches 76% of the UNIONS DR6 five-band tiles in u (98% in r); the missing tiles lie mostly at the Dec ≈ 29–37° edge and in the southern Galactic cap. The fields tried are `proposal_project`, `proposal_title` and `energy_bandpassName`; the u data UNIONS adds come from programmes these fields do not identify as CFIS or UNIONS, and finding them would mean querying the archive by position over the missing tiles and reading the proposal IDs of what is there.
- **UNIONS seeing and depth.** The public archive carries no per-exposure image quality, zeropoint or sky noise. Maunakea site seeing scaled to the band and air mass correlates only 0.25 with stellar sizes in the DR6 catalogue, so it is site seeing, not delivered image quality; UNIONS seeing and depth maps need the per-exposure PSF sizes and zeropoints that the survey's reduction pipeline records. The focal-plane layout places CCD corners to about 12″ (dominated by pointing offsets of the individual exposures), and headers cost about 2 s per exposure to fetch, so only a subset was read.
- **Memory.** `ccd_coverage` holds the whole table (6.6 GB for 66,741 CCDs at nside 4096); use `ccd_coverage_by_region` for large surveys, at some cost in time (171 s against 107 s for that band, from re-rasterising CCDs that straddle regions and per-region dispatch).
- **Zodiacal light** has no template: no machine-readable Leinert et al. (1998) table was found. For ground-based surveys it is part of the measured sky brightness (`sky_mag`).
- **The weather model is simple**: no moon geometry, no seasonal or wind dependence, no explicit scheduler; airmass comes from a random hour angle.
- **Not differentiable**: the geometry (`ccd_coverage`, masks, randoms), the readers and `observe`.
