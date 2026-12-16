# `surveys`: UNIONS tiles, exposures and PSF models

## What it does

`narcissus.survey.surveys` reads a real survey's observing conditions into the [`contracts`](contracts.md) formats, so the injection and measurement tools never parse survey files themselves.
It implements UNIONS: the $r$-band CFIS MegaCam data, organised in 0.5 deg tiles (10,000 × 10,000 pixel coadds), each built from a handful of single exposures of 40 CCDs.

It has four parts.

- **Tile geometry and parent populations** (`survey.surveys.unions_tiles`): the tile's TAN WCS, sky bounds and contributing exposures (`TileGeometry`); a coverage check that picks a clean interior tile with all its exposures and PSF models present (`TileCoverage`); and the two populations [`sampling`](sampling.md) draws from, SKiLLS galaxies and TRILEGAL stars.
- **Exposure conditions and PSF** (`survey.surveys.unions_conditions`): for one tile, an [`ExposureTable`](contracts.md) row for every CCD that overlaps it, read from the raw MegaCam headers with the overscan trimmed (TPV WCS, zeropoint, per-amplifier gains, saturation at 32,600 ADU, sky level and 3σ-clipped noise variance measured from the pixels, image paths), and a `PsfExField` that evaluates the survey's PSFEx model of each CCD at any position. The result is a `UnionsTileConditions`, which satisfies the `SurveyConditions` protocol that [`images.inject`](images.md) consumes.
- **Exposure telemetry and site seeing** (`survey.surveys.site_metadata`): resumable HTTP Range fetcher and parser for CFHT/MegaCam CADC primary headers (`fetch_cadc_headers`, `parse_fits_primary_header`, `load_cadc_headers`), batched CADC CAOM2 TAP metadata (`fetch_cadc_tap_metadata`, `load_cadc_tap_metadata`), and Maunakea MKAM DIMM/MASS zenith seeing time series (`fetch_maunakea_seeing`, `load_maunakea_seeing`, `MaunakeaSeeing.seeing_at`). `attach_site_metadata` joins telemetry and windowed median DIMM/MASS seeing directly onto an `ExposureTable`. For sky-level maps, `fetch_cadc_exposure_ids` lists a programme's exposures, the TAP metadata carry each exposure's pointing and footprint polygon, `megacam_focal_plane` builds the MegaCam `FocalPlaneLayout` from one exposure's public headers, and `cadc_exposure_table` places it at every pointing as an `ExposureTable` with CCD corners for [`skymaps`](skymaps.md).
- **Legacy Surveys CCD tables** (`survey.surveys.legacy_surveys`): the DESI Legacy Surveys `ccds-annotated` tables in the `ExposureTable` vocabulary with CCD corners, for [`skymaps`](skymaps.md) property maps.
- **UNIONS sky-level HEALPix maps** (`survey.surveys.unions_sky`): `load_unions_maps_npz` reads UNIONS ShapePipe `.npz` map bundles into [`HealpixSkyConditions`](contracts.md) (converting PSF second moment $T = 2\sigma^2$ to Gaussian seeing $\mathrm{FWHM} = 2\sqrt{\ln 2\,T}$ with an explicit fill for pixels without stars), and `load_unions_sky_parquet` reads sparse HEALPix Parquet survey-property tables. Neither requires `healpy`.
- **Euclid MER morphology and source classification** (`survey.surveys.euclid`): `euclid_sersic_morphology` wraps [`population.sersic_morphology`](population.md) with the nominal Euclid VIS plate scale (`VIS_PIXEL_SCALE = 0.10` arcsec/pixel) and SourceXtractor++ fit-validity bounds; `classify_euclid_sources` maps MER point-like, extended and spurious probabilities and flags to `int8` classes aligned with `ObjectType` (`-1` spurious, `0` galaxy, `1` star, `2` ambiguous). No Euclid catalogue values are bundled; callers pass fit arrays as input.

The PSFEx models are the ones the UNIONS shape pipeline (ShapePipe) fitted per exposure and CCD. `PsfExField` shifts their polynomial origin by the 32-pixel overscan trim, resamples the basis to native pixels with a Lanczos-3 kernel, and returns unit-sum stamps that already include the pixel response (`includes_pixel=True`), so [`images`](images.md) draws with `method="no_pixel"`.

- **Real stars** (`survey.surveys.stars`): Gaia DR3 sources from the ESA archive (`fetch_gaia_dr3`, queried in Dec strips under the 50,000-row cap), r magnitudes from G and BP − RP (`gaia_r_mag`, Riello et al. 2021 plus a survey offset from `fit_r_offset`), proper motions carried to the exposures' epoch (`propagate`), the survey's own point-like detections fainter than Gaia (`sky_stars`, with optional `min_star_prob` to drop Gaia galaxies while keeping resolved pairs and `use_survey_mag` to use survey r-band magnitudes for unsaturated matched Gaia stars, avoiding Gaia DR3's faint-end BP − RP magnitude bias), and star rows of a `TruthCatalog` (`star_truth`) with Gaia's `source_id` as `parent_id` and a shared `pair_id` for stars closer than 2″, so resolved binaries stay two stars of one system.

## Use it

```python
from narcissus.survey.surveys import load_tile_conditions
from narcissus.survey.surveys.unions_tiles import select_clean_interior_tile, load_tile_geometry

root = "<image-sims root>"                                         # holds fields/g2-253-246/ and exp_psf/
cov = select_clean_interior_tile(root, preferred_tile="253.246")   # TileCoverage
cond = load_tile_conditions(cov.tile_id, root=root)                # UnionsTileConditions (a SurveyConditions)

cond.exposures                       # ExposureTable, one row per (exp_id, ccd_id, band)
hits = cond.query_exposures(ra, dec) # the CCDs covering these positions
psf = cond.psf_true.eval(ra0, dec0, exp_id=e, ccd_id=c, band="cfis_megacam_r")   # PsfStamp, unit sum
stamps = cond.psf_true.eval_at_pixels(x, y, exp_id=e, ccd_id=c)                    # at trimmed CCD pixels
```

`load_tile_conditions(..., compute_sky_stats=False)` fills the sky level and noise from header values without reading pixels, which is much faster.
`ccd_filter="all"` keeps every CCD of every contributing exposure instead of only those overlapping the tile.

## Checked against

The real-tile numbers were measured on UNIONS tile 253.246 on the Nibi cluster and are reported by the implementing worker; the tests are in `tests/test_slice1_inject.py` and `tests/test_slice1_sampler.py` (the real-data ones skip where the data are not staged).

| What | Reference | Agreement |
|---|---|---|
| `PsfExField` stamp on a real CCD | ShapePipe's `PSFExInterpolator.interpsfex` on the same PSFEx file | within $10^{-6}$ relative, $10^{-7}$ absolute per pixel |
| Overscan trim of the PSFEx origin | the raw `POLZERO1` minus 32 | within $10^{-6}$ px |
| Exposure conditions of tile 253.246 | the coadd's own history | 8 exposures, 58 overlapping CCDs, TPV keywords present, trim offset −32 px and saturation 32,600 ADU on every CCD |
| `ExposureTable` Parquet round trip | the loaded table | same rows |
| Tile TAN WCS | astropy `WCS` | within $10^{-12}$ deg |
| Tile selection | the coadd weight map | tile 253.246 is interior, with 8 of 8 exposures and PSF models staged and 99.991% non-zero weight inside a 250 px buffer |
| UNIONS sky-map loaders (`load_unions_maps_npz`, `load_unions_sky_parquet`) | synthetic map bundles and 2D Gaussian PSF FWHM (`scripts/validate_sky_conditions.py`) | `seeing_fwhm` within $1.1\times10^{-7}$ relative; Parquet round-trip exact |
| Euclid MER morphology & source classifier (`euclid_sersic_morphology`, `classify_euclid_sources`) | C++ GalSim 2D rendered Sérsic profiles (`scripts/validate_sersic_morphology.py`) | enclosed half-light flux within $0.0012$ ($0.23\%$) of $0.5$ across $q\in[0.2,1]$, $n\in[0.5,4]$; HSM $(g_1, g_2)$ within $1.3\times10^{-4}$ across all PA/spin-2 conventions |

The end-to-end check of these conditions is the injection they drive: injecting nothing into the 8 exposures returns them bit-identical, and injected bright sources come back with 0.0122 px centroid rms (see [`images`](images.md)).
No figure yet.

Real stars, on the 101 tiles of UNIONS g2-253-246 (25.25 deg², Nibi, `scripts/build_star_truth.py` in the megacam-faithful-stars thread): every UNIONS point-like detection (|T/T_PSF| < 0.15) brighter than r = 20.5 has a Gaia DR3 counterpart within 1″, half do at 21–21.5; UNIONS `MAG_AUTO` − Gaia-derived r_SDSS = −0.068 (median, 17 < r < 20). Gaia gives 136–195 stars deg⁻² per 0.5 mag at r = 17.5–19, where the MultiBand_ImSim Milky Way model gives 199–292, and the model has no stars brighter than r = 17.5. 3.1% of Gaia sources have RUWE > 1.4 and 2.1% have a neighbour within 2″.

## Limits

- Real stars: unresolved Gaia binaries (high RUWE) are rendered as single point sources; point-like detections fainter than Gaia include compact galaxies.

- UNIONS $r$ band only (`cfis_megacam_r`); other bands and other surveys need their own loader.
- Expects the directory layout of the UNIONS image-simulation campaign `g2-253-246` under `root` (`fields/<campaign>/tiles/`, `exp_psf/`); the real-data tests read that root from `$UNIONS_IMAGE_SIMS_ROOT`.
- `psf_true` and `psf_model` are the same PSFEx field: injection draws with the PSF the survey measured, so it tests measurement given the PSF model, not PSF-model error.
- No sky-level conditions (`SkyConditions`, such as depth or extinction maps) or CMB-lensing conditions are attached; `query_sky` raises.
- Not differentiable: these are file readers.
