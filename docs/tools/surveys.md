# `surveys`: UNIONS tiles, exposures and PSF models

`narcissus.survey.surveys` reads a real survey's observing conditions into the [`contracts`](contracts.md) formats, so the injection and measurement tools never parse survey files themselves.
It implements UNIONS $r$-band CFIS MegaCam data, organised in 0.5 deg tiles each built from a handful of exposures of 40 CCDs: tile geometry, per-CCD exposure conditions read from the raw headers, and the PSFEx models the UNIONS shape pipeline (ShapePipe) fitted per exposure and CCD.
It also reads UNIONS sky-level HEALPix maps, public CADC exposure metadata and Maunakea site seeing, DESI Legacy Surveys CCD tables for [`skymaps`](skymaps.md), and Gaia DR3 stars as truth for injection.

## Usage

```python
from narcissus.survey.surveys import load_tile_conditions
from narcissus.survey.surveys.unions_tiles import select_clean_interior_tile

root = "<image-sims root>"                                         # holds fields/g2-253-246/ and exp_psf/
cov = select_clean_interior_tile(root, preferred_tile="253.246")
cond = load_tile_conditions(cov.tile_id, root=root)                # UnionsTileConditions

cond.exposures                        # ExposureTable, one row per (exp_id, ccd_id, band)
hits = cond.query_exposures(ra, dec)  # the CCDs covering these positions
psf = cond.psf_true.eval(ra0, dec0, exp_id=e, ccd_id=c, band="cfis_megacam_r")  # unit-sum stamp
```

`load_tile_conditions` returns a `SurveyConditions` that [`images.inject`](images.md) consumes directly.
PSF stamps already include the pixel response, so [`images`](images.md) draws them with `method="no_pixel"`.
`compute_sky_stats=False` takes sky level and noise from headers without reading pixels, which is much faster.
`survey.surveys.stars` fetches Gaia DR3 sources, converts them to $r$ magnitudes, carries proper motions to the exposure epoch and builds the star rows of a `TruthCatalog`.

## Validation

Measured on UNIONS tile 253.246; tests in `tests/test_slice1_inject.py` and `tests/test_slice1_sampler.py`.

| Check | Reference | Agreement |
|---|---|---|
| `PsfExField` stamp on a real CCD | ShapePipe's `PSFExInterpolator.interpsfex` | within $10^{-6}$ relative, $10^{-7}$ absolute per pixel |
| Exposure conditions | the coadd's own history | 8 exposures, 58 overlapping CCDs, correct overscan trim and saturation on every CCD |
| Tile TAN WCS | astropy `WCS` | within $10^{-12}$ deg |
| Sky-map seeing conversion | 2D Gaussian PSF FWHM | within $1.1\times10^{-7}$ relative |

End to end, injecting nothing into the 8 exposures returns them bit-identical, and injected bright sources come back with 0.0122 px centroid rms (see [`images`](images.md)).
For stars, on the 101 tiles of UNIONS g2-253-246 (25.25 deg²), every UNIONS point-like detection brighter than $r = 20.5$ has a Gaia DR3 counterpart within 1″, and UNIONS `MAG_AUTO` minus Gaia-derived $r$ is −0.068 (median, $17 < r < 20$).

## Limits

- UNIONS $r$ band only; other bands and surveys need their own loader.
- Expects the directory layout of the UNIONS image-simulation campaign `g2-253-246` under `root`.
- `psf_true` and `psf_model` are the same PSFEx field, so injection tests measurement given the PSF model, not PSF-model error.
- Tile conditions carry no sky-level maps (depth, extinction) or CMB-lensing conditions; `query_sky` raises.
- Unresolved Gaia binaries are single point sources, and point-like detections fainter than Gaia include compact galaxies.
- Not differentiable: these are file readers.
