# `measure`: survey measurement codes and truth matching

`narcissus.measure` runs a survey's own measurement codes on images, real or with injected sources, and matches what they find back to the truth.
It reimplements no measurement: it calls the code the survey uses inside the survey's pinned Apptainer container and converts the output into a [`MeasuredCatalog`](contracts.md).
`run_sextractor` gives detections and photometry for a UNIONS tile in about 22 s; `run_shapepipe` runs the UNIONS v2 ShapePipe workflow (PSFEx, ngmix metacalibration shapes) in about 22 min a tile on 48 cores; adapters for `metadetect`, Tractor and `genshear` cover other surveys' estimators.
`match` joins truth to detections into a [`MatchedTable`](contracts.md) with one row per truth object, detected or not, and labels blends.

## Usage

```python
from narcissus.contracts import TruthCatalog
from narcissus.measure import run_sextractor, run_shapepipe, ShapePipeConfig, match

baseline = run_sextractor("CFIS.253.246.r.fits", "CFIS.253.246.r.weight.fits")  # un-injected tile
measured = run_sextractor(tile.science_path, tile.weight_path, segmap_path="seg.fits")
shapes = run_shapepipe(ShapePipeConfig(tile_id="253.246", tiles_dir=tiles, exposures_dir=exps,
                                       shapepipe_repo=sp_repo, snakemake_env=sm_env,
                                       container=sif, cores=48))

truth = TruthCatalog.read_parquet("truth/tile_truth_noshear.parquet")
matched = match(truth, measured, baseline_real_cat=baseline)        # MatchedTable
```

`tile` is the coadd that [`images.coadd`](images.md) returns.
By default `match` finds the one-to-one pairing within 0.5 arcsec that minimises the total magnitude difference, and labels friends-of-friends groups as isolated, merged or shredded; `mode="segmap"` matches through the segmentation map instead.
Given the catalogue measured before injection, it flags injected objects with a real source within 1.5 arcsec.

## Validation

Single-tile checks use UNIONS tile 253.246; the real-sky injection checks use 179,790 SKiLLS galaxies injected into 20 UNIONS tiles.

| What | Reference | Agreement |
|---|---|---|
| Repeated SExtractor and ShapePipe runs | each other | bit-identical |
| SExtractor adapter | ShapePipe's own detection on the same tile | the same 37,327 detections |
| ShapePipe on the real tile | expectations for UNIONS | 98.94% with `mcal_flags == 0`; median PSF size $T$ = 0.2453 arcsec² |
| Injected objects with a real source within 1.5 arcsec | random-position expectation (7.36%) | 7.35% |
| Shear bias of real-sky injections with no real source within 1.5″ (27,250 galaxies) | the synthetic isolated grid, $+3.57\pm5.34\times10^{-3}$ | $m_{\mathrm{iso}} = +5.20\pm11.27\times10^{-3}$, consistent with zero |
| `run_metadetect_cell` on a cutout of tile `CFIS.181.308.r` | the UNIONS SExtractor catalogue | 79.4% matched within 0.75″; log-S/N correlation 0.975 |

The matcher's unit tests are in `tests/test_slice1_measure.py`; the adapter checks on real data come from `scripts/validate_measure_real_unions.py`.

## Limits

- UNIONS configurations: you supply the ShapePipe checkout, its Snakemake environment, the container and, for real data, the masks.
- `metadetect`, Tractor and `genshear` need those packages installed; there is no AnaCal adapter.
- `run_shapepipe` wraps one workflow configuration and does not expose ShapePipe's internals.
- Injections next to unsheared real neighbours measure only the diagonal shear response; use [`blending`](blending.md) on synthetic scenes for cross-redshift blending.
- Not differentiable: these are external codes.
