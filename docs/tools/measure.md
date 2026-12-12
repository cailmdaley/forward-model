# `measure`: survey measurement codes and truth matching

## What it does

`narcissus.measure` runs a survey's own measurement codes on images (real or with injected sources) and matches what they find back to the truth.
It does not reimplement any measurement: it calls the code the survey uses, inside the survey's pinned Apptainer container, stages every intermediate file in node-local `$SLURM_TMPDIR`, and converts the output into a [`MeasuredCatalog`](contracts.md).

- **`run_sextractor`** runs SExtractor alone on a coadd with the UNIONS configuration, optionally writing the segmentation map. It returns detections, fluxes, sizes and flags, with no shapes. It is the fast path: about 22 s for a UNIONS tile.
- **`run_shapepipe`** runs the UNIONS v2 ShapePipe workflow on one tile (SExtractor detection, PSFEx PSF models with the `default_0p7.psfex` configuration, ngmix metacalibration shapes, `uberseg` neighbour masking). It returns shapes, metacalibration flags and PSF moments. It is the slow path: about 22 min a tile on 48 cores.
- **`match`** joins a `TruthCatalog` to a `MeasuredCatalog` into a [`MatchedTable`](contracts.md) with one row per truth object, detected or not. In the default `mode="assignment"` it finds the one-to-one pairing within 0.5 arcsec that minimises the total magnitude difference (the Hungarian algorithm on each connected group), with an explicit cost of 1 mag for leaving an object unmatched, and labels friends-of-friends blend groups as isolated, merged or shredded. In `mode="segmap"` it matches through the segmentation map instead and records companion objects. Given the catalogue measured on the same images before injection (`baseline_real_cat`), it also flags injected objects with a real source within 1.5 arcsec, the Balrog test for whether a detection belongs to the injected or the real object.

## Use it

```python
from narcissus.measure import run_sextractor, run_shapepipe, ShapePipeConfig, match
from narcissus.contracts import TruthCatalog

baseline = run_sextractor("CFIS.253.246.r.fits", "CFIS.253.246.r.weight.fits")  # un-injected tile
measured = run_sextractor(tile.science_path, tile.weight_path, segmap_path="seg.fits")

shapes = run_shapepipe(ShapePipeConfig(tile_id="253.246", tiles_dir=tiles, exposures_dir=exps,
                                       shapepipe_repo=sp_repo, snakemake_env=sm_env,
                                       container=sif, cores=48, ngmix_chunks=32))

truth = TruthCatalog.read_parquet("truth/tile_truth_noshear.parquet")
matched = match(truth, measured, baseline_real_cat=baseline)        # MatchedTable
detected = matched["detected"]; blend = matched["blend_flag"]; near_real = matched["has_real_within_1p5"]
```

`tile` here is the `CoaddSet` that [`pixel.coadd`](pixel.md) returns.
`SExtractorConfig` sets the band, zeropoint, container and SExtractor parameter overrides; `ShapePipeConfig` sets the workflow choices (PSF model, blend handling, detection source) and resources.

## Checked against

The real-tile numbers were measured on UNIONS tile 253.246 on the Nibi cluster and are reported by the implementing worker.
The matcher's unit tests are in `tests/test_slice1_measure.py`.

| What | Reference | Agreement |
|---|---|---|
| Repeated SExtractor and ShapePipe runs on the real tile | each other | bit-identical |
| SExtractor adapter against ShapePipe's own detection | the same tile | the same 37,327 detections (33,541 with SExtractor `FLAGS == 0`) |
| ShapePipe output on the real tile | expectations for UNIONS | 98.94% with `mcal_flags == 0`; median PSF size $T$ = 0.2453 arcsec²; weighted mean $e$ = (−0.00089, +0.00033) |
| Injected objects with a real source within 1.5 arcsec, 8,988-object catalogue from [`sampling`](sampling.md) | the fraction expected for random positions, 7.36% | 686 objects, 7.63% |
| Hungarian matching | hand-built cases | minimises the summed $\lvert\Delta m\rvert$; respects the unmatched cost; handles RA = 0/360 |
| Blend groups, outer join, segmentation-map mode, two-radius flags | hand-built cases | the expected flags and rows, including truth objects that were never injected |

No figure yet.

## Limits

- UNIONS only: the configurations, container and workflow are the UNIONS v2 ones. You supply the ShapePipe checkout (`shapepipe_repo`), its Snakemake environment (`snakemake_env`), the container (`container=` or `$SP_CONTAINER`) and, for real data, `masks_dir`.
- Not differentiable: these are external codes.
- No metadetect, Tractor or AnaCal adapter yet (see [the design](../design.md)).
- `run_shapepipe` is a narrow wrapper of one workflow configuration; it does not expose ShapePipe's internals.
- The matcher has not been checked against another matcher on real injections; its tests use hand-built cases.
