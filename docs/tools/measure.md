# `measure`: survey measurement codes and truth matching

## What it does

`narcissus.measure` runs a survey's own measurement codes on images (real or with injected sources) and matches what they find back to the truth.
It does not reimplement any measurement: it calls the code the survey uses, inside the survey's pinned Apptainer container, stages every intermediate file in node-local `$SLURM_TMPDIR`, and converts the output into a [`MeasuredCatalog`](contracts.md).

- **`run_sextractor`** runs SExtractor alone on a coadd with the UNIONS configuration, optionally writing the segmentation map. It returns detections, fluxes, sizes and flags, with no shapes. It is the fast path: about 22 s for a UNIONS tile.
- **`run_shapepipe`** runs the UNIONS v2 ShapePipe workflow on one tile (SExtractor detection, PSFEx PSF models with the `default_0p7.psfex` configuration, ngmix metacalibration shapes, `uberseg` neighbour masking). It returns shapes, metacalibration flags and PSF moments. It is the slow path: about 22 min a tile on 48 cores.
- **`run_metadetect_cell` / `metadetect_results_to_measured_catalog`** (`measure.metadetect`) wraps DES Y6 / UNIONS cell-coadd `metadetect` runs (including `capped_recon_psf` for elongated PSFs and `patch_piff_header_wcs_loader` for `des-pizza-cutter` with header TPV WCS) and converts all five shear steps into a [`MeasuredCatalog`](contracts.md) with `mdet_step`, `ra_noshear`, `dec_noshear`, `mfrac`, and nanomaggy fluxes.
- **`run_tractor_stamp` / `tractor_sources_to_measured_catalog`** (`measure.tractor`) wraps `legacypipe` detection and `one_blob` Tractor multi-band model fitting on multi-exposure stamps, converting fitted fluxes, circularized `hlr_obs`, and reduced-shear shapes into a `MeasuredCatalog`.
- **`run_genshear` / `psf_matched_detect`** (`measure.genshear`) wraps `genshear`'s exact Stein-response shear estimators into `MeasuredCatalog` (carrying `r11`, `r22`, `r12`, `r21`) and provides a self-contained NumPy/SciPy PSF-matched linear filter detector.
- **Size-split shear calibration & smooth Stein windows** (`measure.size_split`): provides exact per-size-half metacalibration response (`compute_metacal_response`, `decompose_size_split_selection_response`, `calibrate_paired_size_split`) and drop-in smooth Stein window specifications and paired-shear `m`/`c` calibration for `genshear` (`SmoothSizeSplitSpec`, `smooth_window_weight`, `evaluate_smooth_size_split_weights`, `calibrate_genshear_paired_size_split`). Checked on strictly mock UNIONS $r$-band `narcissus.population` image simulations (`4,000` 90° pairs/arm, `scripts/calibrate_genshear_sizesplit_strata.py`): across faint (`10–22`) vs bright (`22–500`) SNR, good (`0.55″`) vs poor (`0.85″`) seeing, and isolated vs `65 arcmin⁻²` blended fields, every stratum is consistent with zero `Δm = m_large - m_small` within `1.24σ`, while injecting real MegaCam raw PSFEx `dT/T` residuals induces a CRN differential shift `δ(Δm) = +0.0084` (isolated) / `+0.0143` (blended) that Delta Burst 4's size-only static template collapses to `-0.0021` / `-0.0006` (`24×` reduction in blended fields).
- **`match`** joins a `TruthCatalog` to a `MeasuredCatalog` into a [`MatchedTable`](contracts.md) with one row per truth object, detected or not. In the default `mode="assignment"` it finds the one-to-one pairing within 0.5 arcsec that minimises the total magnitude difference (the Hungarian algorithm on each connected group), with an explicit cost of 1 mag for leaving an object unmatched, and labels friends-of-friends blend groups as isolated, merged or shredded. In `mode="segmap"` it matches through the segmentation map instead and records companion objects. Given the catalogue measured on the same images before injection (`baseline_real_cat`), it flags injected objects with a real source within 1.5 arcsec (`has_real_within_1p5`) and classifies `INJECTED_DOMINATES` vs `REAL_DOMINATES` by comparing total truth flux against total real flux (`flux_<band>`), while still raising `REAL_NAN_APERTURE` when a nearby real source has invalid aperture photometry.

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

The single-tile checks were run on UNIONS tile `253.246`, and the end-to-end real-sky Balrog matching and shear-recovery checks were run across 20 interior `g2-253-246` tiles (179,790 injected SKiLLS galaxies against 691,750 real UNIONS detections across 4 paired shear arms `1p2z/1m2z/1z2p/1z2m`, `shear_positions=False`) on Nibi.
The matcher's unit tests are in `tests/test_slice1_measure.py`.

| What | Reference | Agreement |
|---|---|---|
| Repeated SExtractor and ShapePipe runs on the real tile | each other | bit-identical |
| SExtractor adapter against ShapePipe's own detection | the same tile | the same 37,327 detections (33,541 with SExtractor `FLAGS == 0`) |
| ShapePipe output on the real tile | expectations for UNIONS | 98.94% with `mcal_flags == 0`; median PSF size $T$ = 0.2453 arcsec²; weighted mean $e$ = (−0.00089, +0.00033) |
| Real-sky Balrog 20-tile isolated injections (`r_real > 1.5"`, 27,250 WL galaxies) | synthetic isolated grid (`+3.57±5.34×10⁻³`) | $m_{\mathrm{iso}} = +5.20\pm11.27\times10^{-3}$ (consistent with zero bias) |
| Real-sky Balrog radial transition across `1.5"` (`has_real_within_1p5`) | unsheared real-neighbor blend physics | $m_{\mathrm{iso}} = -570\pm59$, $-524\pm39$, $-185\pm37\times10^{-3}$ inside `0–0.5"`, `0.5–1.0"`, `1.0–1.5"` vs $+23\pm29$ (`1.5–3.0"`) and $+2.1\pm11.8\times10^{-3}$ (`>3.0"`) |
| Real-sky Balrog full matched sample (30,205 WL galaxies, `MASK_4_Stars` / full `v2` masks) | `MultiBand_ImSim` constant-shear blended (`-16.57±3.82×10⁻³`) | $m_{\mathrm{iso}} = -41.02\pm10.18\times10^{-3}$ (`-41.27±10.36` full `v2` masks); stable to $0.01\times10^{-3}$ between `unmatched_cost=1.0` and `1.5`; difference ($-24.5\pm9.5\times10^{-3}$) measures unsheared-neighbor diagonal vs constant-shear response plus +25.3% higher real-sky WL density |
| Injected objects with a real source within 1.5 arcsec (20 tiles, 179,790 truth objects) | random-position Poisson expectation (7.36%) | 13,220 objects, 7.35% (9.77% among WL-selected detections due to blend selection boost) |
| Hungarian matching | hand-built cases | minimises the summed $\lvert\Delta m\rvert$; respects the unmatched cost; handles RA = 0/360 |
| Blend groups, outer join, segmentation-map mode, two-radius flags | hand-built cases | the expected flags and rows, including truth objects that were never injected |
| `run_metadetect_cell` (standard `fitgauss` + `recon_cap=1.4`) on real MegaCam tile `CFIS.181.308.r` (512×512 cutout, empirical 14-star PSF; `scripts/validate_measure_real_unions.py`) | Real UNIONS SExtractor `CFIS.181.308.r.cat` (66 sources in cutout) | 406 rows across all 5 shear steps, 63 clean `noshear` detections (both modes); 50/63 (79.4%) matched within 0.75″ (median offset 0.057″), log-S/N correlation 0.975, median `psf_T` = 0.428 arcsec² |
| `psf_matched_detect` + `run_genshear` (`moments` & `gaussfit`, 75×75 cutouts) on `CFIS.181.308.r` | Real SExtractor `CFIS.181.308.r.cat` & `metadetect` on the same cutout | `psf_matched_detect` finds 65 sources, 59/65 (90.8%) matched to SExtractor (median offset 0.096″, log-S/N $r = 0.979$); `run_genshear` returns 25/25 unflagged objects with log-S/N $r = 0.993$ (`moments`) / $0.996$ (`gaussfit`) vs `metadetect`, $r(e_1) = 0.960$ (`moments`), and selected-galaxy Stein response $R_{11}/R_{22} = 0.76/0.90$ (`gaussfit`) |
| `fit_tractor_stamp` + `tractor_sources_to_measured_catalog` on `CFIS.181.308.r` (128×128 sub-cutout inside `legacypipe_DR10.0.1.sif`) | Real UNIONS SExtractor `CFIS.181.308.r.cat` | 3/3 fitted sources matched (100%), median astrometric offset 0.038″, median $\Delta m = -0.163$ mag, clean `MeasuredCatalog` conversion |

No figure yet.

## Limits

- UNIONS only: the configurations, container and workflow are the UNIONS v2 ones. You supply the ShapePipe checkout (`shapepipe_repo`), its Snakemake environment (`snakemake_env`), the container (`container=` or `$SP_CONTAINER`) and, for real data, `masks_dir`.
- Not differentiable: these are external codes.
- No AnaCal adapter yet (see [the design](../design.md)); `metadetect`, `Tractor`, and `genshear` execution require those external packages in the environment, while their catalogue converters and `psf_matched_detect` run with core dependencies only.
- `run_shapepipe` is a narrow wrapper of one workflow configuration; it does not expose ShapePipe's internals.
- Single-arm Balrog matching against unsheared real neighbours measures the diagonal shear response $R_{\alpha\alpha} - 1$ rather than constant-shear $\sum_\beta R_{\alpha\beta} - 1$; use [`blending`](blending.md) or full-scene synthetic runs to separate off-diagonal cross-redshift blending.
