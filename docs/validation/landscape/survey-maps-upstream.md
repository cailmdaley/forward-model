# Upstream candidates found while building `skymaps`

Notes only; nothing has been filed.

## hpgeom: a degenerate polygon covers the whole sphere

`hpgeom.query_polygon` (1.7.1) given four identical vertices (all `ra = dec = 0`) returns every pixel of the sphere instead of raising, as it does for other invalid polygons.
Found because 256 z-band rows of the Legacy Surveys DR9 MzLS table `ccds-annotated-mosaic-dr9.fits.gz` pass `ccd_cuts == 0` but have `annotated == False` and zero corner coordinates; rasterising them gave 256 full-sky "CCDs" (12,582,912 pixels each at nside 1024).
HealSparse `Polygon` and `decasu` call the same function, so either would silently turn such a row into an all-sky exposure.
Reproduce: `hpgeom.query_polygon(1024, [0, 0, 0, 0], [0, 0, 0, 0], nest=True, return_pixel_ranges=True)`.

## Legacy Surveys DR9: unannotated CCDs pass `ccd_cuts`

The 256 MzLS rows above have `ccd_cuts == 0` (the documented "use this CCD" selection) yet no corners or annotations.
`narcissus.surveys.legacy_surveys.read_legacy_ccds` drops them by also requiring `annotated`.

## healsparse 1.16.0: `cat_healsparse_files` fails with its default `nside_coverage_out`

With `rustfits` installed (`in_memory=False`) and `nside_coverage_out=None`, `cat_healsparse_files` compares `nside_coverages[index] < nside_coverage_out` and raises `TypeError: '<' not supported between instances of 'int' and 'NoneType'`; the docstring says `None` means the first map's coverage resolution, but that default is never assigned. Without `rustfits` it raises instead because spooling needs `rustfits`.
`decasu` (main, 0.8.1.dev22) calls it with the defaults in `HealpixConsolidator`, so every multi-region `decasu` run fails at the final consolidation step with healsparse 1.16.0. For the benchmark we passed `nside_coverage_out=config.nside_coverage` in our local copy of `decasu/healpix_consolidator.py`.

## astropy IERS downloads stall `decasu` on offline nodes

`decasu`'s local-sidereal-time step triggers astropy's IERS table download; on a compute node without internet each attempt waits for a timeout. The benchmark sets `auto_download = False` in an astropy config (`XDG_CONFIG_HOME`) so `decasu`'s wall time is not inflated by network timeouts.

## healsparse 1.16.0: `make_uniform_randoms_fast` never draws the last sub-pixel

`make_uniform_randoms_fast` picks a sub-pixel with `rng.randint(0, high=2**bit_shift - 1)`; `randint`'s `high` is exclusive, so the last of the `2**bit_shift` sub-pixels of every map pixel is never used. The effect on uniformity is one part in `2**bit_shift` (about $2\times10^{-7}$ for an nside-4096 map), negligible in practice; `high=2**bit_shift` is the fix. The function also requires a legacy `np.random.RandomState` (it calls `randint`), so passing a `np.random.Generator` fails.
