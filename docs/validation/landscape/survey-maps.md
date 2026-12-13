# Survey-property maps: narcissus against decasu, HealSparse and dustmaps

**Headline.** On the same 990 Legacy Surveys BASS r-band CCDs, mapped at nside 32768, [`skymaps`](../../tools/skymaps.md) reproduces `decasu`'s exposure-count, exposure-time, aperture-depth and seeing maps exactly on all 21.5 million pixels (largest difference $4\times10^{-15}$ mag) in 19 s on one core, where `decasu` takes 1,970 s with eight worker processes. For the whole band (66,741 CCDs) at nside 4096, streaming one 54 deg² sky region at a time and writing each region's maps to disk as `decasu` does, narcissus needs 171 s and 1.2 GB on one core against 1,681 s and 0.32 GB per process for `decasu` on eight in the same run. Both codes are now bounded in memory by a sky region; narcissus's one process peaks at 1.2 GB, which includes the Python and JAX runtime (not measured separately), against 0.32 GB for each of `decasu`'s eight.

## The codes

- **[`decasu`](https://github.com/erykoff/decasu)** (main, 0.8.1.dev22), the survey-property map code of DES and Rubin and the public successor of DES's `supreme` (whose repository is not public). It renders each CCD (or amplifier) polygon at a fine nside into a HealSparse bit mask per sky region, then loops over CCDs and pixels to accumulate sums, weighted means, extremes and an aperture limiting magnitude, and writes one file per region and map.
- **[HealSparse](https://github.com/LSSTDESC/healsparse)** 1.16.0, the sparse HEALPix map library both codes use; here its uniform-randoms generators.
- **[`dustmaps`](https://github.com/gregreen/dustmaps)** 1.0.14, the standard query interface to SFD and other dust maps.

`decasu` reads a FITS table of per-CCD rows; we wrote one from the Legacy Surveys DR9 BASS r table with the same CCD corners, noise, zeropoint and seeing narcissus reads (`scripts/bench_skymaps.py`, `write_decasu_input`). Two changes were needed to run `decasu` at all: a one-line patch for a HealSparse 1.16 incompatibility in its final consolidation step, and turning off astropy's IERS downloads, which otherwise stall it on an offline node ([upstream notes](survey-maps-upstream.md)).

## Results

Narval CPU node (AMD EPYC 7532), 8 cores allocated; `decasu` runs 8 worker processes, narcissus 1. Wall times include reading the table, rendering, accumulating and writing each region's maps to disk for both codes (NumPy files for narcissus, HealSparse files for `decasu`), and `decasu`'s final consolidation. Peak memory is the resident set of the largest single process. The node is shared, so wall times vary between runs: over four runs of the whole-band problem `decasu` took 446–1,681 s and narcissus 78–107 s (whole table) or 166–171 s (streamed); the table gives the streamed run and its `decasu` partner, and the whole-table row from an earlier run. Rows in `results/landscape/survey-maps.json`; produced by `sbatch --cpus-per-task=8 --mem=64G slurm/run.sh python scripts/bench_skymaps.py`.

| Problem | Code | Wall time | Peak memory | Accuracy |
|---|---|---:|---:|---|
| 990 CCDs, nside 32768 (69 deg², 21.5 M pixels) | decasu, 8 processes | 1,970 s | 9.5 GB | reference |
| | narcissus, 1 process | 19 s | 6.3 GB | identical on every pixel for all six maps |
| 66,741 CCDs, nside 4096 | decasu, 8 processes | 1,681 s | 0.32 GB | pixel-centre membership at 4096 |
| | narcissus, 1 process, streamed by region (`ccd_coverage_by_region`) | 171 s | 1.2 GB | coverage fractions rendered at 32768 |
| | narcissus, 1 process, whole table (`ccd_coverage`) | 107 s | 6.6 GB | same maps |
| $10^7$ randoms in 839 deg² (nside-4096 footprint) | HealSparse `make_uniform_randoms_fast` | 1.00 s | | sub-pixel centres at nside $2^{23}$ |
| | HealSparse `make_uniform_randoms` | 2.19 s | | exact (rejection), timed on $10^6$ ×10 |
| | narcissus `uniform_randoms` | 0.90 s | | sub-pixel centres at nside $2^{29}$; Poisson counts |
| Full-sky SFD $E(B-V)$, nside 1024, 2×2 sub-pixels | dustmaps `SFDQuery` | 22.3 s | | reference |
| | narcissus `pixel_average(sfd_ebv)` | 22.0 s | | $1.0\times10^{-5}$ mag maximum difference |

![Wall time against each competitor](../../figures/skymaps_landscape.png)

*Wall time of narcissus (one process) and each competitor on the same problem, log scale. The two map problems are where the design differs; randoms and dust are ties.*

**Why narcissus is faster.** Both codes rasterise with the same `hpgeom.query_polygon`. `decasu` expands every polygon into individual fine pixels, sets one bit per CCD in a wide bit mask per region, and then for every CCD tests every pixel of the region for its bit: the accumulation is quadratic, CCDs × pixels per region, which dominates at nside 32768 (30 minutes for the densest region on one worker). narcissus keeps each polygon as runs of consecutive NEST indices, collapses them to (CCD, output pixel, covered fraction) triples, and does each map as one segmented sum, linear in the number of triples. A fully vectorised hierarchical rasteriser written for the comparison (polygon edge tests on pixel bounding circles, refining only boundary pixels) reproduced `hpgeom` exactly but was 2.5–3.3 times slower, so `hpgeom` stays.

**At nside 4096 the two codes define the maps differently**, so the comparison there is of cost, not agreement: `decasu` counts a coarse pixel as covered by a CCD when its centre is inside, narcissus records the covered fraction from a finer rendering. They agree exactly on 69% of pixels (the interiors); along CCD edges and gaps the binary rule changes the exposure count by up to 3.8 and the aperture depth by up to 2.6 mag (99th percentile 0.13 mag). Mapping at nside 32768 and degrading, which `decasu` users do to avoid this, costs about the patch time for each of the 136 nside-8 regions the band touches.

**Memory, and what streaming costs.** The whole band's coverage table is 91 million (CCD, pixel) triples; held at once with the temporaries of the reductions it peaks at 6.6 GB. `ccd_coverage_by_region` builds it one nside-8 region at a time (138 regions, the largest 1.1 million triples), bounding memory by a region as `decasu` does. The price is 60% more time (171 s against 107 s): CCDs that straddle region boundaries are rasterised once per region, and the JAX reductions are dispatched, and compiled for each new shape, per region. That is still ten times less than `decasu` on eight cores.

## Capabilities

| | narcissus `skymaps` | decasu | HealSparse | dustmaps |
|---|---|---|---|---|
| Exposure count, time, weighted means, extremes | yes | yes | — | — |
| Fractional coverage of coarse pixels | yes | no (render fine, degrade) | — | — |
| Point-source depth with the PSF (Gaussian or Moffat NEA) | yes | no (fixed aperture) | — | — |
| Aperture depth (`maglim`), surface-brightness limit | aperture yes; SB no | yes | — | — |
| Gradients of maps w.r.t. per-CCD quantities | yes (JAX) | no | — | — |
| Per-amplifier geometry, bad amplifiers | no | yes (DECam two-amp) | — | — |
| Streak, bleed-trail, saturated-star masks per exposure | no | yes | — | — |
| Airmass, DCR and parallactic angle per pixel from the site | airmass from the table | yes | — | — |
| Time-binned maps, Rubin butler input | no | yes | — | — |
| Synthetic dithered survey with weather | yes | no | — | — |
| Uniform randoms in a footprint | yes (Poisson, weighted) | — | yes | — |
| SFD point queries | yes | — | — | yes |
| Planck, CSFD, Bayestar, Green 2019 and other 2D/3D dust maps | HEALPix ones via `read_healpix_template`; no 3D | — | — | yes |
| Extinction coefficients from bandpasses | yes (F99, differentiable in $R_V$) | — | — | no |

The per-exposure masks and amplifier geometry are `decasu`'s real advantage for production DES and Rubin maps; narcissus applies masks at the map level instead (`bright_star_mask`, `in_pixels`). 3D dust is out of scope for an extragalactic survey's foreground template.
