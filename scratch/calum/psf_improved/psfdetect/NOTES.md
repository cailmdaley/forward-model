# psf-detect: the river branch with PSF-shaped tile detection (pilot pass, 2026-12-12)

The branch is the stamp arm (PSFEx 0.7 px with the position stamp), with tile detection filtered by a kernel that
carries the PSF's anisotropy. Background: felt finding `round-detection-filter-selects-anti-aligned-noise`.

## Code

- ShapePipe branch `river-psfdetect`, commit `41770709`, on top of f97983f8. It is checked out as a worktree at
  `psfdetect/shapepipe`, so the main clone stays on river-7a697ea1 for the campaigns that use it. Not pushed.
  - `src/shapepipe/modules/psfex_interp_package/detect_kernel.py`: the coadd PSF on a 16x16 grid of tile positions.
    At each point it averages, with equal weights, the PSFEx models of the exposures covering that point. Each model
    is evaluated at the CCD pixel and resampled to tile pixels through the local Jacobians of both WCSs (the CCDs are
    flipped 180 deg relative to the tiles, plus about 1 deg of rotation). Two kinds of kernel: `coadd_psf`, the
    grid-mean coadd PSF cut to 15x15; and `gauss3_psf_e`, a 7x7 Gaussian with 3 px FWHM and the mean PSF's shape.
  - `workflow/scripts/detect_kernel.py`: the CLI tile_detect runs. It reads the merged-header sqlite, the exposure
    list, and the forest's `psfex_runner/output`, and writes `detect.conv` and `logs/detect_kernel.json` (the PSF's
    shape across the tile).
  - Run keys `detect_kernel: coadd_psf|gauss3_psf_e` and `detect_thresh: <float>`, top level, in the same pattern as
    `stamp_phase`. When they are set, tile_detect also takes the forest and the exposures' exp_psf manifests as
    inputs. It runs the kernel builder, then runs SExtractor through node-local copies of config_tile_Sx.ini
    (DOT_CONV_FILE, DOT_SEX_FILE) and default_tile.sex (DETECT_THRESH). Each copy is checked to differ in exactly
    those lines.
  - Refused: `detect_thresh` without `detect_kernel`; a psf_model other than psfex; and `tile_detection:
    unions_catalogue`. The MegaPipe join keeps only the objects that the round-filtered UNIONS catalogue also
    detected, which restores the round selection. On the real tile, coadd_psf at 0.7 pairs only 95.0% of its
    detections within 1 px, so the join's 98% gate would stop the run anyway.
  - astra.yaml: option `psf_matched_tiles` added under `detection.detection_threshold_policy`, not the default.
    test_decisions gives 13 failed / 59 passed both before and after the change, so the failures predate it.
- Verified:
  - With the keys unset, a dry run of the twin's run config gives the same 747 jobs as f97983f8, each with the same
    inputs, shell and resources (`dry/`, compared block by block).
  - With the keys set, only the 25 tile_detect jobs change.
  - A run of the generated tile_detect shell on twin tile 253.246, with node-local inputs, completed in 83 s with
    rc 0 and 28,329 rows (`test_tile_detect.sh`). Its kernel is identical to the pilot's.
  - The `.conv` row convention is right: a kernel with e2 > 0 filters a point source to e2 > 0
    (`conv_orientation.py`).
- Not run: a campaign through `sp run`; the kernel builder on data's header store (exposure names ending in "p" are
  handled, but that path is untested).
- Proposed river changes are in `stages.py.diff`. They add a `detection` stage whose default `round` is left out of
  the cache key, so all 54 existing (region, branch, group) keys stay byte-identical (checked). They also add the
  branch `stamp+psfdetect` (g2c25 key b9a31b82607f at threshold 0.7). deliver.py then needs positional pairing,
  because it asserts that NUMBER is equal across branches.

## Pilot (detection only, SExtractor as tile_detect runs it; `pilot.sh`, `pilot_an.py`, `pilot_diff.py`, `pilot.json`)

Real data is g2c25 tile 253.246 (REAL). The twin is the no-shear sim 1z2z, all 25 tiles (SIMULATED).

**Fidelity.** The round filter at 1.0 reproduces the twin stamp arm's detections exactly: same row counts on the 5
tiles checked. On the real tile, 99.997% of its detections pair with MegaPipe (37,327 against 37,352).

**How the coadd PSF varies across a tile.** Tile-mean |g| is 0.016, about a third of a single exposure's. The
within-tile std of g1 is 0.013 and of g2 0.008, so the variation inside a tile is as large as the mean.
Within-tile variance is 2.6e-4 and between-tile variance 1.3e-4.

Share of the PSF-ellipticity variance (about the patch mean, as alpha is defined) that a constant kernel follows:

| Kernel held constant over | Share followed |
|---|---|
| tile | 0.33 |
| 2x2 cells | 0.52 |
| 4x4 cells | 0.73 |
| 8x8 cells | 0.87 |

Without mean subtraction, a per-tile kernel follows about 0.52. **Per-tile is not enough.** It can remove at most
about a third to a half of the leakage on this patch, assuming the leakage is linear in (A_F - A_PSF). The
survey-wide share of between-tile variance is not known from 25 tiles. A full fix needs the filter to vary on scales
of about 0.13 deg (4x4 cells) or finer. SExtractor takes one filter per image, so the natural next step is a
PSF-matched detection image (the image correlated with the local coadd PSF, interpolated over the grid) used in
SExtractor's dual-image mode with FILTER N. That mode is already supported by sextractor_runner (DETECTION_IMAGE).

**Counts and completeness** (twin, completeness is for r_true 24.5-25.5; spurious means no truth galaxy or star
within 1"):

| Filter, DETECT_THRESH | Twin N | Completeness | Spurious (faint) | Real 253.246 N |
|---|---|---|---|---|
| round 1.0 (released) | 806,425 | 0.315 | 4,277 (3,010) | 37,327 |
| coadd_psf 0.6 | 895,734 | 0.428 | 7,224 | 40,378 |
| coadd_psf 0.7 | 788,376 | 0.304 | 2,343 (1,225) | 34,801 |
| coadd_psf 0.8 | 709,777 | 0.203 | 1,463 | 30,725 |
| gauss3_psf_e 1.0 | 820,208 | 0.331 | 5,073 | 38,097 |
| gauss3_psf_e 1.1 | 752,828 | 0.250 | 3,330 | 34,301 |

- On the twin, coadd_psf matches the round filter's count and its faint completeness at the same threshold,
  DETECT_THRESH of about 0.68-0.69. At that threshold it has about half the spurious detections.
- On the real tile, the count matches at about 0.655. Real coadd noise is correlated, so count does not equal
  completeness there.
- Recommended: `detect_thresh: 0.68` for both arms, which keeps the twin a twin. The real count is then about 4%
  lower than the round filter's.
- Cost: bright completeness (r 22-23) is 0.944 with the 15x15 kernel against 0.955 with the round filter, at every
  threshold. The larger kernel merges about 1% more close pairs.

**Faint-end alignment with the PSF** (SIMULATED):
- Intrinsic-shape selection (truth g_int of detected galaxies with r_true > 24.5) is small and positive for every
  filter: round 1.0 gives +0.010 +- 0.034 and coadd_psf 0.7 gives +0.017 +- 0.039. The parent sample gives
  -0.009 +- 0.015. This does not discriminate between filters, as the finding expected.
- Noise selection, measured with an image-moment proxy u = (M_obs - M_psf)_aniso / T_psf for detections with
  MAG_AUTO 24.5-26. Objects detected by both filters carry identical u, so only the objects one filter alone
  detects differ.
  - coadd_psf 0.7 minus round 1.0, mean-subtracted alpha_u: -0.010 +- 0.042. There is no signal in the variation,
    which is expected given the 1/3 share above and the noise.
  - Mean u2 (the mean PSF is mostly e2, about +0.025): +0.0047 +- 0.0017. The round-only objects have mean u2
    -0.018 +- 0.007, anti-aligned with the PSF. The kernel-only objects have +0.016 +- 0.011.
  - This agrees in sign with the mechanism, about 2.8 sigma on the mean.
  - The proxy is not calibrated to metacal. On the round sample its alpha_u is -0.19 +- 0.09 where ngmix raw alpha
    is -0.016 +- 0.009, so it carries its own baseline. It cannot convert these numbers into an alpha change.
- The real tile's proxy is a single tile with no error estimate. It is not interpretable.
- Assumed, not tested: the coadd-PSF kernel nulls the per-epoch leakage to first order. Metacal deconvolves each
  epoch with its own PSF, and the selected excess, shaped like the coadd kernel, sits in every epoch.

Compute for this pass: about 6 core-hours (pilot 12 min x 16 cores, analysis 3.5 min, test 2 min).

## Price of the full runs

- **Real g2c25 stamp+psfdetect campaign.** The stamp campaign 5f99f071450b took 2 h 38 min on 96 cores, about 252
  core-hours (`river/run.py` default shape: 96 cores, 380 GB, 8 h). psf-detect has a new cache key, so everything is
  rerun. The added costs are small: kernel building plus SExtractor take about 30-80 s per tile on 1 core, and ngmix
  has about 4% fewer objects at 0.68. **About 250 core-hours, about 2.7 h wall** on one 96-core allocation.
  - Needs: the stages.py diff applied, with CODE pointing at the worktree. The run yaml then gets
    `tile_detection: sextractor`, `detect_kernel: coadd_psf` and `detect_thresh: 0.68` from sp_keys.
  - Needs: deliver.py's positional pairing.
  - Without the join, TILE_UNIQUE_ID no longer links to photometry and photo-z. That does not matter for the
    river's statistics.
- **Twin arm, all 5 sims** (needed for m). The stamp arm took about 19.3 h of 96-core allocations: 12 h 00 min,
  1 h 41 min and 5 h 35 min, including restarts, so about 1,850 core-hours. The released arm took about 15 h, about
  1,440 core-hours. **About 1,500-1,900 core-hours, 15-19 h wall** in 2 jobs.
  - Setup: a new output_dir (e.g. `twin/g2c25/psfdetect`) and config `g2c25-psfdetect.yaml` (stamp's, with the
    worktree as shapepipe_repo, plus `detect_kernel=coadd_psf detect_thresh=0.68` in sp_args).
  - Pre-write each `<sim>/sp_run.yaml` with `inputs.masks: /project/def-mjhudson/unions-wl/masks/dr6-2026-09-29`.
    sp_validation's im_shapepipe_config writes no masks key.
- **Twin, the no-shear sim 1z2z only** (enough for alpha and the selection test, not for m): about 1/5 of the
  above, **about 300-400 core-hours, 3-4 h**.

---------------------------------------------------------------------------------------------------------------------
## Pass 2 (2026-12-12 evening): tasks (1) twin no-shear arm per-tile kernel, (2) spatially varying kernel map,
## (3) g,r,i join by position. Budget ~600 core-h. Running log; newest at the bottom.

State at handoff points (keep current):
- Caller applied stages.py diff (psf_improved commit 141664c, detect_thresh 0.68) and launched the REAL g2c25
  stamp+psfdetect campaign: job 30245471 (caller owns it). It snapshots the worktree psfdetect/shapepipe at job start;
  CODE says commit 41770709. DO NOT commit to the worktree (river-psfdetect) until 30245471 AND 30245636 have started
  (sp snapshots at start). Task-2 code is developed in a separate worktree psfdetect/shapepipe-map on branch
  river-psfdetect-map, then fast-forwarded onto river-psfdetect once both jobs run. After that the worktree HEAD is
  past 41770709 and river/run.py's commit assert for stamp+psfdetect fails until CODE is updated (the coadd_psf path
  itself is unchanged).
- Task 1: twin arm config psfdetect/g2c25-psfdetect.yaml (stamp arm's + worktree + detect_kernel=coadd_psf
  detect_thresh=0.68). Output /scratch/cmurray/psf_improved/twin/g2c25/psfdetect/1z2z_skills_river1/ with pre-written
  sp_run.yaml (inputs.masks) and tiles.txt. Job 30245636 (96 c, 380 GB, 10 h):
    ~/bin/sbatch-fair -c 96 --mem=380000M -t 10:00:00 --job-name=twin-sp-psfdetect twin/job_twin.sh \
      psfdetect/g2c25-psfdetect.yaml <output>/1z2z_skills_river1/sp_products/final_cat_1z2z_skills_river1.hdf5
  The target restricts the run to the one sim (dry run: 1 job, im_shapepipe). Log: /scratch/cmurray/psf_improved/
  logs/twin-sp-psfdetect-30245636.log. If it dies mid-sim: do NOT rename tile_vignets manifests after exposures were
  cleaned; restart the sim cleanly (TWIN_UNLOCK=1 for a lock left by a timeout).
  Next once done: an_twin_alpha.py (paired alpha vs the stamp arm's 1z2z, metacal R_gamma+R_S, cuts, jackknife).

### Progress log (pass 2)
- Task 1 analysis code: an_twin_alpha.py (+ an_twin_alpha.sh, sbatch 2 c / 32 GB / <5 min). Definition: alpha =
  pooled Cov(e,p)/Var(p) about the means and s = sum(e p)/sum(p p) (no mean), R = <R_gamma> + R_S (cut re-made on
  1p/1m/2p/2m), alpha_int from truth (0.6" match, stars excluded), alpha_rest = (alpha_meas - R alpha_int)/R; joint
  delete-one-tile jackknife for TEST-REF. Validated on released vs stamp (both round), alpha_released_vs_stamp.json:
  released alpha_cal (0.707, S/N>10) all +0.005 +- 0.028, r>24.5 -0.08 +- 0.34; paired stamp-released all +0.017 +-
  0.007, r>24.5 -0.15 +- 0.17. => the twin's PSF lever arm is small (coadd |g| ~0.016): single-arm faint alpha has
  +-0.2-0.3 calibrated errors; only the paired difference (+-0.03-0.04 raw at r>24.5) can say anything.
- Task 2 code: worktree psfdetect/shapepipe-map, branch river-psfdetect-map (uncommitted edits as of this note):
  detect_kernel.py gains detection_image() (tile x local coadd PSF, bilinear between 16x16 nodes; unit-tested: uniform
  grid = ndimage.correlate to 1e-7; point source takes the kernel's shape); CLI --kind coadd_psf_map --weight --det-out;
  tile.smk: map variant writes the detection image node-local (/local/scratch/sp-detect-<tag><tile>, removed in post),
  sex copy FILTER N + DETECT_THRESH, ini copy adds CFIS_detect as 3rd input and DETECTION_IMAGE = True (dual-image
  mode, tile weight on both); +3000 MB tile_detect memory for map only. Dry runs: unset == f97983f8 and coadd_psf ==
  41770709 block for block (747 jobs); map changes only the 25 tile_detect jobs.
  Pilot job 30246380 (pilot_map.sh: det image + SExtractor dual mode, thresholds 3.5-6.0 filtered sigma, twin 25 +
  real tile; cats/<mode>-<t>-map-<th>.fits, share/share-<t>.npz for the variance followed). Next: pilot_an for map.
- Task 3: photjoin.py (post-step sidecar, mutual NN 0.5" XWIN vs MegaPipe barycentre, keeps all, MP_FLAG 0/1/2,
  TILE_UNIQUE_ID_MP). Real tile pilot (photjoin_real_pilot.fits): round 1.0 control 99.88% matched (99.6% at r<22,
  windowed-vs-barycentre offsets of big objects); coadd_psf 0.7: 98.18% matched; by MAG_AUTO <22 .993, 22-23 .997,
  23-24 .994, 24-24.5 .987, 24.5-25 .974, 25-25.5 .955, >25.5 .926. Next: run on the real campaign's final_cat (30245471).
- Task 2 DONE (pilot): commit 55abd6ad on branch river-psfdetect-map (worktree psfdetect/shapepipe-map), parent
  41770709. DO NOT fast-forward river-psfdetect: caller's decision (2026-12-12) is that it stays at 41770709 so
  stamp+psfdetect stays reproducible; the map stays on river-psfdetect-map and the caller adds it as its own CODE entry
  when its campaign is due. End-to-end tile_detect test on twin 253.246 (test_tile_detect_map.sh, job 30247002): rc 0, 96 s,
  29,904 rows = pilot map-4.5 exactly. Pilot (pilot_map.sh 30246380, 6 min x 16 c; analysis pilot_an_map.sh 30246966,
  pilot_map.json):
  * share of PSF-g variance followed (32x32 reference grid): map 0.86 (residual rms 0.0087) vs per-tile 0.33 (0.016).
  * twin counts: map-4.0 806,613 = round-1.0 806,425; completeness r 24.5-25.5 0.328 vs 0.315 (completeness-matched
    threshold 4.07); spurious 1,609 vs 4,277 (faint 1,000 vs 3,010). map-4.5: 733k, 0.235. map-3.5: 905k, 0.438.
    Real tile: count match at ~3.75 (3.5: 39,825; 4.0: 34,795; round 37,327). Recommended detect_thresh 4.1 (twin
    completeness matched within 2%).
  * bright completeness (r 22-23) 0.944 vs 0.955, as coadd_psf (15x15 kernel merges close pairs).
  * u proxy, map-4.0 minus round-1.0 (paired, tile jackknife): alpha_u +0.009 +- 0.045, slope +0.027 +- 0.039, mean u2
    +0.0017 +- 0.0022: no detectable change at detection-only level (coadd_psf-0.7 gave mean u2 +0.0047 +- 0.0017).
    The proxy is uncalibrated (round: proxy -0.19 vs ngmix raw -0.016); only an ngmix twin arm can measure alpha.
  * PHOTOMETRY SHIFT: on common objects MAG_AUTO is brighter by median 0.021-0.023 mag (coadd_psf) and 0.039-0.047 mag
    (map) than with the round filter, FLUX_RADIUS changes >1% for 82-91%: the isophotes (ANALYSIS_THRESH on the
    filtered image) set the Kron apertures. The v2 selection's 17.5 < MAG_AUTO < 24.7 therefore selects differently;
    cut/bin on the photjoin MegaPipe MAG_AUTO (MP_MAG_AUTO) or on r_true in the twin for a like-for-like comparison.
  * Price of the full twin m arm (5 sims) on coadd_psf_map: as the stamp arm, ~1,850 core-h (1,500-1,900), 15-19 h wall
    on 96 cores in 2 jobs; the map adds ~1 min per tile_detect (125 tile runs, ~2 core-h). No-shear only: ~350 core-h.
- Core-hours used in pass 2 so far: ~4 (map pilot 1.6, analyses ~1.5, tests, alpha test). Twin arm job pending.
- State 2026-12-12 ~22:30: real campaign 30245471 RUNNING (~7.7 h left); twin arm 30245636 PENDING (est. start
  2026-12-13 01:11). Next: (1) when 30245636 finishes, run an_twin_alpha.sh REF=stamp 1z2z final_cat,
  TEST=twin/g2c25/psfdetect/1z2z_skills_river1/sp_products/final_cat_1z2z_skills_river1.hdf5, labels "stamp psfdetect",
  out alpha_stamp_vs_psfdetect.json; report task 1. (2) when 30245471 finishes, run photjoin.py on
  /scratch/cmurray/psf_improved/cache/campaign/b9a31b82607f/products/final_cat_*.hdf5 (caller will cut on
  MP_MAG_AUTO); report match fraction by magnitude.
- photjoin.sh (1 core, 8G, 30 min) wraps photjoin.py with CATDIR /scratch/cmurray/psf_improved/inputs/catalogues (25 g2c25
  tiles only). Tested on hdf5 input with the round campaign 5f99f071450b (job 30247406, 78 s): 99.30-99.90% matched
  per tile (output photjoin/test_5f99f071450b.fits), so the hdf5 path works and the round control is ~99.8%.
  Queued on campaign b9a31b82607f: photjoin with --dependency=afterok:30245471 -> photjoin/photjoin_b9a31b82607f.fits,
  job 30247593, log logs/psfdetect-photjoin-30247593.log. If the final_cat name differs, rerun by hand.
- Task 1 analysis queued: job 30247595 (an_twin_alpha.sh, --dependency=afterok:30245636) stamp vs psfdetect 1z2z ->
  alpha_stamp_vs_psfdetect.json (log logs/psfdetect-alpha-30247595.log). Retest of the script incl. r_true bins on
  released vs stamp: job 30247594 -> alpha_released_vs_stamp_v2.json. If 30245636 fails, 30247595 stays pending
  (DependencyNeverSatisfied): restart the twin cleanly (TWIN_UNLOCK=1, never rename tile_vignets manifests), cancel and
  resubmit 30247595.
- 2026-12-13: campaign 30245471 done. photjoin 30247593 on b9a31b82607f final_cat -> photjoin/photjoin_b9a31b82607f.fits
  (902,701 rows, 25 tiles): matched 89.4-97.1% per tile (round campaign 5f99f071450b control: 99.3-99.9%).
  Caller's new request (top priority, before the map campaign): real_alpha.py / real_alpha.sh -> real_alpha.json: own
  selections, v2 cuts with the MAG cut on MegaPipe MAG_AUTO (photjoin for both branches), R=(R11+R22)/2, tile jackknife
  same tile both, overall, MP mag 23-24/24-24.5/24.5-24.7, S/N 10-15/15-25, round-only/psfdetect-only alpha. Job 30256473.
- real_alpha.json DONE (job 30256473, 3.3 min). Own selections, MP-mag v2, tile jk (25), d = psfdetect - round:
  all: n 240,408 / 225,498; alpha -0.0965+-0.043 / -0.0890+-0.046; d +0.0075+-0.0160; dR +0.0018+-0.0012
  MP 23-24: d +0.022+-0.025; MP 24-24.5: aR -0.201+-0.101, aP -0.118+-0.095, d +0.084+-0.039 (2.2 sigma), dR +0.015+-0.004
  MP 24.5-24.7: d -0.012+-0.182; S/N 10-15: d +0.065+-0.055; S/N 15-25: d -0.003+-0.040
  round-only (n 27,155) alpha -0.165+-0.103 (24-24.5: n 5,137, -1.16+-0.46); psfdetect-only (n 12,245) -0.12+-0.20
  check own MAG_AUTO cut reproduces the mouth (n 240,486/232,714; alpha -0.0951/-0.0973; d -0.002+-0.018).
  MP-mag cut removes 7.2k psfdetect objects (own MAG_AUTO 0.02 brighter) and 1,848 selected psfdetect objects have no
  MegaPipe match (round: 72).
- 2026-12-13: twin arm 30245636 RUNNING since ~02:2x, uses coadd_psf kernel at DETECT_THRESH 0.68 (checked in log); analysis 30247595 waits on it.
- 2026-12-13 caller: map campaign launched (stamp+psfdetect-map, key 221e797d0446, CODE = shapepipe-map @55abd6ad,
  detect_thresh 4.1, job 30262706). Do NOT move river-psfdetect or river-psfdetect-map.
  Scoring rules (lead): full-selection difference; MegaPipe mags on real data, r_true on the twin; R = R_gamma + R_S
  (cuts re-made on 1P/1M/2P/2M); always report round-only and psfdetect-only alpha.
  * real_alpha.py now uses R = R_gamma + R_S (S/N, T/Tpsf and S/N bins re-made per sheared branch); old output kept as
    real_alpha_Rgamma_only.json. real_alpha.sh now takes TEST_KEY OUT LABEL.
    Per-tile rerun: job 30262717 -> real_alpha.json.
    Map: photjoin 30262718 (afterok 30262706) -> photjoin/photjoin_221e797d0446.fits; real_alpha 30262719
    (afterok 30262718) -> real_alpha_map.json. If the final_cat name differs, both stay pending: resubmit by hand.
  * Map twin arm: config g2c25-psfdetect-map.yaml (shapepipe-map worktree, coadd_psf_map 4.1), output
    /scratch/cmurray/psf_improved/twin/g2c25/psfdetect-map/1z2z_skills_river1 (sp_run.yaml pre-written with masks),
    job 30262709 (96 c, 10 h, log /scratch/cmurray/psf_improved/logs/twin-sp-psfdetect-map-30262709.log);
    alpha 30262711 (afterok) -> alpha_stamp_vs_psfdetect_map.json.
- real_alpha.json (R = R_gamma + R_S, job 30262717): d_alpha all +0.0069+-0.0148; MP 23-24 +0.020+-0.023;
  MP 24-24.5 +0.072+-0.033 (aR -0.173+-0.086, aP -0.101+-0.082); MP 24.5-24.7 -0.024+-0.144; S/N 10-15 +0.055+-0.049;
  S/N 15-25 -0.003+-0.036. R 0.694/0.695 (R_S 0.053/0.052). round-only all -0.120+-0.074 (n 27,155), 24-24.5
  -0.572+-0.216 (n 5,137); psfdetect-only all -0.072+-0.122 (n 12,245), 24-24.5 +0.091+-0.199. Only-set R_S is large
  (0.24-0.53: threshold objects), so their raw alpha (alpha*R) is the steadier number. Show: show_real_alpha.py FILE.
