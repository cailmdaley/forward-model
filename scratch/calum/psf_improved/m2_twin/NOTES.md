# M2 (genshear Moments) on the g2c25 twin: working notes

Branch M2 of `/project/6001537/cmurray/psf_lead/deep/BRANCHES.md`. Simulation only, nothing unblinded.
Last updated 2026-12-12, about 20:00 EST.

## Code (all in this folder)
- `genshear_ab77986/`: genshear pinned with `git archive ab77986` from `/scratch/cmurray/mdet/wt`. Its `genshear/` was clean
  against that commit. `common.py` puts it ahead of the venv's editable install on `sys.path`.
- `common.py`: paths, the pre-cut, PSFEx read and evaluation (a copy of ShapePipe `native_psf_stamps`), and the true noise rms table `ccd_rms.npz`
  (from the twin's `ccds.parquet`, read with the `arrow` module).
- `run_tile.py <task|-> [arms]`: task = sim_index*25 + tile_index, with sims ordered 1z2z,1p2z,1m2z,1z2p,1z2m. It cuts 75-px stamps from the sim
  exposures and runs genshear Moments, Selection(snr=(10,500), size=(s,9)), for s in 0.707, 0.5, 0.4, 0.3, for each arm. Outputs that already exist are skipped.
- `job.sh`: environment (StdEnv/2023, python/3.11.5, genshear venv, JAX on CPU). Submit with `~/bin/sbatch-fair`.
- `analyze.py`: m and c from the ±g pairs, with g = solve(sum Rw, sum w e) per sim, and a delete-one-tile jackknife (each tile removed from all sims
  and both arms). It also gives paired stamp−released, paired cut−0.707, metacal on the same objects, genshear−metacal, and the information ratio.
  Writes `out/m2_twin.json`.
- `magbins.py`: the faint-end side request. Gives m, sum w and the one-point alpha in magnitude bins (15-22-23-24-24.5-30), on both MAG_AUTO and the truth
  MAG_R of the nearest truth galaxy, at s>0.707 and s>0.4, per arm. Writes `out/m2_twin_magbins.json`.
- `pilot_check.py <arm> <tile>`: one-tile checks (noise, truth matching, m with an object-level paired error).

## Design choices
- **Noise.** The twin has zero background and white Gaussian noise at the per-(exposure, CCD) rms in `ccds.parquet`
  (`MultiBand_ImSim/unions/twin.py`, rng [seed, exp, ccd]). That noise is the same in all five sims. Sigma is that true rms × FSCALE, and the stamps are ×FSCALE (ZP 30).
  - Verified: the clipped std of the 1z2z pixels divided by the true rms is 1.015-1.025 over 60 CCDs, which is the galaxy contribution.
  - Verified: 1p2z − 1z2z differs by 0.065 ADU rms against an image rms of 31.
- **Objects.** Each sim's own ShapePipe detections. They are identical in both arms; this is asserted for every tile.
  - Pre-cut: FLAGS (bit 16 ignored) ≤ 2, the sp_validation overlap rule over the 25 tiles, N_EPOCH ≥ 2, 15 ≤ MAG_AUTO ≤ 30.
  - The 'mcal' subset also requires the ngmix-ok cuts of `mask_v2.0_im_sim`.
- **Epochs.** Found from geometry: every CCD of the 49 exposures whose pixels contain the object. The mask is the shared flag≠0 | weight≤0, plus off-chip pixels.
- **PSF per arm and per sim**, from that arm's `.psf` files in `exp/*/psf/<exp>.tar`. The PSF gate is ACCEPTED ≥ 22 and CHI2 ≤ 2, as in neon_genshear.
  - released (51 px at 1.0 px sampling): the model grid, centred; the object at its sub-pixel position.
  - stamp (73 px at 0.7 px sampling): ShapePipe `native_psf_stamps` at the object's sub-pixel offset; the object at the stamp centre (as in neon_genshear).
- **Seeds.** 1000003·truth_id + 17, where truth_id is the nearest truth galaxy. A galaxy therefore draws the same symmetrising noise in every sim.
- **Weights.** genshear uses its own w. The metacal comparison here is UNWEIGHTED: R = Rγ + R_S, with R shared between the ± sims.
  - The official metacal m values (DES weights) are in the `*-mbias*` folders.
  - If DES tables are used, the rule is one table per cut, fitted on the summed sheared sims of both arms (`psf_improved/twin/m_grid.py`), not per-sim refits.
    I have not used DES tables.
- **Frame check.** On tile 251.244, genshear e correlates with ngmix g_noshear at r = 0.87 in each component. Same frame and sign, so ngmix
  PSF_ORIG g can be used as e_PSF for alpha.

## Jobs
- Pilot 30232331: tile 251.244, released, 5 sims. COMPLETED: 20-38 min each on 8 cores, MaxRSS 20 GB.
  Tile 251.244 alone, released, s>0.707: m1 = −24.5e-3, m2 = −14.7e-3. The truth-matched paired per-tile error is about ±10e-3, against ±91e-3 unpaired, so the ±g pairing works.
  At 0.4: m1 −4, m2 −17 (e-3). c is about ±2e-3.
- **Production 30234702**: array 0-124%30, both arms, -c 8, 40G, 2h15. Outputs go to
  `/scratch/cmurray/psf_improved/m2_twin/tiles/<arm>/<sim>/gs_<tile>.h5`. Logs: `logs/m2-prod-30234702_<task>.out`.
  Expected cost about 900 core-h; the pilot used about 18.
- If a task fails, resubmit only those indices with the same command (existing outputs are skipped):
  `~/bin/sbatch-fair --array=<ids> -J m2-prod -c 8 --mem=40G -t 02:15:00 job.sh run_tile.py - released stamp`

- 30234702 finished: 123 tasks COMPLETED, 2 FAILED (12, 35). Both failed when `all_world2pix` did not converge for objects far
  from a CCD. Fixed: world2pix is now applied only to objects within 0.2 deg of the CCD centre, which leaves the epochs found unchanged.
  Rerun as **30250078** (tasks 12, 35). 30234702 + pilot used 725 core-h; 30234702 tasks took 1 min to 1h13.
  Bulk output is 1.9 GB.

- Rerun 30250078 COMPLETED; analysis 30250109 ran `analyze.py` and `magbins.py` (log `logs/m2-ana-30250109.out`).
- **DONE.** Total 738 core-h (pilot, production, reruns and analysis). Production wall time was 19:33-23:21 on 12 Dec.

## Results (25 tiles, delete-one-tile jackknife, units of 1e-3; `out/m2_twin.json`, `out/m2_twin_magbins.json`)
genshear Moments, own weights, S/N > 10; 709k objects after the pre-cut in 1z2z (708k also pass the ngmix-ok cuts; 0.15% flagged as having no usable epoch).

| arm | cut | m1 | m2 | c1 | c2 |
|---|---|---|---|---|---|
| released | 0.707 | -21.1 ± 1.8 | -22.3 ± 2.4 | +1.43 ± 0.59 | -0.12 ± 0.66 |
| released | 0.5 | -16.8 ± 1.7 | -20.3 ± 2.4 | +1.32 ± 0.58 | +0.02 ± 0.63 |
| released | 0.4 | -16.7 ± 2.1 | -20.3 ± 2.2 | +1.20 ± 0.59 | +0.17 ± 0.62 |
| released | 0.3 | -15.4 ± 1.8 | -17.7 ± 2.4 | +1.16 ± 0.58 | +0.10 ± 0.64 |
| stamp | 0.707 | -26.2 ± 1.7 | -25.4 ± 2.4 | +1.41 ± 0.57 | -0.11 ± 0.65 |
| stamp | 0.5 | -23.2 ± 1.6 | -23.8 ± 2.4 | +1.29 ± 0.57 | +0.04 ± 0.61 |
| stamp | 0.4 | -23.4 ± 2.0 | -23.8 ± 2.4 | +1.18 ± 0.57 | +0.16 ± 0.61 |
| stamp | 0.3 | -22.6 ± 1.8 | -21.8 ± 2.5 | +1.13 ± 0.57 | +0.10 ± 0.64 |

**Paired stamp − released:**

| cut | m1 | m2 |
|---|---|---|
| 0.707 | -5.17 ± 0.28 | -3.02 ± 0.25 |
| 0.5 | -6.45 ± 0.35 | -3.56 ± 0.30 |
| 0.4 | -6.69 ± 0.32 | -3.50 ± 0.29 |
| 0.3 | -7.28 ± 0.32 | -4.15 ± 0.24 |

The c differences are below 0.05e-3. For comparison, metacal's paired stamp − released (`out/twin/stamp_vs_released.json`) has errors of about ±4e-3.
OPEN: the stamp arm gives a more negative genshear m. Two things differ between the arms here: the PSF model (0.7 px vs 1.0 px) and
how position is handled (an offset-resampled PSF with the object at the stamp centre, vs a centred PSF with the object at its sub-pixel position).
To separate them, run the stamp model centred (offsets=None, object at its sub-pixel position) on tile 251.244 for the 5 sims (about 20 core-h; per-tile paired error about 1.5e-3).

**Paired cut − 0.707:**

| arm | cut | m1 | m2 |
|---|---|---|---|
| released | 0.5 | +4.3 ± 1.0 | +2.1 ± 0.9 |
| released | 0.4 | +4.4 ± 1.6 | +2.1 ± 0.9 |
| released | 0.3 | +5.7 ± 1.2 | +4.7 ± 1.0 |
| stamp | 0.5 | +3.0 ± 1.0 | +1.6 ± 0.9 |
| stamp | 0.4 | +2.9 ± 1.5 | +1.6 ± 0.9 |
| stamp | 0.3 | +3.6 ± 1.1 | +3.6 ± 0.9 |

**metacal on the same objects** (unweighted, R = Rγ + R_S, R shared by the ± pair): m1/m2 =

| cut | m1 | m2 |
|---|---|---|
| 0.707 | -24.3 ± 7.2 | -25.5 ± 6.5 |
| 0.5 | -13.7 ± 6.3 | -17.3 ± 6.6 |
| 0.4 | -12.7 ± 4.9 | -18.7 ± 7.3 |
| 0.3 | -10.6 ± 6.4 | -18.2 ± 6.9 |

genshear − metacal is consistent with zero everywhere, within ±5-8e-3. The worst case is stamp at 0.4, m1 -10.6 ± 4.8.
The official DES-weighted metacal for released at 0.707 is (-16.9 ± 3.9, -20.8 ± 3.5).
Metacal's errors here are about 3× genshear's, because metacal's selection and R are not paired between ±g.

**Information** (1z2z; genshear (ΣRw)²/Σ(we)² against metacal N R²/Σg²):

| cut | released | stamp |
|---|---|---|
| 0.707 | 1.21 | 1.22 |
| 0.5 | 1.18 | 1.19 |
| 0.4 | 1.15 | 1.17 |
| 0.3 | 1.11 | 1.13 |

As n_eff (σ=0.26, 6.25 deg²): genshear 7.1-7.9 per arcmin², metacal 5.9-7.0.

**Faint bins** (side request; `magbins.py`; m in 1e-3; alpha on 1z2z with e_PSF = the arm's NGMIX_G*_PSF_ORIG_NOSHEAR):
- Bins on **MAG_AUTO are biased by migration**: each sim's measured magnitude depends on the shear, and genshear's Rw does not include that.
  Released at s>0.4 gives 24-24.5: m1 +90 ± 18, m2 +116 ± 21; >24.5: m1 about +4000. **Do not use these.**
- **Truth MAG_R** of the nearest truth galaxy (no migration):

  | arm | cut | ≤22 | 22-23 | 23-24 | 24-24.5 | >24.5 |
  |---|---|---|---|---|---|---|
  | released | s>0.4 | -9/-12 | -16/-23 | -29/-28 | +15 ± 15 / -13 ± 13 | +118 ± 79 / +136 ± 74 |
  | stamp | s>0.4 | -13/-14 | -21/-26 | -36/-32 | -1 ± 14 / -16 ± 13 | +96 ± 77 / +117 ± 72 |

  At s>0.707 the pattern is the same. The sum of w in 1z2z is 28k for 24-24.5 and 9k for >24.5 at s>0.4, out of about 248k.
- **alpha by truth bin** (released, s>0.4):

  | bin | alpha1 | alpha2 |
  |---|---|---|
  | 23-24 | +0.11 ± 0.05 | +0.11 ± 0.10 |
  | 24-24.5 | -0.16 ± 0.22 | -0.30 ± 0.37 |
  | >24.5 | -0.65 ± 0.67 | +0.28 ± 1.44 |

  The stamp arm is nearly identical. There is no significant negative faint-end alpha.
  One sim of one field has too little PSF-ellipticity lever arm: alpha errors are ≥0.2 at the faint end.

## Next (not started)
- The centred-stamp test above, to explain stamp − released.
- If faint-end alpha matters, it needs more PSF lever arm. Options: a twin with an injected PSF anisotropy, or alpha estimated as cross-sim differences.

## Separating test (requested 13 Dec; DONE, job 30254748 used 44 core-h; `out/m2_split.json`)
- `run_tile.py` now has ARM_SPEC with two extra arms:
  - stamp_c: the 0.7-px stamp model at zero offset, object at its sub-pixel position.
  - released_o: the 1.0-px released model resampled to the object's offset, object at the stamp centre.
- Production arms are unchanged by this edit.
- Job **30254748**: tile 251.244 × 5 sims (tasks 0,25,50,75,100), both new arms, about 36 core-h.
- Then run `split_test.py`. It pairs all 4 arms with a 5×5 sky-block jackknife and writes `out/m2_split.json`.
- If the split is ambiguous, add tiles. Example, 2 more tiles: tasks t, t+25, ..., t+100 for t = 12, 18.

### Result
Tile 251.244 × 5 sims. Jackknife over 25 sky blocks (5×5); each block is deleted from all sims and arms. Values are m1 / m2 in 1e-3; c is unaffected.

| difference | s>0.707 | s>0.4 |
|---|---|---|
| stamp − released (total) | -5.7±0.9 / -4.9±1.1 | -6.8±1.2 / -2.6±1.1 |
| stamp − released_o (model, both offset) | -0.2±0.2 / +0.5±0.3 | -0.2±0.3 / +0.4±0.4 |
| stamp_c − released (model, both centred) | -4.2±0.2 / -1.4±0.3 | -5.4±0.4 / -1.7±0.4 |
| released_o − released (position, 1.0 model) | -5.5±0.9 / -5.4±1.1 | -6.6±1.2 / -3.0±1.0 |
| stamp − stamp_c (position, 0.7 model) | -1.5±0.9 / -3.5±1.0 | -1.4±1.1 / -0.9±0.9 |

The single-tile total agrees with the 25-tile value (-5.2/-3.0 at 0.707). 0.5 and 0.3 behave the same; see `split_test.py` output.

### Interpretation
- **Neither "model" nor "position" alone carries the shift.** What carries it is whether the PSFEx grid is RESAMPLED with Lanczos3
  (ShapePipe `native_psf_stamps`), versus used as the raw 1.0-px grid.
- Once both models are resampled the same way, they agree (stamp − released_o ≈ 0). Only the released arm uses the raw grid, and every resampled variant gives m about 5e-3 more negative.
- **PSF moments (HSM):**
  - Lanczos3 resampling gives an adaptive T 0.36-0.52% smaller than the raw grid. This holds for released_o, stamp_c and stamp_o, over 6 CCDs.
  - Centroids agree to within 0.007 px; PSF g agrees to 2e-4.
  - The twin's TRUE PSF is the truth PSFEx grid at PSF_SAMP = 1.0, interpolated with Lanczos(15) and drawn no_pixel (`MultiBand_ImSim unions/twin.py`). Drawn at any sub-pixel offset, its T equals the raw grid's T to 1e-4. Lanczos3 offset-resampling of that same truth grid gives T 0.43-0.52% smaller.
  - So on the twin the resampled PSF is too small by about 0.45%. That predicts δm ≈ (T_psf/T_gal)·δT/T ≈ -3 to -6e-3, which matches.
- **Caveat.** This is measured against the twin's PSF convention (a 1.0-px grid plus Lanczos15). Whether Lanczos3 resampling also under-sizes the
  PSF on real data was not tested.
- **Centroid question.** genshear Moments does not iterate a centroid.
  - The Gaussian weight is centred at the supplied position (`centres`) in each epoch.
  - The data are reconvolved by K = Γ/Ψ, so a PSF image shifted by δ shifts the reconvolved galaxy by −δ.
  - A PSF/object centring mismatch therefore WOULD move the reconvolved galaxy off the weight centre, and would matter.
  - Both conventions used here are self-consistent: a centred PSF with the object at its sub-pixel position, or an offset PSF with the object at the stamp centre.
  - The test confirms centring is not the cause: the two offset arms agree, and the residual PSF centroid offsets are under 0.007 px.

## Real-data check: does Lanczos-3 under-size the PSF against real stars? (requested 13 Dec; running)
- **Script:** `real_psf_check.py`, job **30259774** (1 core).
- **Sample:** 10 of the 49 exposures, all CCDs, reserve stars from `full_starcat` (the validation_psf stars, identical in both campaigns).
- **Per arm**, HSM T in sky units at each star:
  - raw: the model grid at its own sampling
  - c: native, centred
  - o: native, offset-resampled
  - plus the star's HSM_T_STAR, and the catalogue HSM_T_PSF as a check that the reproduction is right.
- **Outputs:** `out/real_psf_check.json`, `/scratch/.../m2_twin/real_psf_check_<arm>.npy`.
- **Which PSF ngmix uses for galaxies.** Code at 7a697ea1 (the twin arms; the real campaigns used the container shapepipe-develop-240b37e4 plus the same run keys) and at f97983f8:
  - `psfex_interp.process_me` uses `stamp_off = gal_pos - round(gal_pos)` if `stamp_phase` else None, then `native_psf_stamps`.
  - released (ee368461373a; default.psfex 1.0 px, stamp_phase false): the raw grid, centred, NOT resampled. That is (i).
  - stamp (5f99f071450b; default_0p7.psfex, stamp_phase true): Lanczos-3 resampled to the galaxy's sub-pixel phase. That is (ii). ngmix registers the galaxy against that phase.
  - [CORRECTED by review2] Exposure-level validation keeps STAMP_PHASE False in BOTH campaigns; only the tile (galaxy) path sets it.
    So a catalogue HSM_T_PSF is always the centred stamp T_c; for the stamp campaign that is the 0.7-px model resampled at zero offset.
- **First look** (median over the starcat of exposure 2362093):
  - HSM_T_STAR = 0.28473 arcsec²
  - HSM_T_PSF, released = 0.28489 (+0.06%)
  - HSM_T_PSF, stamp = 0.28397 (−0.27%)

### Result
Median per-star relative T differences, in 1e-3; ± is a bootstrap over stars.
- 10 exposures (every 4th), all CCDs.
- Real data: 3,727 reserve stars (median S/N 146). Twin (1z2z): 12,165 stars.
- T_c and T_o are the native-pixel galaxy PSFs. T_c is centred: for 1.0 px it equals the raw grid, for 0.7 px it is resampled at zero offset. T_o is resampled to the star's offset.

| data | arm | T_o−T_c | (T_star−T_c)/T_c | (T_star−T_o)/T_o | T_star vs T_o by \|offset\| <0.25 / 0.25-0.5 / ≥0.5 |
|---|---|---|---|---|---|
| real | released (1.0 px) | −4.72±0.07 | **−5.06±0.45** | −0.09±0.45 | −3.2±1.0 / −0.4±0.6 / +3.1±1.0 |
| real | stamp (0.7 px) | −0.19±0.04 | −0.60±0.39 | **−0.33±0.40** | −0.1±1.2 / −0.4±0.5 / −0.5±0.8 |
| twin | released | −4.62±0.03 | **−2.35±0.09** | +2.52±0.09 | −1.0 / +2.7 / +5.9 (±0.2) |
| twin | stamp | −0.44±0.01 | +2.13±0.09 | **+2.81±0.10** | +2.0 / +2.9 / +3.3 (±0.2) |

**Bold** marks the PSF that ngmix and genshear actually use for galaxies in that arm: T_c for released, T_o for stamp.

Further rows:
- Real stamp: the raw 0.7-px grid is 2.6e-3 larger than the stars (T_star vs raw: −2.56±0.45).
- Reproduction checks, our T against the catalogue HSM_T_PSF at the same stars:
  - released: 0.00 exactly, so the released galaxy PSF is the raw centred grid.
  - stamp: the catalogue HSM_T_PSF equals the centred resampled T_c exactly. The +0.19e-3 above was measured against T_o; validation does not phase-render (review2).
    My earlier explanation (X_IMAGE vs XWIN) was wrong.

### Interpretation
- **Real data.** The stamp campaign's galaxy PSF (0.7 px, Lanczos-3 resampled to the phase) matches the real stars' T to −0.3±0.4e-3, flat in offset.
  The released campaign's galaxy PSF (raw 1.0-px grid, centred) is 0.5% LARGER than the stars.
  - PSFEx fits its grid through Lanczos-3 resampling (vignet_resample). At 1.0 px the raw grid is therefore not what PSFEx predicts a star looks like, and resampling a 1.0-px grid depends strongly on the offset (−1.4 to −8.1e-3).
  - **On real data, then, Lanczos-3 resampling does NOT under-size the PSF; the released raw grid over-sizes it.**
  - [SUPERSEDED, see the review2 correction below] By the twin's scaling (5e-3 in T ≈ 5/3e-3 in m), the released arm's m would be biased by about +5 / +3e-3 on real data.
- **Twin.** Its stars are drawn as Lanczos(15) of the raw truth grid (the raw-grid convention). Its PSFEx refits land in between:
  - released raw grid +2.4e-3 too large → m too positive
  - stamp T_o −2.8e-3 too small → m too negative
  - Together that is a 5.2e-3 gap in T, which matches the −5.2 / −3.0e-3 stamp−released gap in m.
  - [SUPERSEDED, see below] Interpolating in T, the twin's perfect-PSF m is about 0.54 of the way from stamp to released: roughly (−23.4, −23.8)e-3 at 0.707.
- **So the twin exaggerates the stamp arm's PSF error.** On real data the stamp PSF is the accurate one.
  The twin generator's star and galaxy rendering (raw grid + Lanczos15) differs from how PSFEx models stars (Lanczos-3). Real stars side with Lanczos-3: the twin's PSFs are about 0.5% larger than what a real-data PSFEx model renders.
- **Caveats.**
  - [WRONG, see below] HSM T on stars at S/N ~150 may carry a small noise bias. It is common to both arms, so the arm differences are robust; the absolute star-vs-model values are uncertain at the few-1e-4 level.
    In fact the noise bias is about −1e-3 median and up to −16e-3 at low S/N.
  - 10 of 49 exposures were used.

### Correction from the fresh-context review (`/scratch/cmurray/psf_improved/review2/`: `twin_truth.py`, `tratio.py`, noise-free twin star truth `twin_truth.npy`)
1. **Validation is not phase-rendered.**
   - The stamp campaign's catalogue HSM_T_PSF equals the centred resampled stamp T_c exactly, because exposure validation keeps STAMP_PHASE False.
   - Only the tile path sets STAMP_PHASE, so the galaxy PSF IS phase-rendered (T_o), as stated above.
2. **HSM star T has a noise bias**, by star S/N:

   | S/N | 50-65 | 65-80 | 80-100 | 100-150 | 150-200 | >200 | median |
   |---|---|---|---|---|---|---|---|
   | bias, 1e-3 | −16.5 | −8.0 | −2.9 | −2.1 | −0.8 | −0.3 | −1.0 ± 0.2 |

   - **Corrected, real data:**
     - released galaxy PSF (raw 1.0-px grid): **+2.9 ± 0.5e-3 too large**; per-exposure scatter 0.8e-3.
     - stamp galaxy PSF (T_o): **1.5 ± 0.5e-3 too small**.
   - **Twin, against noise-free star truth:**
     - released raw grid: 1.0e-3 too large.
     - stamp T_o: 4.1e-3 too small.
     - The perfect-PSF twin m is therefore about **(−22.1, −22.9)e-3 at 0.707**, not (−23.4, −23.8).
3. **Projected real-data m from the PSF size error:**
   - released: **+2 to +3e-3**
   - stamp: **−1 to −2e-3**
   - Do not carry the twin's m1 ≠ m2 asymmetry over to real data.

So both campaigns carry a small PSF-size error on real data, of opposite signs; the stamp one is the smaller. The twin exaggerates the stamp arm's error, by about 4e-3 against 1.5e-3 in T.
