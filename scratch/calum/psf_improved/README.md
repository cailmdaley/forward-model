# psf_improved: the river

One flow from images to calibrated shapes on fixed test regions. Each choice we have learnt about is a branch, and
every branch is carried to the same delivered numbers at its mouth. Felt fiber:
`unions/.../unions-r-band-psf-lead-unite/build-the-improved-unions-r` (store `/home/cmurray/pando`).

## Layout

- `river/stages.py`: the stages, the named choices at each, the regions, and the branches (one choice per stage).
  `key(region, branch, group)` hashes the region and every choice up to a stage group. Cached products live in
  `/scratch/cmurray/psf_improved/cache/<group>/<key>/` with a `manifest.json`, so a branch that leaves the main
  channel late reuses everything upstream.
- `river/register.py`: registers an existing ShapePipe products directory as a branch's cached campaign. It first
  checks that the run yaml sets that branch's keys, that the tile list is the region's, and that the code commit
  matches.
- `river/deliver.py REGION REF BRANCH...`: the mouth. It writes `out/mouth/<REGION>.json`. Run it with
  `~/bin/sbatch-fair -c 8 --mem=32G -t 1:00:00 river/job.sh deliver.py ...`.
- `regions/`: tile lists.
- Star-only PSF-model stage, run on the 140 packaged exposures of the DES-chain thread: `refit.py` (PSFEx refits:
  r07, p10A, p07A, p07Ap; runs in the ShapePipe container) and `score_exp.py` (moments at held-out stars, plus sample
  A's training stars). `run_exp.sh` runs both, one array task per exposure:
  `~/bin/sbatch-fair --array=1-140 -c 4 --mem=8G -t 1:00:00 run_exp.sh`. Output:
  `/scratch/cmurray/psf_improved/stars/exp-<E>.npz`.
- `river/run.py REGION BRANCH [--submit]`: a branch's real campaign. It builds the run yaml (the region's inputs and
  tiles plus `stages.sp_keys(branch)`), checks that our ShapePipe clone `shapepipe/` is at the branch's commit,
  writes the cache manifest and submits `river/job_campaign.sh` (96 cores, 8 h). For a dry run on the login node,
  activate the smk-env and use `SP_PROFILE=nibi shapepipe/workflow/bin/sp run -c RUN.yaml -n --executor dryrun`.
- The star stage's waterfall: `stack.py` adds moment-space corrections (S static chip template, X exposure offset,
  C per-CCD offset, G Gaussian process, N night-pooled GP), all cross-fitted. `score_stack.py` scores them on
  same-fold pairs. `size_by_mag.py` gives star-minus-model size by magnitude, seeing third, colour half, and rows
  against columns. `run_stack.sh` runs stack then score:
  `~/bin/sbatch-fair -c 8 --mem=48G -t 4:00:00 run_stack.sh`.
- `twin/`: the simulated twin of g2c25, through the sp_validation#528 image-sim workflow (clone at
  `/scratch/cmurray/psf_improved/simsurvey/sp_validation`, image
  `/scratch/cmurray/psf_improved/containers/sp_validation-pr528.sif`). `job_twin.sh CONFIG TARGET` runs one
  target inside an allocation.
  - `g2c25.yaml`: generation (`im_generate_all`).
  - `g2c25-{released,stamp}.yaml`: ShapePipe arms (`im_shapepipe_all`). They run in the real campaign's image, and
    each arm is one `sp_args`.
  - `g2c25-{arm}-mbias.yaml`: m (`im_mbias`).

  The generated images, about 0.5 TB, live in `twin_sims/` on project, because scratch has no room for them.
  They are symlinked from `/scratch/.../twin/g2c25/sims/<branch>/images`.

## Add a branch

1. If it is a new choice, add it under its stage in `STAGES`. Give it a `what` line and, for campaign stages, the
   ShapePipe run-yaml keys it sets (`sp`).
2. Add the branch to `BRANCHES`.
3. If a stage in its campaign group differs from every cached entry, run a campaign. Use a run yaml whose keys come
   from `stages.sp_keys(branch)`, its tile list from the region, and `products_dir` set to the cache entry's
   `products`. Then write its manifest. `river/run.py REGION BRANCH --submit` does all of this.
4. Rerun `deliver.py` with the new branch listed.

## Add a region

A chunked region (`chunks` in its REGIONS entry; p3ab400 is the example) runs one campaign per chunk with
`river/run.py REGION BRANCH --chunk N`; deliver.py, perchip.py and gates.py read every finished chunk.


Add a line to `REGIONS` that points to a tile list. A region with a simulated twin also needs its sim field: the
shared image-sim inputs are under `/project/def-mjhudson/cdaley/unions/data/image-sims/fields/` and are read only.

## Rules

- Never submit a campaign with `OMP_NUM_THREADS` set in your shell: sbatch exports it, GNU `nproc` honours it, and sp
  sizes snakemake by `nproc`. With `OMP_NUM_THREADS=1` the first p3ab400 test chunk ran `--cores 1` on 96 cores for
  5 h per arm (~960 core-hours lost). `job_campaign.sh` now unsets it and logs `job_patch: nproc N`; check that line.
- The released star stage (sp-7a697ea1) vetoes PSF stars with the manual mask (bit 8), not v2.0.0's star-body map: on
  big masked galaxies (M101) whole CCDs lose their stars and the exposure fails. p3ab400 drops those tiles.

- Submit with `~/bin/sbatch-fair`, never bare sbatch.
- Write only here, in scratch and in nearline.
- Never write in `cdaley` directories or push to Cail's branches.
- Nothing unblinded: compute only galaxy-PSF and star-star statistics.
