#!/usr/bin/env bash
#SBATCH --job-name=river-sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/cmurray/psf_improved/logs/%x-%j.log
#
# One ShapePipe campaign (a run yaml) in one allocation, everything node-local.
#
#   ~/bin/sbatch-fair river/job_campaign.sh RUN.yaml (river/run.py writes RUN.yaml and prints this) [sp/snakemake args]
#
# Sizing: one tile (~8 exposures) is ~10-12 core-hours (smk-b01: 144 cores,
# 2h09 for 25 tiles / 42 exposures). 32 cores / 128 GB / 3 h covers one tile;
# for the 12-tile patch use the whole-node-ish shape, e.g.
#   ~/bin/sbatch-fair --cpus-per-task=96 --mem=380000M --time=4:00:00 job_patch.sh RUN.yaml
# (command-line options override the #SBATCH lines). Size memory for the
# widest rule's third attempt: tile_vignets asks 32 GB x attempt.
#
# What goes where:
#   $SLURM_TMPDIR/sp/work   outputs.run_dir (exposure stores ~7 GB each, tile
#                           dirs) -- replaced here, whatever the yaml says
#   $SLURM_TMPDIR/sp/state  snakemake state + code snapshot (SP_STATE_DIR)
#   $SLURM_TMPDIR/tile-store  vignette stores (sp --in-allocation)
#   outputs.products_dir    final_cat per tile, PSF tar per exposure, index,
#                           merged catalogues, and joblogs/<jobid>.tar.gz (all
#                           rule logs, manifests, the snakemake log, the run
#                           config and snapshot.json of this job)
# Slurm deletes $SLURM_TMPDIR at job end. A resubmission starts from the
# products only: finished tiles are not redone, unfinished ones restart.
set -euo pipefail

RUN_YAML="$(realpath "${1:?usage: job_patch.sh RUN.yaml [sp args]}")"; shift
PATCH=/project/6001537/cmurray/is_it_all_psfex/patch   # for its smk-env venv, read only
# The ShapePipe clone: run.py sets SP_CLONE to the branch's code (stages.CODE), so two branches at different commits
# can wait in the queue together; sp snapshots the clone when the job starts, not when it is submitted.
CLONE="${SP_CLONE:-/project/6001537/cmurray/psf_improved/shapepipe}"
SP="$CLONE/workflow/bin/sp"
CONFIG_YAML="$CLONE/workflow/config.yaml"

module load python/3.12.4 apptainer/1.4.5
export SP_SNAKEMAKE_ENV="$PATCH/smk-env"
export SP_PROFILE=nibi
source "$SP_SNAKEMAKE_ENV/bin/activate"

TMP="$(realpath "$SLURM_TMPDIR")"
WORK="$TMP/sp"
mkdir -p "$WORK"
export SP_STATE_DIR="$WORK/state"

# The run config the campaign sees: the given yaml with run_dir node-local.
python - "$RUN_YAML" "$WORK/run.yaml" "$WORK/work" <<'PY'
import sys, yaml
src, dst, work = sys.argv[1:4]
cfg = yaml.safe_load(open(src))
cfg.setdefault("outputs", {})["run_dir"] = work + "/$run"
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY
cfg() { python "$(dirname "$CONFIG_YAML")/scripts/run_config.py" "$CONFIG_YAML" "$WORK/run.yaml" "$1"; }
PROD="$(cfg outputs.products_dir)"
RUN_DIR="$(cfg outputs.run_dir)"
mkdir -p "$PROD/joblogs"
cp "$RUN_YAML" "$PROD/joblogs/$SLURM_JOB_ID.run.yaml"

save_logs() {
  local rc=$?
  ( cd "$TMP" && find "sp/work" \( -path '*/logs/*' -o -path '*/manifests/*' -o -name '*.tsv' \) -type f 2>/dev/null
    cd "$TMP" && find "sp/state/.snakemake/log" "sp/state/code/snapshot.json" "sp/run.yaml" -type f 2>/dev/null
  ) > "$WORK/savelist" || true
  tar -C "$TMP" -czf "$PROD/joblogs/$SLURM_JOB_ID.tar.gz" -T "$WORK/savelist" 2>/dev/null || true
  echo "job_patch: rc=$rc; logs in $PROD/joblogs/$SLURM_JOB_ID.tar.gz"
  df -h "$TMP" | tail -1
}
trap save_logs EXIT

# sp snapshots the clone's working tree, src/ included: say if it is dirty.
git -C "$(dirname "$SP")/../.." status --porcelain -- src workflow profiles scripts | sed 's/^/job_patch: DIRTY /' || true
git -C "$(dirname "$SP")/../.." log -1 --format='job_patch: clone at %h %s' || true
echo "job_patch: $RUN_YAML -> run_dir $RUN_DIR, products $PROD, on $(hostname), $(nproc) cores"
# Exposure stores are deleted by clean_exposure as soon as their tiles have
# their stamps; watch node-local disk anyway.
( while sleep 600; do echo "job_patch: $(date +%T) $(du -sh "$TMP" 2>/dev/null | cut -f1) in \$SLURM_TMPDIR"; done ) &

# sp sizes snakemake by nproc, and GNU nproc honours OMP_NUM_THREADS: an inherited OMP_NUM_THREADS=1 ran the first
# p3ab400 test chunk with --cores 1 on 96 cores (jobs 30233275, 30236607). sp sets thread limits per rule itself.
unset OMP_NUM_THREADS
echo "job_patch: nproc $(nproc)"
"$SP" run --in-allocation -c "$WORK/run.yaml" "$@"
