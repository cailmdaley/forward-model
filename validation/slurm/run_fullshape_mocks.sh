#!/bin/bash
#SBATCH --job-name=narcissus_3d_mocks
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/cmurray/narcissus_fullshape/mocks/slurm_mocks_%j.out

set -euo pipefail

cd /scratch/cmurray/narcissus_fullshape/mocks
export PYTHONPATH=src
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

PY=/project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/python

echo "=== Running pytest tests/test_fullshape_mocks.py ==="
$PY -m pytest tests/test_fullshape_mocks.py -v

echo ""
echo "=== Running validation/validate_fullshape_mocks.py ==="
$PY validation/validate_fullshape_mocks.py

echo ""
echo "=== DONE ==="
