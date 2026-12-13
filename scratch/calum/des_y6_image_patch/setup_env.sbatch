#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-env
#SBATCH --time=01:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
set -euxo pipefail
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
V=/project/6001537/cmurray/des_y6_redo/image_patch/.venv
[ -d $V ] || virtualenv --no-download $V
source $V/bin/activate
pip install --no-index --upgrade pip
pip install --no-index numpy scipy astropy galsim numba h5py pyyaml click joblib jinja2 requests pandas treecorr matplotlib healpy || true
# ngmix, meds and sxdes are not on PyPI (conda-forge only): install from their GitHub sources
pip install --no-index wheel
# pixmappy declares its licence the PEP 639 way, which needs setuptools >= 77
pip install "setuptools>=77" setuptools_scm cython meson-python meson ninja extension-helpers pybind11 numpy
# meds builds a C extension whose setup.py imports numpy: build against the venv's numpy
pip install --no-build-isolation fitsio esutil sep healsparse hilbertcurve \
  "git+https://github.com/esheldon/ngmix" "git+https://github.com/esheldon/meds" \
  "git+https://github.com/esheldon/sxdes" \
  "git+https://github.com/esheldon/metadetect" \
  "git+https://github.com/esheldon/desmeds" \
  "git+https://github.com/rmjarvis/Piff" "git+https://github.com/gbernstein/pixmappy" \
  "git+https://github.com/beckermr/pizza-cutter" "git+https://github.com/beckermr/pizza-cutter-metadetect"
pip install --no-index pyarrow  # needs: module load gcc arrow/23.0.1
# DES's helpers: v15's Piff-failure mask and the official metadetect cuts. --no-deps because its
# requirements list jax and des-easyaccess, which neither of those modules imports.
pip install --no-deps "git+https://github.com/des-science/des-y6utils@96f87f5c96cb7c7d3f34c376516e09f6b5e8800a"
pip freeze > /project/6001537/cmurray/des_y6_redo/image_patch/env-freeze.txt
python -c "import fitsio, ngmix, metadetect, piff, pizza_cutter, pizza_cutter_metadetect, galsim, des_y6utils; print('imports ok', ngmix.__version__, metadetect.__version__, piff.__version__, galsim.__version__)"
