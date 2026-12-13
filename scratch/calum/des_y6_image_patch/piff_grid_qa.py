"""v15's Piff-failure test on every one of our Piff models of a tile, as pizza-cutter applies it.

pizza-cutter flags a whole CCD epoch when T, measured with adaptive moments on a 128-pixel grid
of the model at the config's colour, is NaN anywhere or strays more than 0.15 arcsec^2 from its
median (des_y6utils.piff.measure_t_grid_for_piff_model, called from
_se_image._compute_bad_piff_model_delta_flag). This records, per CCD epoch, that maximum
deviation, the NaN count and where on the CCD the worst cell is, to see why our models fail
where DES's pass.

usage: python piff_grid_qa.py TILE BAND [NPROC]  -> data/TILE/qa/TILE_BAND_piff_grid.parquet
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import piff
import yaml
from des_y6utils.piff import measure_t_grid_for_piff_model
import os
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

V15 = {"g": {"GI_COLOR": 1.1}, "r": {"GI_COLOR": 1.1}, "i": {"GI_COLOR": 1.1}, "z": {"IZ_COLOR": 0.34}}
GRID, MAX_DT = 128, 0.15


def one(args):
    src, band = args
    t = measure_t_grid_for_piff_model(piff.read(src["piff_path"]), V15[band], grid_size=GRID, seed=1)
    med = np.nanmedian(t)
    dev = np.abs(t - med)
    iy, ix = np.unravel_index(np.nanargmax(dev), dev.shape) if np.isfinite(dev).any() else (-1, -1)
    return dict(expnum=src["expnum"], ccdnum=src["ccdnum"], T_med=med, max_abs_dT=np.nanmax(dev),
                n_nan=int((~np.isfinite(t)).sum()), worst_x=(ix + 0.5) * GRID, worst_y=(iy + 0.5) * GRID,
                flagged=bool((~np.isfinite(t)).any() or np.nanmax(dev) > MAX_DT),
                image_flags=src["image_flags"])


if __name__ == "__main__":
    tile, band = sys.argv[1:3]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    info = yaml.safe_load(open(f"{DATA}/{tile}/info/{tile}_{band}_info.yaml"))
    srcs = [s for s in info["src_info"] if s.get("piff_path")]
    with Pool(nproc) as p:
        rows = p.map(one, [(s, band) for s in srcs])
    d = pd.DataFrame(rows)
    d.to_parquet(f"{DATA}/{tile}/qa/{tile}_{band}_piff_grid.parquet")
    print(band, "models", len(d), "flagged", int(d.flagged.sum()), "NaN-flagged", int((d.n_nan > 0).sum()))
    print(d.sort_values("max_abs_dT", ascending=False).head(12).to_string())
