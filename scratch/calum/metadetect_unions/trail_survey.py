"""Trail veto over a run: cells and trails per tile. Usage: trail_survey.py RUNDIR OUT.json"""
import sys, glob, json
from pathlib import Path
sys.path.insert(0, "shims"); sys.path.insert(0, ".")
import numpy as np
from astropy.io import fits
import trails
rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/mdet_*.fits")):
    t = Path(f).stem.split("_", 1)[1]
    with fits.open(f) as h:
        cells = h["CELLS"].data
        keys, segs = trails.trail_cells(h["noshear"].data, cells, 0)
        rows.append(dict(tile=t, cells=int(len(keys)), ncell=int((cells["ne"] > 0).sum()), segs=segs))
fr = np.array([r["cells"] / r["ncell"] for r in rows])
print(f"{len(rows)} tiles; tiles with a trail {int((fr > 0).sum())}; vetoed area {100 * sum(r['cells'] for r in rows) / sum(r['ncell'] for r in rows):.3f}%; max {100 * fr.max():.1f}%")
json.dump(rows, open(sys.argv[2], "w"))
