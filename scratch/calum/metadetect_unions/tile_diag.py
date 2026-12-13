"""Per-tile diagnostics of the production run: response, mean shear, and the coadd PSF against v2's PSF.

For each tile: R11, R22 (with selection), raw <g1>, <g2>, mean epochs per cell, and, on objects matched to v2 within
0.5", the correlation and regression slope of metadetect's reconvolved-PSF ellipticity (psfrec_g) against v2's
e1_PSF, e2_PSF. A PSF drawn transposed relative to its image flips e1 and keeps e2; a mirrored one flips e2.

Usage: python tile_diag.py RUNDIR OUT.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import build_cat as BC  # noqa: E402
import compare as C  # noqa: E402


def main():
    rundir, outp = sys.argv[1], Path(sys.argv[2])
    import glob
    files = sorted(glob.glob(str(Path(rundir) / "mdet_*.fits")))
    tiles = [Path(f).stem.split("_", 1)[1] for f in files]
    md, _ = BC.load(rundir, "gauss", tiles)
    v2, _ = C.load_v2(tiles)
    ns = md["noshear"]
    im, _ = C.match(ns["ra"], ns["dec"], v2["RA"], v2["Dec"], 0.5)
    rows = []
    for tk in np.unique(ns["tile"]):
        sel = {t: md[t]["tile"] == tk for t in BC.TYPES}
        for t in BC.TYPES:
            md[t]["w"] = np.ones(len(md[t]["g1"]))
        R = C.response(md, sel)
        m = sel["noshear"]
        mm = m & (im >= 0)
        r = dict(tile=int(tk), n=int(m.sum()), R11=R[0, 0], R22=R[1, 1], R12=R[0, 1], R21=R[1, 0],
                 g1=float(ns["g1"][m].mean()), g2=float(ns["g2"][m].mean()),
                 ne=float(ns["cell_ne"][m].mean()), nmatch=int(mm.sum()))
        if mm.sum() > 100:
            for k in (1, 2):
                a = ns[f"psf_g{k}"][mm]
                b = v2[f"e{k}_PSF"][im[mm]]
                r[f"psf{k}_corr"] = float(np.corrcoef(a, b)[0, 1])
                r[f"psf{k}_slope"] = float(np.polyfit(b, a, 1)[0])
                r[f"psf{k}_md_mean"] = float(a.mean())
                r[f"psf{k}_v2_mean"] = float(b.mean())
        rows.append(r)
    outp.write_text(json.dumps(rows, indent=1, default=float))
    rows.sort(key=lambda r: r["R11"])
    for r in rows[:20] + rows[-5:]:
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
