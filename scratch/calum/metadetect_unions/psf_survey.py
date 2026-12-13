"""PSFEx ellipticity of every exposure behind a tile list: trailed exposures (|e| ~ 0.3) break metacal's deconvolution.

For each exposure: HSM adaptive-moment e1, e2 and FWHM of its PSFEx model at the centre of three CCDs (0, 18, 35,
spread over the mosaic), and which tiles use it.

Usage: python psf_survey.py TILELIST OUT.json
"""
from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402

import cellcoadd as cc  # noqa: E402


def main():
    import galsim
    tiles = Path(sys.argv[1]).read_text().split()
    use: dict[str, list] = {}
    for t in tiles:
        for e in cc.tile_exposures(t):
            use.setdefault(str(e), []).append(t)
    rows = []
    for k, (e, ts) in enumerate(sorted(use.items())):
        tar = cc.psf_tar(e)
        if tar is None:
            continue
        r = dict(exp=e, tiles=ts, ccd={})
        with tarfile.open(tar) as tf:
            names = {m.name: m for m in tf.getmembers()}
            for ccd in (0, 18, 35):
                nm = f"star_split_ratio_80-{e}-{ccd}.psf"
                if nm not in names:
                    continue
                with fits.open(io.BytesIO(tf.extractfile(names[nm]).read())) as h:
                    b, info = cc.read_psfex(h)
                p = cc.eval_psfex(b, info, 1024.0, 2306.0)
                m = galsim.hsm.FindAdaptiveMom(galsim.Image(p / p.sum(), scale=0.187), strict=False)
                r["ccd"][ccd] = (m.observed_shape.e1, m.observed_shape.e2, 2.355 * m.moments_sigma * 0.187)
        if r["ccd"]:
            es = np.array([np.hypot(a, b) for a, b, _ in r["ccd"].values()])
            r["e_max"] = float(es.max())
            r["e_med"] = float(np.median(es))
            rows.append(r)
        if k % 200 == 0:
            print(f"{k}/{len(use)}", flush=True)
    Path(sys.argv[2]).write_text(json.dumps(rows, default=float))
    e = np.array([r["e_med"] for r in rows])
    print(f"{len(rows)} exposures; |e| percentiles 50/90/99: {np.percentile(e, [50, 90, 99]).round(3)}")
    for thr in (0.1, 0.15, 0.2, 0.25):
        bad = [r for r in rows if r["e_med"] > thr]
        tl = sorted({t for r in bad for t in r["tiles"]})
        print(f"|e| > {thr}: {len(bad)} exposures, {len(tl)} tiles")
    print("histogram |e| (0.02 bins):", np.histogram(e, bins=np.arange(0, 0.5, 0.02))[0].tolist())


if __name__ == "__main__":
    main()
