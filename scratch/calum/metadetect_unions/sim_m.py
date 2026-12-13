"""Multiplicative and additive bias of metadetection from the paired simulations (sim.py, run_tile.py --sim).

Estimator (Pujol et al. 2019 style, as DES Y6): for each arm s in {+, -} (true g1 = +-0.02, g2 = 0),
    R11_s = (<g1>_1p - <g1>_1m) / 0.02,   <g1>_s from noshear,
    m = (<g1>_+ - <g1>_-) / (R11_+ + R11_-) / 0.02 - 1,    c2 = (<g2>_+ + <g2>_-) / 2 / R22.
Means are unweighted over the selected objects of build_cat (no masks: the scene is synthetic), with the same
cuts as the data. Errors: delete-one jackknife over blocks of 8 x 8 cells.

Usage: python sim_m.py SIMDIR [--model gauss]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402

import build_cat as BC  # noqa: E402

SHEAR, STEP = 0.02, 0.01


def vetoed_cells(h, arm, model, tkey, trail=True, gveto=True):
    """The cells build_cat.load would drop in one arm: trails (from that arm's noshear) and the |g| > 0.95 veto
    (union over that arm's five types). Each arm is vetoed from its own catalogue, as data would be."""
    bad = set()
    if trail and f"{arm}_noshear" in h and h[f"{arm}_noshear"].data is not None:
        import trails
        bad |= set(trails.trail_cells(h[f"{arm}_noshear"].data, h["CELLS"].data, tkey)[0].tolist())
    if gveto:
        for t in BC.TYPES:
            name = f"{arm}_{t}"
            if name not in h or h[name].data is None or len(h[name].data) == 0:
                continue
            d = h[name].data
            d = d[BC.select(d, model)]
            big = np.hypot(d[f"{model}_g_1"], d[f"{model}_g_2"]) > BC.VETO_G
            k = tkey * 1_000_000 + d["cell_i"][big].astype(np.int64) * 1000 + d["cell_j"][big]
            u, n = np.unique(k, return_counts=True)
            bad |= set(u[n >= BC.VETO_N].tolist())
    return np.array(sorted(bad), np.int64)


VETO = dict(trail=True, gveto=True)
NVETO: dict = {}
UNION = False


def sums(files, model):
    """Per (block, arm, type): sum g1, sum g2, count."""
    acc = {}
    for f in files:
        tile = Path(f).stem.split("_", 1)[1]
        tkey = int(tile.replace(".", ""))
        with fits.open(f) as h:
            bads = {arm: vetoed_cells(h, arm, model, tkey, **VETO) for arm in "pm"}
            if UNION:
                # the same cells dropped in both arms: no veto noise in the pairing, but no veto selection bias either
                u = np.union1d(bads["p"], bads["m"])
                bads = {"p": u, "m": u}
            for arm in "pm":
                bad = bads[arm]
                NVETO[(tile, arm)] = len(bad)
                for t in BC.TYPES:
                    name = f"{arm}_{t}"
                    if name not in h or h[name].data is None or len(h[name].data) == 0:
                        continue
                    d = h[name].data
                    d = d[BC.select(d, model)]
                    if len(bad):
                        d = d[~np.isin(tkey * 1_000_000 + d["cell_i"].astype(np.int64) * 1000 + d["cell_j"], bad)]
                    blk = (d["cell_i"] // 8) * 1000 + d["cell_j"] // 8
                    key = np.array([f"{tile}:{b}" for b in blk])
                    g1, g2 = d[f"{model}_g_1"], d[f"{model}_g_2"]
                    for k in np.unique(key):
                        m = key == k
                        a = acc.setdefault(k, {})
                        a[(arm, t)] = (g1[m].sum(), g2[m].sum(), m.sum())
    return acc


def estimate(acc, keys):
    tot = {}
    for k in keys:
        for at, v in acc[k].items():
            s = tot.get(at, (0.0, 0.0, 0))
            tot[at] = (s[0] + v[0], s[1] + v[1], s[2] + v[2])

    def mean(arm, t, comp):
        s = tot[(arm, t)]
        return s[comp] / s[2]

    R11 = {a: (mean(a, "1p", 0) - mean(a, "1m", 0)) / (2 * STEP) for a in "pm"}
    R22 = {a: (mean(a, "2p", 1) - mean(a, "2m", 1)) / (2 * STEP) for a in "pm"}
    m = (mean("p", "noshear", 0) - mean("m", "noshear", 0)) / (R11["p"] + R11["m"]) / SHEAR - 1
    c2 = 0.5 * (mean("p", "noshear", 1) + mean("m", "noshear", 1)) / (0.5 * (R22["p"] + R22["m"]))
    c1 = 0.5 * (mean("p", "noshear", 0) + mean("m", "noshear", 0)) / (0.5 * (R11["p"] + R11["m"]))
    return np.array([m, c1, c2, 0.5 * (R11["p"] + R11["m"]), 0.5 * (R22["p"] + R22["m"]),
                     tot[("p", "noshear")][2]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("simdir")
    ap.add_argument("--model", default="gauss")
    ap.add_argument("--no-veto", action="store_true", help="neither the trail nor the |g| cell veto")
    ap.add_argument("--glob", default="sim_*.fits")
    ap.add_argument("--out", default="sim_m.json")
    ap.add_argument("--veto-union", action="store_true", help="veto the union of both arms' cells in both arms")
    args = ap.parse_args()
    global UNION
    UNION = args.veto_union
    if args.no_veto:
        VETO.update(trail=False, gveto=False)
    files = sorted(glob.glob(str(Path(args.simdir) / args.glob)))
    res = {}
    for model in (args.model,) if args.model != "all" else ("gauss", "pgauss", "wmom"):
        acc = sums(files, model)
        keys = sorted(acc)
        full = estimate(acc, keys)
        jk = np.array([estimate(acc, [k for k in keys if k != d]) for d in keys])
        n = len(keys)
        err = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
        res[model] = dict(m=full[0], m_err=err[0], c1=full[1], c1_err=err[1], c2=full[2], c2_err=err[2],
                          R11=full[3], R22=full[4], n_obj=int(full[5]), n_blocks=n, n_tiles=len(files),
                          veto=dict(VETO, union=UNION), vetoed_cells={f"{k[0]}:{k[1]}": v for k, v in NVETO.items() if v})
        print(f"{model}: m = ({full[0] * 1e3:+.2f} ± {err[0] * 1e3:.2f})e-3, c2 = ({full[2] * 1e4:+.2f} ± "
              f"{err[2] * 1e4:.2f})e-4, R11 {full[3]:.4f}, N {int(full[5])} in {n} blocks", flush=True)
    (Path(args.simdir) / args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
