"""Gather per-tile metadetect outputs into one catalogue per shear type, masked and selected.

Masks: the UNIONS DR6 healsparse ladder bits the v2 sample uses (MASK_4 stars, 8 manual, 64 r-band, 1024
Maximask; v2 README), queried at each detection's de-sheared position, in every shear type alike.

Selection per measurement (applied identically to the five types, as metadetection requires):
* all models: flags == 0 and mfrac < 0.1 (DES Y6);
* gauss (DES Y6's shear measurement): S/N > 10, T/T_psf > 0.5, T < 20 arcsec^2 (DES Y6, Table 2);
* pgauss: S/N > 10, T/T_psf > 0.5;
* wmom (1.2" weight): S/N > 10, T/T_psf > 1.2 (Sheldon et al. 2023, arXiv:2303.03947).
Cell veto (default on): cells with linear artefacts are dropped from all five types (see load).
Ghost veto (default on where the run's CELLS carry lsb statistics): MegaCam pupil ghosts of bright stars, which no
DR6 mask bit covers, are found on the unsheared cell coadds and dropped from all five types (see ghost_cells).
Trail veto (default on): satellite and asteroid trails, unflagged in single exposures, are found as straight lines of
large noshear detections and their cells dropped from all five types (trails.py).

The shear is metadetect's, in its (u, v) frame (u along tile +x). That is already the convention of the v2
catalogue's e1, e2: on matched objects corr(e2) = +0.89 as is and -0.89 with e2 flipped (compare.py, test run).

Usage: python build_cat.py RUNDIR [--model gauss] [--tiles FILE]
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, "/home/cmurray/genshear")
from validation.realdata2.masks import HspMask  # noqa: E402

MASK_DIR = Path("/project/def-mjhudson/unions-wl/masks/dr6-2026-09-29")
MASK_BITS = (4, 8, 64, 1024)
TYPES = ("noshear", "1p", "1m", "2p", "2m")
CUTS = {"gauss": dict(s2n=10, tr=0.5, tmax=20.0), "pgauss": dict(s2n=10, tr=0.5, tmax=None),
        "wmom": dict(s2n=10, tr=1.2, tmax=None)}

_MASKS = {}


GHOST_MEAN, GHOST_MIN_CELLS, GHOST_DILATE = 5.0, 50, 3


def ghost_cells(cells, tilekey):
    """Cell keys inside pupil ghosts, from the unsheared coadd alone, so the veto is the same for every shear type.

    A cell is diffuse if its coadd is filled with light above the lsb clip (lsb_rms NaN) or its smoothed residual is
    bright (lsb_mean > GHOST_MEAN, in units of the smoothed noise). A ghost is a connected region of at least
    GHOST_MIN_CELLS diffuse cells (a ghost is ~300; galaxy and star haloes a few); it is dilated by GHOST_DILATE cells
    to take in the ring of shredded detections at its edge. On 12 test tiles this vetoes 3-12% of the cells of the
    four ghost tiles, removing ~87% of their large (T/Tpsf > 5) detections, and nothing on the other eight.
    """
    from scipy import ndimage
    n = int(cells["i"].max()) + 1
    has = np.zeros((n, n), bool)
    has[cells["j"], cells["i"]] = cells["ne"] > 0
    L = np.zeros((n, n)); M = np.zeros((n, n))
    L[cells["j"], cells["i"]] = cells["lsb_rms"]
    M[cells["j"], cells["i"]] = cells["lsb_mean"]
    diff = has & (~np.isfinite(L) | (np.nan_to_num(M) > GHOST_MEAN))
    lab, k = ndimage.label(diff)
    if k == 0:
        return np.zeros(0, np.int64)
    sizes = ndimage.sum(diff, lab, range(1, k + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= GHOST_MIN_CELLS))
    veto = ndimage.binary_dilation(keep, iterations=GHOST_DILATE) & has
    jj, ii = np.nonzero(veto)
    return tilekey * 1_000_000 + ii.astype(np.int64) * 1000 + jj


def masked(ra, dec):
    out = np.zeros(len(ra), bool)
    for b in MASK_BITS:
        if b not in _MASKS:
            _MASKS[b] = HspMask(MASK_DIR / f"mask_ugriz_nside131072_n{b}.hsp")
        out |= _MASKS[b](ra, dec)
    return out


def select(d, model):
    c = CUTS[model]
    ok = (d[f"{model}_flags"] == 0) & (d["mfrac"] < 0.1)
    ok &= d[f"{model}_s2n"] > c["s2n"]
    ok &= d[f"{model}_T_ratio"] > c["tr"]
    if c["tmax"] is not None:
        ok &= d[f"{model}_T"] < c["tmax"]
    return ok


VETO_G, VETO_N = 0.95, 3
VETOED: dict = {}
GHOSTED: dict = {}


def cell_key(c):
    return c["tile"] * 1_000_000 + c["cell_i"].astype(np.int64) * 1000 + c["cell_j"]


def load(rundir, model, tiles=None, prefix="mdet", types=TYPES, veto=True, ghost=True, lsb_dir=None, trail=True):
    files = sorted(glob.glob(str(Path(rundir) / f"{prefix}_*.fits")))
    if tiles is not None:
        keep = set(tiles)
        files = [f for f in files if Path(f).stem.split("_", 1)[1] in keep]
    out = {t: [] for t in types}
    ghosts = []
    for f in files:
        tile = Path(f).stem.split("_", 1)[1]
        if ghost:
            src = f
            if lsb_dir is not None and (Path(lsb_dir) / Path(f).name).exists():
                src = str(Path(lsb_dir) / Path(f).name)
            with fits.open(src) as hc:
                cells = hc["CELLS"].data
                if "lsb_mean" in cells.columns.names:
                    ghosts.append(ghost_cells(cells, int(tile.replace(".", ""))))
        with fits.open(f) as h:
            if trail and "noshear" in h and h["noshear"].data is not None:
                import trails
                ghosts.append(trails.trail_cells(h["noshear"].data, h["CELLS"].data, int(tile.replace(".", "")))[0])
            for t in types:
                if t not in h or h[t].data is None or len(h[t].data) == 0:
                    continue
                d = h[t].data
                ok = select(d, model)
                d = d[ok]
                m = ~masked(d["ra"], d["dec"])
                d = d[m]
                g1, g2 = d[f"{model}_g_1"], d[f"{model}_g_2"]
                rec = dict(ra=d["ra"], dec=d["dec"], g1=g1, g2=g2, s2n=d[f"{model}_s2n"],
                           T=d[f"{model}_T"], T_ratio=d[f"{model}_T_ratio"],
                           psf_g1=d["psfrec_g_1"], psf_g2=d["psfrec_g_2"], psf_T=d["psfrec_T"],
                           flux=d[f"{model}_band_flux"].ravel() if d[f"{model}_band_flux"].ndim == 1 else
                           d[f"{model}_band_flux"][:, 0],
                           mfrac=d["mfrac"], cell_i=d["cell_i"], cell_j=d["cell_j"], cell_ne=d["cell_ne"],
                           tile_x=d["tile_x"], tile_y=d["tile_y"],
                           tile=np.full(len(d), int(tile.replace(".", "")), np.int64))
                out[t].append(rec)
    cat = {}
    for t in types:
        if not out[t]:
            cat[t] = None
            continue
        cat[t] = {k: np.concatenate([r[k] for r in out[t]]) for k in out[t][0]}
    gk = np.concatenate(ghosts) if ghosts else np.zeros(0, np.int64)
    GHOSTED[model] = gk
    if len(gk):
        for t in types:
            if cat[t] is not None:
                keep = ~np.isin(cell_key(cat[t]), gk)
                cat[t] = {k: v[keep] for k, v in cat[t].items()}
    if veto and all(cat[t] is not None for t in types):
        # Cells holding linear artefacts (bleed trails, unflagged columns) fragment into many near-line detections
        # whose number changes with the applied shear, which ruins the response. A cell is dropped from every type
        # if any type has VETO_N or more detections with |g| > VETO_G there; deciding on the union of the types keeps
        # the selection the same under the metacal shears.
        bad = set()
        for t in types:
            c = cat[t]
            k = cell_key(c)[np.hypot(c["g1"], c["g2"]) > VETO_G]
            u, n = np.unique(k, return_counts=True)
            bad |= set(u[n >= VETO_N].tolist())
        bad = np.array(sorted(bad), np.int64)
        for t in types:
            keep = ~np.isin(cell_key(cat[t]), bad)
            cat[t] = {k: v[keep] for k, v in cat[t].items()}
        VETOED[model] = np.union1d(bad, gk)
    return cat, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--model", default="gauss")
    args = ap.parse_args()
    cat, files = load(args.rundir, args.model)
    for t in TYPES:
        n = 0 if cat[t] is None else len(cat[t]["ra"])
        print(t, n)
    g = cat["noshear"]
    print(f"{len(files)} tiles; <g> = {g['g1'].mean():+.5f} {g['g2'].mean():+.5f}")
    for k, (a, b) in {"R11": ("1p", "1m"), "R22": ("2p", "2m")}.items():
        comp = "g1" if k == "R11" else "g2"
        print(k, (cat[a][comp].mean() - cat[b][comp].mean()) / 0.02)


if __name__ == "__main__":
    main()
