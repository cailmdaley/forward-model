"""Metadetection vs the v2 ShapePipe sample on the same UNIONS tiles: the comparison behind the artifact.

Samples
* metadetect: build_cat.load (masks and cuts there), one measurement (``--model``), DES Y6-style weights: a
  20 x 20 log grid in (S/N 10-1000, T/T_psf 0.5-5), w = 1 / sigma_gamma^2 with sigma_gamma^2 = <g^2> / R^2 per cell
  and R per cell from the sheared catalogues, Gaussian-smoothed by 2 cells (Yamamoto et al. 2025, Eq. 9-10).
  Each sheared catalogue's objects get the weight of their own (sheared) S/N and size, so R includes the selection
  and weight response. R is the 2 x 2 mean-shear response; g is calibrated as R^-1 (g - c) only where a
  calibrated shear is needed (correlation functions, matched objects).
* v2: the delivered calibrated sample (calibrated-all-tiles/deliver/shape_catalog.fits; e = R^-1 (g - c_e) with one
  global R), rows whose TILE_KEY is one of our tiles, weight w_des. Per-object metacal responses for its objects come
  from the per-tile ShapePipe final_cat files, matched at 0.2".
Both use the DR6 mask bits 4, 8, 64, 1024; the area is the masked unique area of the tiles (randoms).

Nothing here compares a shear statistic with theory: xi+- appear only as each catalogue against the other.

Usage: python compare.py RUNDIR OUTDIR [--model gauss] [--sims SIMDIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
sys.path.insert(0, str(HERE))
import build_cat as BC  # noqa: E402
import cellcoadd as cc  # noqa: E402

V2 = Path("/project/6001537/cdaley/calibrated-all-tiles/deliver")
SPP = Path("/project/def-mjhudson/cdaley/sp-products/latest")
STEP = 0.01
C_MD, C_V2, C_X = "#2a78d6", "#eb6834", "#1baf7a"
T0 = time.time()
LOG: list[str] = []
SUM: dict = {}


def say(s=""):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)
    LOG.append(s)


# ----------------------------------------------------------------------------------------------- geometry

def unit(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], 1)


def match(ra1, dec1, ra2, dec2, rmax_arcsec):
    """For each object of 1, the index of the nearest object of 2 within rmax (-1 if none), and the distance (")."""
    from scipy.spatial import cKDTree
    t = cKDTree(unit(ra2, dec2))
    d, i = t.query(unit(ra1, dec1), distance_upper_bound=np.radians(rmax_arcsec / 3600.0))
    ok = np.isfinite(d)
    i = np.where(ok, i, -1)
    return i, np.degrees(np.where(ok, d, np.nan)) * 3600.0


def nearest_other(ra, dec):
    """Distance (") from each object to its nearest neighbour in the same catalogue."""
    from scipy.spatial import cKDTree
    u = unit(ra, dec)
    d, _ = cKDTree(u).query(u, k=2)
    return np.degrees(d[:, 1]) * 3600.0


def tile_area_and_randoms(tiles, n_per_tile=20000, seed=11):
    """Masked unique area (arcmin^2) per tile, from uniform randoms in each tile's tangent plane."""
    rng = np.random.default_rng(seed)
    areas, rr = {}, []
    for t in tiles:
        T = cc.Tile(t)
        x = rng.uniform(T.unique[0], T.unique[1], n_per_tile)
        y = rng.uniform(T.unique[2], T.unique[3], n_per_tile)
        ra, dec = T.wcs.all_pix2world(x, y, 0)
        m = ~BC.masked(ra, dec)
        full = (T.unique[1] - T.unique[0]) * (T.unique[3] - T.unique[2]) * (T.scale / 60.0) ** 2
        areas[t] = full * m.mean()
        rr.append((ra[m][:2000], dec[m][:2000]))
    return areas, np.concatenate([r[0] for r in rr]), np.concatenate([r[1] for r in rr])


# ---------------------------------------------------------------------------------------------- metadetect

def des_weights(cat, nb=20, smooth=2.0):
    """DES Y6-style weight grid in (S/N, T/T_psf), applied to every type by its own S/N and size."""
    from scipy.ndimage import gaussian_filter
    sb = np.logspace(1, 3, nb + 1)
    tb = np.logspace(np.log10(0.5), np.log10(5), nb + 1)

    def idx(c):
        i = np.clip(np.digitize(c["s2n"], sb) - 1, 0, nb - 1)
        j = np.clip(np.digitize(c["T_ratio"], tb) - 1, 0, nb - 1)
        return i, j

    def grid(c, v):
        i, j = idx(c)
        s = np.zeros((nb, nb))
        n = np.zeros((nb, nb))
        np.add.at(s, (i, j), v)
        np.add.at(n, (i, j), 1)
        return s, n

    s1p, n1p = grid(cat["1p"], cat["1p"]["g1"])
    s1m, n1m = grid(cat["1m"], cat["1m"]["g1"])
    s2p, n2p = grid(cat["2p"], cat["2p"]["g2"])
    s2m, n2m = grid(cat["2m"], cat["2m"]["g2"])
    ns = cat["noshear"]
    sg, n0 = grid(ns, 0.5 * (ns["g1"] ** 2 + ns["g2"] ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        R = 0.5 * ((s1p / n1p - s1m / n1m) + (s2p / n2p - s2m / n2m)) / (2 * STEP)
        g2 = sg / n0
    ok = (n0 >= 20) & np.isfinite(R) & (R > 0)
    if ok.sum() < 10:                                   # too few objects for a grid: uniform weights
        for t in BC.TYPES:
            cat[t]["w"] = np.ones(len(cat[t]["g1"]))
        return None, sb, tb
    fill = np.nanmedian(R[ok])
    Rs = np.where(ok, R, fill)
    Rs = gaussian_filter(Rs, smooth, mode="nearest")
    g2s = gaussian_filter(np.where(ok, g2, np.nanmedian(g2[ok])), smooth, mode="nearest")
    W = Rs ** 2 / g2s
    W = np.where(n0 > 0, W, 0.0)
    for t in BC.TYPES:
        i, j = idx(cat[t])
        cat[t]["w"] = W[i, j]
    return W, sb, tb


def response(cat, sel=None):
    """2 x 2 weighted mean-shear response, with the selection; sel maps type -> boolean mask (default all)."""
    def mean(t, comp):
        c = cat[t]
        m = slice(None) if sel is None else sel[t]
        w = c["w"][m]
        return np.sum(w * c[comp][m]) / np.sum(w)
    R = np.zeros((2, 2))
    R[0, 0] = (mean("1p", "g1") - mean("1m", "g1")) / (2 * STEP)
    R[1, 0] = (mean("1p", "g2") - mean("1m", "g2")) / (2 * STEP)
    R[1, 1] = (mean("2p", "g2") - mean("2m", "g2")) / (2 * STEP)
    R[0, 1] = (mean("2p", "g1") - mean("2m", "g1")) / (2 * STEP)
    return R


def jackknife(fn, groups, labels):
    """Delete-one jackknife over ``groups`` (an array of group labels per object, for each catalogue)."""
    vals = []
    for g in labels:
        vals.append(fn(g))
    vals = np.array(vals)
    n = len(vals)
    mu = vals.mean(0)
    return np.sqrt((n - 1) / n * ((vals - mu) ** 2).sum(0))


# ---------------------------------------------------------------------------------------------- v2 sample

def load_v2(tiles):
    import fitsio
    keys = np.array([int(t.split(".")[0]) * 1000 + int(t.split(".")[1]) for t in tiles])
    f = fitsio.FITS(str(V2 / "shape_catalog.fits"))
    tk = f[1].read_column("TILE_KEY")
    rows = np.flatnonzero(np.isin(tk, keys))
    d = f[1].read(rows=rows, columns=["RA", "Dec", "e1", "e2", "w_des", "e1_PSF", "e2_PSF", "SIZE_RATIO", "SNR",
                                      "N_EPOCH", "TILE_KEY"])
    resp = json.loads((V2 / "response.json").read_text())
    return d, resp


def sp_responses(tiles, ra, dec):
    """Per-object metacal R_gamma (diagonal) of v2 objects, from ShapePipe's final_cat (matched at 0.2")."""
    import h5py
    R = np.full((len(ra), 2), np.nan)
    cols = ["XWIN_WORLD", "YWIN_WORLD", "NGMIX_G1_1P", "NGMIX_G1_1M", "NGMIX_G2_2P", "NGMIX_G2_2M",
            "NGMIX_SNR_NOSHEAR", "NGMIX_T_NOSHEAR", "NGMIX_T_PSF_ORIG_NOSHEAR", "MAG_AUTO", "NGMIX_G1_NOSHEAR",
            "NGMIX_G2_NOSHEAR"]
    allc = {k: [] for k in cols}
    for t in tiles:
        hits = glob.glob(str(SPP / "tiles" / "*" / t / f"final_cat-{t}.hdf5"))
        if not hits:
            continue
        with h5py.File(hits[0], "r") as f:
            for k in cols:
                allc[k].append(np.asarray(f[k][...], np.float64))
    sp = {k: np.concatenate(v) for k, v in allc.items()}
    i, d = match(ra, dec, sp["XWIN_WORLD"], sp["YWIN_WORLD"], 0.2)
    ok = i >= 0
    R[ok, 0] = (sp["NGMIX_G1_1P"][i[ok]] - sp["NGMIX_G1_1M"][i[ok]]) / (2 * STEP)
    R[ok, 1] = (sp["NGMIX_G2_2P"][i[ok]] - sp["NGMIX_G2_2M"][i[ok]]) / (2 * STEP)
    return R, sp, i


# ----------------------------------------------------------------------------------------------- stars

def load_stars(ra_lo, ra_hi, de_lo, de_hi):
    import h5py
    out = []
    with h5py.File(SPP / "full_starcat_latest.hdf5", "r") as f:
        g = f["exposures"]
        for e in g:
            d = g[e][...]
            m = (d["RA"] > ra_lo) & (d["RA"] < ra_hi) & (d["DEC"] > de_lo) & (d["DEC"] < de_hi)
            m &= (d["HSM_FLAG_PSF"] == 0) & (d["HSM_FLAG_STAR"] == 0)
            if m.any():
                out.append(d[m])
    s = np.concatenate(out)
    return s


# ----------------------------------------------------------------------------------------------- main

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import treecorr

    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("outdir")
    ap.add_argument("--model", default="gauss")
    ap.add_argument("--sims", default="")
    ap.add_argument("--npatch", type=int, default=40)
    ap.add_argument("--lsb-dir", default=None, help="coadd-only run with lsb CELLS statistics, for the ghost veto")
    ap.add_argument("--jk-offset", type=int, default=0,
                    help="shift the 2x2-tile jackknife blocks by this many tiles (0 or 1), to test the covariance")
    ap.add_argument("--exclude", default="", help="comma-separated tiles to leave out, e.g. 263.286,255.286")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # ---------------------------------------------------------------- load
    files = sorted(glob.glob(str(Path(args.rundir) / "mdet_*.fits")))
    tiles = [Path(f).stem.split("_", 1)[1] for f in files]
    tiles = [t for t in tiles if t not in set(filter(None, args.exclude.split(",")))]
    say(f"# {len(tiles)} tiles; model {args.model}")
    cats = {}
    for model in ("gauss", "pgauss", "wmom"):
        cats[model], _ = BC.load(args.rundir, model, tiles, lsb_dir=args.lsb_dir)
        des_weights(cats[model])
    md = cats[args.model]
    areas, rra, rdec = tile_area_and_randoms(tiles)
    A = sum(areas.values())
    SUM["tiles"], SUM["area_arcmin2"], SUM["area_deg2"] = tiles, A, A / 3600
    say(f"masked unique area {A / 3600:.2f} deg^2")
    # cells vetoed for linear artefacts (build_cat.load) take their area out of the metadetect sample only
    ncells = len(tiles) * cc.Tile(tiles[0]).ncell ** 2
    fveto = {m: len(BC.VETOED.get(m, [])) / ncells for m in cats}
    SUM["veto"] = dict(cells={m: len(BC.VETOED.get(m, [])) for m in cats}, frac=fveto, n_cells=ncells,
                       rule=f">= {BC.VETO_N} detections with |g| > {BC.VETO_G} in any shear type")
    say(f"cells vetoed: {SUM['veto']['cells']} of {ncells} ({fveto[args.model] * 100:.3f}% for {args.model})")
    v2, v2resp = load_v2(tiles)
    Rv2 = np.array(v2resp["R"])
    say(f"v2 rows on these tiles: {len(v2)}")

    # jackknife groups: tile quadrants on a small patch; on a large one, blocks of 2 x 2 tiles (~1 deg^2), which keeps
    # the number of groups near 100 (delete-one over 1,600 quadrants would cost hours and gain nothing)
    blocks = len(tiles) > 16
    SUM["jk_groups"] = "2x2-tile blocks" if blocks else "tile quadrants"

    def block(tilekey):
        tilekey = np.asarray(tilekey, np.int64)
        o = args.jk_offset
        return ((tilekey // 1000 + o) // 2) * 1000 + (tilekey % 1000 + o) // 2

    def quad(tile_x, tile_y, tilekey):
        if blocks:
            return block(tilekey)
        return tilekey * 4 + (tile_x > 4999).astype(int) * 2 + (tile_y > 4999).astype(int)

    for model, c in cats.items():
        for t in BC.TYPES:
            c[t]["jk"] = quad(c[t]["tile_x"], c[t]["tile_y"], c[t]["tile"])
    if blocks:
        v2jk = block(v2["TILE_KEY"])
    else:
        # v2 objects have no tile pixel: quadrant by position relative to the tile centre
        tc = {int(t.split(".")[0]) * 1000 + int(t.split(".")[1]): cc.graph()[t] for t in tiles}
        cra = np.array([tc[k]["crval1"] for k in v2["TILE_KEY"]])
        cde = np.array([tc[k]["crval2"] for k in v2["TILE_KEY"]])
        v2jk = v2["TILE_KEY"].astype(np.int64) * 4 + ((v2["RA"] - cra) * np.cos(np.radians(cde)) < 0) * 2 + \
            (v2["Dec"] > cde)
    labels = np.unique(np.concatenate([md["noshear"]["jk"], v2jk]))
    SUM["n_jk"] = len(labels)
    # coarse groups (four neighbouring labels each) for the binned diagnostics, where a full jackknife per bin is slow
    for t in BC.TYPES:
        md[t]["jk4"] = np.searchsorted(labels, md[t]["jk"]) // 4
    labels4 = np.unique(md["noshear"]["jk4"])

    # ---------------------------------------------------------------- A. sample, response, information
    say("# A. sample statistics")
    rows = []
    for model, c in cats.items():
        ns = c["noshear"]
        R = response(c)
        Rm = 0.5 * (R[0, 0] + R[1, 1])
        w = ns["w"]
        Am = A * (1 - fveto[model])
        neff_h12 = w.sum() ** 2 / (w ** 2).sum() / Am
        sig_h12 = np.sqrt(np.sum(w ** 2 * 0.5 * (ns["g1"] ** 2 + ns["g2"] ** 2)) / np.sum(w ** 2)) / Rm
        info = Rm ** 2 * w.sum() ** 2 / np.sum(w ** 2 * 0.5 * (ns["g1"] ** 2 + ns["g2"] ** 2)) / Am

        def Rjk(g, c=c):
            sel = {t: c[t]["jk"] != g for t in BC.TYPES}
            return response(c, sel)

        Rerr = jackknife(Rjk, None, labels)
        rows.append(dict(sample=f"metadetect {model}", n=len(ns["ra"]), n_raw_per_arcmin2=len(ns["ra"]) / Am,
                         neff_h12=neff_h12, sigma_e_h12=sig_h12, info=info, R=R.tolist(), R_err=Rerr.tolist()))
        say(f"metadetect {model}: N {len(ns['ra'])}, n {len(ns['ra']) / Am:.2f}, n_eff {neff_h12:.2f}, "
            f"sigma_e {sig_h12:.4f}, info {info:.1f}, R11 {R[0, 0]:.4f}±{Rerr[0, 0]:.4f} R22 {R[1, 1]:.4f}±"
            f"{Rerr[1, 1]:.4f}")
    w = v2["w_des"]
    e2m = 0.5 * (v2["e1"] ** 2 + v2["e2"] ** 2)
    neff = w.sum() ** 2 / (w ** 2).sum() / A
    sig = np.sqrt(np.sum(w ** 2 * e2m) / np.sum(w ** 2))
    info_v2 = w.sum() ** 2 / np.sum(w ** 2 * e2m) / A
    rows.append(dict(sample="v2 ShapePipe", n=len(v2), n_raw_per_arcmin2=len(v2) / A, neff_h12=neff,
                     sigma_e_h12=sig, info=info_v2, R=Rv2.tolist(), R_err=[[0, 0], [0, 0]]))
    say(f"v2: N {len(v2)}, n {len(v2) / A:.2f}, n_eff {neff:.2f}, sigma_e {sig:.4f}, info {info_v2:.1f}, "
        f"R11 {Rv2[0, 0]:.4f} (global)")
    SUM["samples"] = rows

    # information ratio with a jackknife error (same patches for both)
    def info_of(mask_md, mask_v2):
        ns = md["noshear"]
        sel = {t: md[t]["jk"] != -99 if mask_md is None else mask_md(md[t]) for t in BC.TYPES}
        R = response(md, sel)
        Rm = 0.5 * (R[0, 0] + R[1, 1])
        m = sel["noshear"]
        wm = ns["w"][m]
        im = Rm ** 2 * wm.sum() ** 2 / np.sum(wm ** 2 * 0.5 * (ns["g1"][m] ** 2 + ns["g2"][m] ** 2))
        mv = mask_v2
        wv = w[mv]
        iv = wv.sum() ** 2 / np.sum(wv ** 2 * e2m[mv])
        return im / iv / (1 - fveto[args.model])

    ratio = info_of(None, np.ones(len(v2), bool))
    rj = []
    for g in labels:
        rj.append(info_of(lambda c, g=g: c["jk"] != g, v2jk != g))
    rj = np.array(rj)
    rerr = np.sqrt((len(rj) - 1) / len(rj) * ((rj - rj.mean()) ** 2).sum())
    SUM["info_ratio"] = [ratio, rerr]
    say(f"information ratio metadetect/v2 = {ratio:.3f} ± {rerr:.3f}")

    # ---------------------------------------------------------------- B. response in bins, and its spread
    say("# B. response")
    Rsp, sp, spi = sp_responses(tiles, v2["RA"], v2["Dec"])
    okR = np.isfinite(Rsp).all(1)
    SUM["v2_matched_to_final_cat"] = float(okR.mean())
    Rg_mean = np.average(Rsp[okR], axis=0, weights=w[okR])
    SUM["v2_Rgamma_w"] = Rg_mean.tolist()
    say(f"v2 objects matched to final_cat: {okR.mean():.4f}; <R_gamma>_w = {Rg_mean}")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
    sb = np.logspace(1, 2.7, 9)
    tb = np.array([0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0])
    for k, (key, bins, lab) in enumerate((("s2n", sb, "S/N"), ("T_ratio", tb, "T/T$_{psf}$"))):
        xs, Rs, Re = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = {t: (md[t][key] >= lo) & (md[t][key] < hi) for t in BC.TYPES}
            R = response(md, sel)
            e = jackknife(lambda g, sel=sel: response(md, {t: sel[t] & (md[t]["jk4"] != g) for t in BC.TYPES}),
                          None, labels4)
            xs.append(np.sqrt(lo * hi))
            Rs.append(0.5 * (R[0, 0] + R[1, 1]))
            Re.append(0.5 * np.hypot(e[0, 0], e[1, 1]))
        ax[k].errorbar(xs, Rs, Re, fmt="o-", color=C_MD, ms=3, label=f"metadetect {args.model} (incl. selection)")
        ax[k].set_xscale("log"); ax[k].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[k].set_xlabel(lab)
        ax[k].set_ylabel("R")
        ax[k].axhline(0.5 * (Rv2[0, 0] + Rv2[1, 1]), color=C_V2, ls="--", lw=1, label="v2 global R")
    ax[0].legend(fontsize=7, frameon=False)
    Rd = 0.5 * (Rsp[okR, 0] + Rsp[okR, 1])
    ax[2].hist(Rd, bins=np.linspace(-1, 2.5, 120), color=C_V2, alpha=0.8, histtype="stepfilled",
               label="v2: per-object metacal R$_\\gamma$")
    ax[2].axvline(np.average(Rd, weights=w[okR]), color=C_V2, lw=1)
    ax[2].set_xlabel("per-object R (v2)")
    ax[2].set_yticks([])
    ax[2].legend(fontsize=7, frameon=False)
    SUM["v2_Rgamma_spread"] = dict(std=float(np.std(Rd)), p05=float(np.percentile(Rd, 5)),
                                   p95=float(np.percentile(Rd, 95)), frac_negative=float((Rd < 0).mean()))
    fig.tight_layout()
    fig.savefig(out / "B_response.png")
    plt.close(fig)
    # per-tile response spread (metadetect has no per-object response; the ensemble per tile is its analogue)
    per_tile = []
    for tk in np.unique(md["noshear"]["tile"]):
        R = response(md, {t: md[t]["tile"] == tk for t in BC.TYPES})
        per_tile.append(0.5 * (R[0, 0] + R[1, 1]))
    SUM["md_R_per_tile"] = dict(mean=float(np.mean(per_tile)), std=float(np.std(per_tile)))
    say(f"metadetect R per tile: {np.mean(per_tile):.4f} ± {np.std(per_tile):.4f} (std)")

    # ---------------------------------------------------------------- C. mean shear and additive terms
    say("# C. mean shear")
    Rmd = response(md)
    Rinv = np.linalg.inv(Rmd)

    def mean_g(c, m):
        ww = c["w"][m]
        return Rinv @ np.array([np.sum(ww * c["g1"][m]), np.sum(ww * c["g2"][m])]) / ww.sum()

    ns = md["noshear"]
    gmd = mean_g(ns, np.ones(len(ns["ra"]), bool))
    gmd_e = jackknife(lambda g: mean_g(ns, ns["jk"] != g), None, labels)

    def mean_v2(m):
        return np.array([np.average(v2["e1"][m], weights=w[m]), np.average(v2["e2"][m], weights=w[m])])

    gv2 = mean_v2(np.ones(len(v2), bool))
    gv2_e = jackknife(lambda g: mean_v2(v2jk != g), None, labels)
    SUM["mean_shear"] = dict(md=gmd.tolist(), md_err=gmd_e.tolist(), v2=gv2.tolist(), v2_err=gv2_e.tolist(),
                             note="v2 e already has the global c_e subtracted; metadetect is raw")
    say(f"<g> metadetect {gmd} ± {gmd_e}; v2 {gv2} ± {gv2_e} (v2 has global c_e removed)")
    # additive c within cells, across tiles, by number of epochs (metadetect-specific failure modes)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    pos_in_cell_x = (ns["tile_x"] - cc.Tile(tiles[0]).x0) % cc.CENTRAL      # tiles share the cell phase only
    pos_in_cell_y = (ns["tile_y"] - cc.Tile(tiles[0]).y0) % cc.CENTRAL      # approximately; used as a diagnostic
    for k, (q, bins, lab) in enumerate(((pos_in_cell_x, np.linspace(0, 100, 11), "x within cell (px)"),
                                        (pos_in_cell_y, np.linspace(0, 100, 11), "y within cell (px)"),
                                        (ns["cell_ne"].astype(float), np.arange(0.5, 13.5, 1), "epochs in cell"))):
        xs, m1, m2, e1, e2 = [], [], [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (q >= lo) & (q < hi)
            if m.sum() < 200:
                continue
            gg = mean_g(ns, m)
            ee = jackknife(lambda g, m=m: mean_g(ns, m & (ns["jk4"] != g)), None, labels4)
            xs.append(0.5 * (lo + hi))
            m1.append(gg[0])
            m2.append(gg[1])
            e1.append(ee[0])
            e2.append(ee[1])
        ax[k].errorbar(xs, np.array(m1) * 1e3, np.array(e1) * 1e3, fmt="o", ms=3, color=C_MD, label="g1")
        ax[k].errorbar(np.array(xs) + 0.15 * (bins[1] - bins[0]), np.array(m2) * 1e3, np.array(e2) * 1e3, fmt="s",
                       ms=3, color=C_X, label="g2")
        ax[k].axhline(0, color="0.6", lw=0.8)
        ax[k].set_xlabel(lab)
        ax[k].set_ylabel("<g> × 10$^3$")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "C_additive.png")
    plt.close(fig)

    # ---------------------------------------------------------------- D. PSF leakage by regression
    say("# D. PSF leakage")
    # The PSF regressed on is v2's PSFEx e_PSF at the nearest v2 object (within 10"), for both catalogues. metadetect's
    # own psfrec_g is the reconvolved PSF, round by construction (exactly so with the gauss target), so it cannot
    # show leakage of the original PSF.
    i_ep, _ = match(ns["ra"], ns["dec"], v2["RA"], v2["Dec"], 10.0)
    has_ep = i_ep >= 0
    for k in (1, 2):
        ns[f"epsf{k}"] = np.where(has_ep, v2[f"e{k}_PSF"][np.maximum(i_ep, 0)], np.nan)
    say(f"metadetect objects with a v2 PSF within 10\": {has_ep.mean():.3f}")

    def alpha_fit(e, ep, ww):
        X = np.stack([np.ones_like(ep), ep], 1)
        WX = X * ww[:, None]
        beta = np.linalg.solve(X.T @ WX, WX.T @ e)
        return beta[1]

    def alphas_md(m):
        c = ns
        m = m & has_ep
        g = (Rinv @ np.stack([c["g1"][m], c["g2"][m]])).T
        return np.array([alpha_fit(g[:, 0], c["epsf1"][m], c["w"][m]),
                         alpha_fit(g[:, 1], c["epsf2"][m], c["w"][m])])

    def alphas_v2(m):
        return np.array([alpha_fit(v2["e1"][m], v2["e1_PSF"][m], w[m]),
                         alpha_fit(v2["e2"][m], v2["e2_PSF"][m], w[m])])

    a_md = alphas_md(np.ones(len(ns["ra"]), bool))
    a_md_e = jackknife(lambda g: alphas_md(ns["jk"] != g), None, labels)
    a_v2 = alphas_v2(np.ones(len(v2), bool))
    a_v2_e = jackknife(lambda g: alphas_v2(v2jk != g), None, labels)
    SUM["alpha_regression"] = dict(md=a_md.tolist(), md_err=a_md_e.tolist(), v2=a_v2.tolist(),
                                   v2_err=a_v2_e.tolist())
    say(f"alpha metadetect {a_md} ± {a_md_e}; v2 {a_v2} ± {a_v2_e}")
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for k in range(2):
        for lab, col, ep, gg, ww, grp in (
                ("metadetect", C_MD, ns[f"epsf{k + 1}"][has_ep], (Rinv @ np.stack([ns["g1"], ns["g2"]]))[k][has_ep],
                 ns["w"][has_ep], ns["jk"][has_ep]),
                ("v2", C_V2, v2[f"e{k + 1}_PSF"], v2[f"e{k + 1}"], w, v2jk)):
            bins = np.percentile(ep, np.linspace(1, 99, 11))
            xs, ys, es = [], [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (ep >= lo) & (ep < hi)
                xs.append(np.average(ep[m], weights=ww[m]))
                ys.append(np.average(gg[m], weights=ww[m]))
                es.append(np.sqrt(np.average((gg[m] - ys[-1]) ** 2, weights=ww[m]) / (m.sum() / 1.0)))
            ax[k].errorbar(np.array(xs) * 1e2, np.array(ys) * 1e3, np.array(es) * 1e3, fmt="o-", ms=3, color=col,
                           label=lab)
        ax[k].axhline(0, color="0.6", lw=0.8)
        ax[k].set_xlabel(f"PSF e{k + 1} × 10$^2$")
        ax[k].set_ylabel(f"<e{k + 1}> × 10$^3$")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "D_leakage.png")
    plt.close(fig)

    # ---------------------------------------------------------------- calibrated metadetect shears
    gcal = (Rinv @ (np.stack([ns["g1"], ns["g2"]]) - gmd[:, None] * 0)).T
    gcal = gcal - gmd          # remove the mean, as v2 removes its global c

    # ---------------------------------------------------------------- E. rho / tau
    say("# E. rho and tau statistics")
    ra_all = np.concatenate([ns["ra"], v2["RA"]])
    de_all = np.concatenate([ns["dec"], v2["Dec"]])
    stars = load_stars(ra_all.min(), ra_all.max(), de_all.min(), de_all.max())
    say(f"{len(stars)} star epochs (HSM flags 0) in the box")
    tc_cfg = dict(min_sep=1.0, max_sep=150.0, nbins=14, sep_units="arcmin", var_method="jackknife")
    # One treecorr patch per jackknife block, centred on the block's objects. The k-means patches used before were
    # redrawn on every run and moved the null-test chi2 by a factor of three on identical input.
    u = unit(md["noshear"]["ra"], md["noshear"]["dec"])
    jl, jinv = np.unique(md["noshear"]["jk"], return_inverse=True)
    patches = np.stack([np.bincount(jinv, u[:, k]) for k in range(3)], 1)
    patches /= np.linalg.norm(patches, axis=1)[:, None]
    NP = len(patches)
    SUM["treecorr_patches"] = dict(n=NP, scheme="one per 2x2-tile block, centred on its objects", offset=args.jk_offset)
    say(f"treecorr patches: {NP}, fixed (2x2-tile blocks, offset {args.jk_offset})")

    def hartlap(p_):
        return (NP - p_ - 2) / (NP - 1)

    def chi2_pte(dvec, cmat):
        from scipy.stats import chi2 as _chi2
        h = hartlap(len(dvec))
        if h <= 0:      # fewer patches than the test needs: no usable inverse covariance
            return float("nan"), len(dvec), float("nan"), float(np.linalg.cond(cmat))
        c2 = float(h * dvec @ np.linalg.solve(cmat, dvec))
        return c2, len(dvec), float(_chi2.sf(c2, len(dvec))), float(np.linalg.cond(cmat))
    ep = np.stack([stars["HSM_G1_PSF"], stars["HSM_G2_PSF"]], 1)
    es = np.stack([stars["HSM_G1_STAR"], stars["HSM_G2_STAR"]], 1)
    Tp, Ts = stars["HSM_T_PSF"], stars["HSM_T_STAR"]
    q = es - ep
    wq = es * ((Ts - Tp) / Ts)[:, None]
    sc_p = treecorr.Catalog(ra=stars["RA"], dec=stars["DEC"], g1=ep[:, 0], g2=ep[:, 1], ra_units="deg",
                            dec_units="deg", patch_centers=patches)
    sc_q = treecorr.Catalog(ra=stars["RA"], dec=stars["DEC"], g1=q[:, 0], g2=q[:, 1], ra_units="deg",
                            dec_units="deg", patch_centers=patches)
    sc_w = treecorr.Catalog(ra=stars["RA"], dec=stars["DEC"], g1=wq[:, 0], g2=wq[:, 1], ra_units="deg",
                            dec_units="deg", patch_centers=patches)
    rho = {}
    for name, (a, b) in {"rho0": (sc_p, sc_p), "rho1": (sc_q, sc_q), "rho2": (sc_p, sc_q), "rho3": (sc_w, sc_w),
                         "rho4": (sc_q, sc_w), "rho5": (sc_p, sc_w)}.items():
        gg = treecorr.GGCorrelation(**tc_cfg)
        gg.process(a, b)
        rho[name] = gg
    gal_md = treecorr.Catalog(ra=ns["ra"], dec=ns["dec"], g1=gcal[:, 0], g2=gcal[:, 1], w=ns["w"], ra_units="deg",
                              dec_units="deg", patch_centers=patches)
    gal_v2 = treecorr.Catalog(ra=v2["RA"], dec=v2["Dec"], g1=v2["e1"], g2=v2["e2"], w=w, ra_units="deg",
                              dec_units="deg", patch_centers=patches)
    tau = {}
    for lab, gcat in (("md", gal_md), ("v2", gal_v2)):
        tau[lab] = {}
        for name, sc_ in (("tau0", sc_p), ("tau2", sc_q), ("tau5", sc_w)):
            gg = treecorr.GGCorrelation(**tc_cfg)
            gg.process(gcat, sc_)
            tau[lab][name] = gg
    r = np.exp(rho["rho0"].meanlogr)
    fit = {}
    for lab in ("md", "v2"):
        # tau0 = a rho0 + b rho2 + e rho5 ; tau2 = a rho2 + b rho1 + e rho4 ; tau5 = a rho5 + b rho4 + e rho3
        sel = r > 5.0
        y = np.concatenate([tau[lab][n].xip[sel] for n in ("tau0", "tau2", "tau5")])
        X = np.zeros((len(y), 3))
        n = sel.sum()
        X[:n] = np.stack([rho["rho0"].xip[sel], rho["rho2"].xip[sel], rho["rho5"].xip[sel]], 1)
        X[n:2 * n] = np.stack([rho["rho2"].xip[sel], rho["rho1"].xip[sel], rho["rho4"].xip[sel]], 1)
        X[2 * n:] = np.stack([rho["rho5"].xip[sel], rho["rho4"].xip[sel], rho["rho3"].xip[sel]], 1)
        cov = treecorr.estimate_multi_cov([tau[lab]["tau0"], tau[lab]["tau2"], tau[lab]["tau5"]], "jackknife")
        # the multi-cov stacks xip and xim of each; keep the xip blocks at the selected scales
        nb = len(r)
        idx = np.concatenate([np.arange(nb)[sel] + 2 * nb * k for k in range(3)])
        C = cov[np.ix_(idx, idx)]
        if hartlap(len(y)) <= 0:      # too few patches for this fit
            fit[lab] = dict(alpha=float("nan"), err=[float("nan")] * 3)
            say(f"tau fit {lab}: skipped ({NP} patches for {len(y)} data)")
            continue
        Ci = hartlap(len(y)) * np.linalg.inv(C)
        F = X.T @ Ci @ X
        p = np.linalg.solve(F, X.T @ Ci @ y)
        pe = np.sqrt(np.diag(np.linalg.inv(F)))
        chi2 = float((y - X @ p) @ Ci @ (y - X @ p))
        fit[lab] = dict(alpha=p[0], beta=p[1], eta=p[2], err=pe.tolist(), chi2=chi2, dof=len(y) - 3)
        say(f"tau fit {lab}: alpha {p[0]:+.4f}±{pe[0]:.4f}, beta {p[1]:+.3f}±{pe[1]:.3f}, eta {p[2]:+.3f}±"
            f"{pe[2]:.3f}; chi2 {chi2:.1f}/{len(y) - 3}")
    SUM["tau_fit"] = fit
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.0))
    for name in ("rho0", "rho1", "rho2", "rho3", "rho4", "rho5"):
        ax[0].plot(r, np.abs(rho[name].xip), label=name)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_title("|ρ$_+$| (stars, PSFEx)", fontsize=9)
    ax[0].legend(fontsize=6, frameon=False)
    for k, name in enumerate(("tau0", "tau2", "tau5")):
        for lab, col in (("md", C_MD), ("v2", C_V2)):
            t_ = tau[lab][name]
            ax[k + 1].errorbar(r * (1.04 if lab == "v2" else 1), t_.xip * 1e6, np.sqrt(t_.varxip) * 1e6, fmt="o",
                               ms=3, color=col, label="metadetect" if lab == "md" else "v2")
        ax[k + 1].axhline(0, color="0.6", lw=0.8)
        ax[k + 1].set_xscale("log")
        ax[k + 1].set_title(f"τ$_{name[-1]}$,+ × 10$^6$", fontsize=9)
        ax[k + 1].set_xlabel("θ (arcmin)")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "E_rho_tau.png")
    plt.close(fig)

    # ---------------------------------------------------------------- F. xi+- consistency and B-modes
    say("# F. xi+- consistency and B-modes")
    cfg = dict(min_sep=0.5, max_sep=200.0, nbins=20, sep_units="arcmin", var_method="jackknife")
    xx = {}
    for lab, a, b in (("md", gal_md, gal_md), ("v2", gal_v2, gal_v2), ("x", gal_md, gal_v2)):
        gg = treecorr.GGCorrelation(**cfg)
        gg.process(a, b)
        xx[lab] = gg
    rr_ = np.exp(xx["md"].meanlogr)
    # difference md - v2 with a joint jackknife covariance
    cov = treecorr.estimate_multi_cov([xx["md"], xx["v2"]], "jackknife")
    nb = len(rr_)
    D = np.zeros((2 * nb, 4 * nb))
    D[:, :2 * nb] = np.eye(2 * nb)
    D[:, 2 * nb:] = -np.eye(2 * nb)
    dv = np.concatenate([xx["md"].xip - xx["v2"].xip, xx["md"].xim - xx["v2"].xim])
    Cd = D @ cov @ D.T
    good = rr_ > 1.0
    gi = np.concatenate([np.flatnonzero(good), nb + np.flatnonzero(good)])
    chi2 = float(dv[gi] @ np.linalg.pinv(Cd[np.ix_(gi, gi)]) @ dv[gi])
    SUM["xi_diff_chi2_fine_pinv"] = [chi2, len(gi)]
    # the quoted test: 8 coarse bins of xi+ and xi- over 1'-200' (16 numbers against NP patches), Hartlap-corrected
    cfgc = dict(min_sep=1.0, max_sep=200.0, nbins=8, sep_units="arcmin", var_method="jackknife")
    xc = {}
    for lab, a_ in (("md", gal_md), ("v2", gal_v2)):
        gg = treecorr.GGCorrelation(**cfgc)
        gg.process(a_)
        xc[lab] = gg
    rc = np.exp(xc["md"].meanlogr)
    covc = treecorr.estimate_multi_cov([xc["md"], xc["v2"]], "jackknife")
    nc = len(rc)
    Dc = np.hstack([np.eye(2 * nc), -np.eye(2 * nc)])
    dvc = np.concatenate([xc["md"].xip - xc["v2"].xip, xc["md"].xim - xc["v2"].xim])
    Cdc = Dc @ covc @ Dc.T
    xtest = {}
    for name, sel_ in (("all 1-200'", rc > 0), ("1-5'", rc <= 5), ("5-30'", (rc > 5) & (rc <= 30)),
                       ("30-200'", rc > 30)):
        gj = np.concatenate([np.flatnonzero(sel_), nc + np.flatnonzero(sel_)])
        c2, k, pte, cond = chi2_pte(dvc[gj], Cdc[np.ix_(gj, gj)])
        xtest[name] = dict(chi2=c2, dof=k, pte=pte, cond=cond)
        say(f"xi+- md - v2, coarse bins {name}: chi2 {c2:.1f} / {k}, PTE {pte:.3f} (cond {cond:.1e})")
    SUM["xi_diff_test"] = dict(r=rc.tolist(), d=dvc.tolist(), sd=np.sqrt(np.diag(Cdc)).tolist(), tests=xtest)
    SUM["xi_diff_chi2"] = [xtest["all 1-200'"]["chi2"], xtest["all 1-200'"]["dof"]]
    sd = np.sqrt(np.diag(Cd))
    SUM["xi_diff"] = dict(r=rr_.tolist(), d=dv.tolist(), sd=sd.tolist())
    for lo, hi in ((1, 5), (5, 30), (30, 200)):
        gs = (rr_ > lo) & (rr_ <= hi)
        gj = np.concatenate([np.flatnonzero(gs), nb + np.flatnonzero(gs)])
        c2 = float(dv[gj] @ np.linalg.pinv(Cd[np.ix_(gj, gj)]) @ dv[gj])
        say(f"  xi diff chi2 {lo}-{hi}': {c2:.1f} / {len(gj)}")
    say("  per-bin (md - v2)/sigma, xi+: " + " ".join(f"{x:+.1f}" for x in dv[:nb] / sd[:nb]))
    say("  per-bin (md - v2)/sigma, xi-: " + " ".join(f"{x:+.1f}" for x in dv[nb:] / sd[nb:]))
    say(f"(diagnostic only) fine-bin xi+-(md) - xi+-(v2) pinv chi2 {chi2:.1f} / {len(gi)} (theta > 1')")
    mapsq = {}
    for lab in ("md", "v2"):
        m = xx[lab].calculateMapSq(m2_uform="Schneider")
        mapsq[lab] = m
    # B-mode chi2 against zero with the jackknife covariance of Mx^2 (recomputed per patch through treecorr)
    bm = {}
    for lab in ("md", "v2"):
        func = lambda corrs: corrs[0].calculateMapSq(m2_uform="Schneider")[2]   # noqa: E731
        covm = treecorr.estimate_multi_cov([xx[lab]], "jackknife", func=func)
        mx = mapsq[lab][2]
        sel = (rr_ > 2.0) & (rr_ < 60.0)
        chi2b, k, pte, cond = chi2_pte(mx[sel], covm[np.ix_(sel, sel)])
        bm[lab] = dict(chi2=chi2b, dof=k, pte=pte, cond=cond)
        say(f"B-mode <Mx^2> {lab}: chi2 {chi2b:.1f} / {k}, PTE {pte:.3f} (2'-60', Hartlap; cond {cond:.1e})")
    SUM["bmodes"] = bm
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for lab, col, name in (("md", C_MD, "metadetect"), ("v2", C_V2, "v2"), ("x", C_X, "cross")):
        ax[0].errorbar(rr_ * (1 + 0.03 * ("md", "v2", "x").index(lab)), rr_ * xx[lab].xip * 1e4,
                       rr_ * np.sqrt(xx[lab].varxip) * 1e4, fmt="o", ms=2.5, color=col, label=name)
        ax[1].errorbar(rr_ * (1 + 0.03 * ("md", "v2", "x").index(lab)), rr_ * xx[lab].xim * 1e4,
                       rr_ * np.sqrt(xx[lab].varxim) * 1e4, fmt="o", ms=2.5, color=col, label=name)
    for k, t_ in enumerate(("θ ξ$_+$ × 10$^4$", "θ ξ$_-$ × 10$^4$")):
        ax[k].set_xscale("log")
        ax[k].set_xlabel("θ (arcmin)")
        ax[k].set_title(t_ + "  (catalogue vs catalogue only)", fontsize=8)
    ax[0].legend(fontsize=7, frameon=False)
    for lab, col, name in (("md", C_MD, "metadetect"), ("v2", C_V2, "v2")):
        mx, vx = mapsq[lab][2], mapsq[lab][4]
        ax[2].errorbar(rr_ * (1.04 if lab == "v2" else 1), mx * 1e6, np.sqrt(vx) * 1e6, fmt="o", ms=3, color=col,
                       label=name)
    ax[2].axhline(0, color="0.6", lw=0.8)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("R (arcmin)")
    ax[2].set_title("B-mode ⟨M$_×^2$⟩ × 10$^6$", fontsize=9)
    ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "F_xi_bmodes.png")
    plt.close(fig)
    SUM["xi"] = {lab: dict(r=rr_.tolist(), xip=xx[lab].xip.tolist(), xim=xx[lab].xim.tolist(),
                           sxip=np.sqrt(xx[lab].varxip).tolist(), sxim=np.sqrt(xx[lab].varxim).tolist())
                 for lab in xx}

    # ---------------------------------------------------------------- G. matched objects, detection, blending
    say("# G. detection and blending")
    im, dm = match(ns["ra"], ns["dec"], v2["RA"], v2["Dec"], 0.5)
    okm = im >= 0
    nn_md = nearest_other(ns["ra"], ns["dec"])
    nn_v2 = nearest_other(v2["RA"], v2["Dec"])
    iv, _ = match(v2["RA"], v2["Dec"], ns["ra"], ns["dec"], 0.5)
    SUM["matching"] = dict(md_matched_frac=float(okm.mean()), v2_matched_frac=float((iv >= 0).mean()),
                           n_md=len(ns["ra"]), n_v2=len(v2))
    say(f"matched within 0.5\": {okm.mean():.3f} of metadetect, {(iv >= 0).mean():.3f} of v2")
    ge = gcal[okm]
    ve = np.stack([v2["e1"][im[okm]], v2["e2"][im[okm]]], 1)
    corr = [float(np.corrcoef(ge[:, k], ve[:, k])[0, 1]) for k in range(2)]
    corr_flip = float(np.corrcoef(ge[:, 1], -ve[:, 1])[0, 1])
    SUM["matched_corr"] = dict(e1=corr[0], e2=corr[1], e2_if_flipped=corr_flip)
    # identical objects: calibrated per-object scatter of each method (w = 1), so precision per galaxy is
    # separated from the number of galaxies
    s_md = np.sqrt(0.5 * (ge[:, 0].var() + ge[:, 1].var()))
    s_v2 = np.sqrt(0.5 * (ve[:, 0].var() + ve[:, 1].var()))
    SUM["matched_scatter"] = dict(n=int(okm.sum()), sigma_md=float(s_md), sigma_v2=float(s_v2),
                                  info_ratio_w1=float((s_v2 / s_md) ** 2))
    say(f"identical objects ({okm.sum()}): calibrated scatter metadetect {s_md:.4f}, v2 {s_v2:.4f}; "
        f"information ratio at w = 1: {(s_v2 / s_md) ** 2:.3f}")
    say(f"matched-object correlation: e1 {corr[0]:.3f}, e2 {corr[1]:.3f} (e2 with opposite sign: {corr_flip:.3f})")
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.1))
    bins = np.logspace(np.log10(0.5), np.log10(30), 40)
    ax[0].hist(nn_md, bins=bins, histtype="step", color=C_MD, density=True, label="metadetect")
    ax[0].hist(nn_v2, bins=bins, histtype="step", color=C_V2, density=True, label="v2")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("nearest neighbour in own sample (″)")
    ax[0].legend(fontsize=7, frameon=False)
    # fraction of each sample's objects found by the other, against own nearest-neighbour distance
    nb_ = np.logspace(0, np.log10(30), 12)
    for arr, matched, col, lab in ((nn_md, okm, C_MD, "metadetect found in v2"),
                                   (nn_v2, iv >= 0, C_V2, "v2 found in metadetect")):
        xs, fs = [], []
        for lo, hi in zip(nb_[:-1], nb_[1:]):
            m = (arr >= lo) & (arr < hi)
            if m.sum() > 50:
                xs.append(np.sqrt(lo * hi))
                fs.append(matched[m].mean())
        ax[1].plot(xs, fs, "o-", ms=3, color=col, label=lab)
    ax[1].set_xlim(0.8, 30)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("nearest neighbour (″)")
    ax[1].set_ylabel("fraction matched")
    ax[1].legend(fontsize=7, frameon=False)
    # magnitudes: metadetect flux (zp 30) for both, through the match
    mag_md = 30 - 2.5 * np.log10(np.clip(ns["flux"], 1e-3, None))
    mb = np.linspace(19, 26.5, 31)
    ax[2].hist(mag_md, bins=mb, histtype="step", color=C_MD, label="metadetect (selected)")
    spm = sp["MAG_AUTO"][spi[spi >= 0]]
    ax[2].hist(spm, bins=mb, histtype="step", color=C_V2, label="v2 (MAG_AUTO)")
    ax[2].set_xlabel("r")
    if len(spm) and len(mag_md):
        ax[2].set_yscale("log")
    ax[2].legend(fontsize=7, frameon=False)
    dg = ge - ve
    xs, d1, d2, s1 = [], [], [], []
    for lo, hi in zip(nb_[:-1], nb_[1:]):
        m = (nn_md[okm] >= lo) & (nn_md[okm] < hi)
        if m.sum() > 100:
            xs.append(np.sqrt(lo * hi))
            d1.append(dg[m, 0].mean())
            d2.append(dg[m, 1].mean())
            s1.append(dg[m].std() / np.sqrt(m.sum()))
    ax[3].errorbar(xs, np.array(d1) * 1e3, np.array(s1) * 1e3, fmt="o", ms=3, color=C_MD, label="Δe1")
    ax[3].errorbar(np.array(xs) * 1.04, np.array(d2) * 1e3, np.array(s1) * 1e3, fmt="s", ms=3, color=C_X,
                   label="Δe2")
    ax[3].axhline(0, color="0.6", lw=0.8)
    ax[3].set_xlim(0.8, 30)
    ax[3].set_xscale("log")
    ax[3].set_xlabel("nearest neighbour (″)")
    ax[3].set_ylabel("⟨e$_{md}$ − e$_{v2}$⟩ × 10$^3$ (matched)")
    ax[3].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "G_blending.png")
    plt.close(fig)

    # ---------------------------------------------------------------- H. measurement choice
    say("# H. measurement choice")
    SUM["models"] = {r_["sample"]: dict(info=r_["info"], neff=r_["neff_h12"], sigma_e=r_["sigma_e_h12"],
                                        R=r_["R"]) for r_ in rows}

    # ---------------------------------------------------------------- cost, and depth: epochs used per cell
    tc_, tm_, wall, ne, cne, cnover = [], [], [], [], [], []
    for f in files:
        from astropy.io import fits
        with fits.open(f) as h:
            c = h["CELLS"].data
            tc_.append(c["t_coadd"].sum())
            tm_.append(c["t_mdet"].sum())
            wall.append(h[0].header["WALL"] * h[0].header["NPROC"])
            ne.append(np.mean(c["ne"]))
            cne.append(np.asarray(c["ne"]))
            cnover.append(np.asarray(c["nover"]) if "nover" in c.names else np.full(len(c), -1))
    cne, cnover = np.concatenate(cne), np.concatenate(cnover)
    say("# I. depth: epochs per cell")
    has_nover = (cnover >= 0).any()
    cell_arcmin2 = (cc.CENTRAL * cc.Tile(tiles[0]).scale / 60.0) ** 2
    dep = dict(mean_ne=float(cne.mean()), mean_nover=float(cnover[cnover >= 0].mean()) if has_nover else None,
               frac_cells_ne0=float((cne == 0).mean()),
               v2_mean_n_epoch_w=float(np.average(v2["N_EPOCH"], weights=w)))
    if has_nover:
        lost = cnover - cne
        dep["mean_lost"] = float(lost[cnover >= 0].mean())
        dep["frac_cells_lost_ge1"] = float((lost[cnover >= 0] >= 1).mean())
    per_ne = []
    for k in range(1, int(cne.max()) + 1):
        ncell = int((cne == k).sum())
        m = ns["cell_ne"] == k
        if ncell < 50 or m.sum() < 500:
            continue
        sel = {t: md[t]["cell_ne"] == k for t in BC.TYPES}
        R = response(md, sel)
        Rm = 0.5 * (R[0, 0] + R[1, 1])
        wm = ns["w"][m]
        A_k = ncell * cell_arcmin2             # unmasked fraction taken as the survey mean (a diagnostic)
        fmask = A / (len(cne) * cell_arcmin2)
        info_k = Rm ** 2 * wm.sum() ** 2 / np.sum(wm ** 2 * 0.5 * (ns["g1"][m] ** 2 + ns["g2"][m] ** 2)) / (A_k * fmask)
        per_ne.append(dict(ne=k, ncell=ncell, n=float(m.sum() / (A_k * fmask)), R=float(Rm), info=float(info_k)))
    dep["per_ne"] = per_ne
    if has_nover and per_ne:
        # information if each cell used every exposure covering it: the measured information-per-depth curve,
        # averaged over the cells' nover instead of their ne (depths beyond the curve take its last point)
        ks = np.array([r_["ne"] for r_ in per_ne])
        iv = np.array([r_["info"] for r_ in per_ne])

        def curve(k):
            return np.interp(np.clip(k, ks.min(), ks.max()), ks, iv)

        ok = (cne >= 1) & (cnover >= 1)
        dep["info_curve_at_ne"] = float(curve(cne[ok]).mean())
        dep["info_curve_at_nover"] = float(curve(cnover[ok]).mean())
        dep["ceiling_gain"] = dep["info_curve_at_nover"] / dep["info_curve_at_ne"]
        say(f"ceiling: information x{dep['ceiling_gain']:.3f} if cells used every covering exposure")
    SUM["depth"] = dep
    say(f"depth: {dep['mean_ne']:.2f} epochs per cell used, {dep['mean_nover']} cover the centre; "
        f"v2 weighted mean N_EPOCH {dep['v2_mean_n_epoch_w']:.2f}")
    for r_ in per_ne:
        say(f"  ne={r_['ne']}: {r_['ncell']} cells, n {r_['n']:.2f}, R {r_['R']:.3f}, info {r_['info']:.1f}")
    # per-tile information and response against mean epochs
    pt = []
    for tk in np.unique(ns["tile"]):
        sel = {t: md[t]["tile"] == tk for t in BC.TYPES}
        R = response(md, sel)
        m = sel["noshear"]
        wm = ns["w"][m]
        info_t = (0.5 * (R[0, 0] + R[1, 1])) ** 2 * wm.sum() ** 2 / np.sum(
            wm ** 2 * 0.5 * (ns["g1"][m] ** 2 + ns["g2"][m] ** 2))
        name = f"{tk // 1000}.{tk % 1000}"
        mv = v2["TILE_KEY"] == tk
        wv = w[mv]
        info_v = wv.sum() ** 2 / np.sum(wv ** 2 * e2m[mv]) if mv.any() else np.nan
        pt.append((tk, float(np.mean(ns["cell_ne"][m])), 0.5 * (R[0, 0] + R[1, 1]), info_t / areas[name],
                   info_v / areas[name]))
    pt = np.array(pt)
    SUM["per_tile"] = dict(tile=pt[:, 0].astype(int).tolist(), mean_ne=pt[:, 1].tolist(), R=pt[:, 2].tolist(),
                           info_md=pt[:, 3].tolist(), info_v2=pt[:, 4].tolist())
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    bb = np.arange(-0.5, max(cne.max(), cnover.max()) + 1.5)
    ax[0].hist(cne, bins=bb, histtype="step", color=C_MD, label="epochs used (whole CCD in cell)")
    if has_nover:
        ax[0].hist(cnover[cnover >= 0], bins=bb, histtype="step", color="0.4", ls="--",
                   label="exposures covering cell centre")
    ax[0].set_xlabel("epochs per cell")
    ax[0].set_ylabel("cells")
    ax[0].legend(fontsize=7, frameon=False)
    if per_ne:
        ks = [r_["ne"] for r_ in per_ne]
        ax[1].plot(ks, [r_["info"] for r_ in per_ne], "o-", color=C_MD, ms=3, label="metadetect information")
        ax[1].plot(ks, [r_["n"] for r_ in per_ne], "s--", color=C_X, ms=3, label="metadetect n (arcmin$^{-2}$)")
        ax[1].axhline(info_v2, color=C_V2, ls=":", lw=1, label="v2 information (all)")
    ax[1].set_xlabel("epochs used in cell")
    ax[1].set_ylabel("per arcmin$^2$")
    ax[1].legend(fontsize=7, frameon=False)
    ax[2].scatter(pt[:, 1], pt[:, 3] / pt[:, 4], s=6, color=C_MD)
    ax[2].axhline(1, color="0.6", lw=0.8)
    ax[2].set_xlabel("mean epochs per cell (tile)")
    ax[2].set_ylabel("information ratio md / v2 (tile)")
    fig.tight_layout()
    fig.savefig(out / "H_depth.png")
    plt.close(fig)
    SUM["cost"] = dict(core_s_coadd_per_tile=float(np.median(tc_)), core_s_mdet_per_tile=float(np.median(tm_)),
                       billed_core_h_per_tile=float(np.median(wall)) / 3600,
                       core_h_per_deg2=float(np.sum(wall)) / 3600 / (A / 3600),
                       mean_epochs_per_cell=float(np.mean(ne)))
    say(f"cost: {SUM['cost']}")
    (out / "summary.json").write_text(json.dumps(SUM, indent=1, default=float))
    (out / "log.txt").write_text("\n".join(LOG))


if __name__ == "__main__":
    main()
