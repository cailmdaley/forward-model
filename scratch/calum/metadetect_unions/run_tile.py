"""Metadetection on one UNIONS tile: cell coadds (cellcoadd.py), then metadetect on every cell.

Config follows DES Y6's metadetect-v10 (Yamamoto et al. 2025, arXiv:2501.05665, Appendix A): metacal step 0.01,
fitgauss PSF reconvolution, the five shear types, the noise image used for noise symmetrisation, sxdes detection
defaults, fixed fit boxes, uberseg, mfrac smoothed with a 2" Gaussian. The fitters are DES's two (pgauss and gauss
with 2" weights) plus wmom with a 1.2" weight (the Rubin/Sheldon et al. 2023 choice), so the measurement can be
chosen on the data. DES's 48-px box (12.6") becomes 64 px (11.9") at UNIONS's pixel scale.

Positions (``sx_row_noshear``, ``sx_col_noshear``) are metadetect's, de-sheared; a detection is kept if it lies in its cell's central
100 x 100 px and in the tile's unique area. Shapes are in the cell's (u, v) frame, u along +x (west on these tiles).

Usage: python run_tile.py TILE OUTDIR [--ncell N] [--cells i,j;i,j] [--nproc P] [--seed S]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import cellcoadd as cc  # noqa: E402

CONFIG = {
    "metacal": {"psf": "fitgauss", "types": ["noshear", "1p", "1m", "2p", "2m"], "use_noise_image": True,
                "step": 0.01},
    "fitters": [
        {"model": "wmom", "weight": {"fwhm": 1.2}, "symmetrize": False},
        {"model": "pgauss", "weight": {"fwhm": 2.0}, "symmetrize": False},
        {"model": "gauss", "weight": {"fwhm": 2.0}, "symmetrize": False, "coadd": False},
    ],
    "sx": None,
    "nodet_flags": 0,
    "bmask_flags": 2 ** 30,
    "mfrac_fwhm": 2,
    "meds": {"box_padding": 2, "box_type": "iso_radius", "max_box_size": 64, "min_box_size": 64, "rad_fac": 2,
             "rad_min": 4, "weight_type": "uberseg"},
}
TYPES = CONFIG["metacal"]["types"]

_G = {}


def _init(tile, ccds, boxes, seed, simulate):
    _G.update(tile=tile, ccds=ccds, boxes=boxes, seed=seed, sim=simulate)


def mbobs_for(cell, image, noise, scale):
    import ngmix
    h = (cc.PSF_SIZE - 1) / 2.0
    pj = ngmix.DiagonalJacobian(scale=scale, row=h, col=h)
    psf_obs = ngmix.Observation(cell.psf, weight=np.full(cell.psf.shape, 1.0 / (1e-3 * cell.psf.max()) ** 2),
                                jacobian=pj)
    c = (cc.CELL - 1) / 2.0
    jac = ngmix.DiagonalJacobian(scale=scale, row=c, col=c)
    obs = ngmix.Observation(np.asarray(image, np.float64), weight=np.full(image.shape, 1.0 / cell.sigma ** 2),
                            bmask=np.zeros(image.shape, np.int32), ormask=np.zeros(image.shape, np.int32),
                            noise=np.asarray(noise, np.float64), jacobian=jac, psf=psf_obs,
                            mfrac=cell.mfrac.astype(np.float64))
    ol = ngmix.ObsList()
    ol.append(obs)
    mb = ngmix.MultiBandObsList()
    mb.append(ol)
    return mb


RECON_CAP = None      # None: ngmix's fitgauss (round target, ellipticity dilation capped at 1.1)


def recon_psf(psfobs, rng, cap):
    """ngmix's fitgauss reconvolution target with the ellipticity dilation capped at ``cap`` instead of 1.1.

    The target is a round Gaussian; its size must cover the PSF's major axis, or deconvolving the PSF amplifies noise
    along that axis. ngmix sizes it from the largest eigenvalue of the PSF's moment matrix but caps the dilation at
    1.1, which binds at |e| ~ 0.1. Half of the UNIONS PSFEx models are rounder than that and half are not
    (psf_survey.py); DES PSFs (|e| ~ 0.02-0.04) never reach the cap.
    """
    import galsim
    from ngmix.admom import AdmomFitter
    from ngmix.guessers import GMixPSFGuesser
    from ngmix.runners import run_psf_fitter
    from ngmix import moments
    res = run_psf_fitter(obs=psfobs, fitter=AdmomFitter(rng=rng), guesser=GMixPSFGuesser(rng=rng, ngauss=1), ntry=4)
    if res["flags"] != 0:
        return "fitgauss"
    (e1, e2), T = res["e"], res["T"]
    irr, irc, icc = moments.e2mom(e1, e2, T)
    lam = np.linalg.eigvalsh(np.array([[irr, irc], [irc, icc]])).max()
    dil = min(1.0 + 2.0 * (np.sqrt(lam / (T / 2.0)) - 1.0), cap)
    return galsim.Gaussian(sigma=np.sqrt(T * dil / 2.0), flux=psfobs.image.sum())


def measure(tile, cell, image, noise, rng):
    """metadetect on one cell image; detections in the central region and the tile's unique area, per type."""
    import metadetect
    mb = mbobs_for(cell, image, noise, tile.scale)
    cfg = dict(CONFIG)
    if RECON_CAP is not None:
        cfg["metacal"] = dict(CONFIG["metacal"], psf=recon_psf(mb[0][0].psf, rng, RECON_CAP))
    res = metadetect.do_metadetect(cfg, mb, rng)
    out = {}
    for t in TYPES:
        d = res.get(t)
        if d is None or len(d) == 0:
            out[t] = None
            continue
        r, c = d["sx_row_noshear"], d["sx_col_noshear"]         # de-sheared, so the cut is shear-independent
        keep = (r >= cc.BUF) & (r < cc.BUF + cc.CENTRAL) & (c >= cc.BUF) & (c < cc.BUF + cc.CENTRAL)
        x, y = cell.ox + c, cell.oy + r
        keep &= tile.in_unique(x, y)
        d = d[keep]
        ra, dec = tile.wcs.all_pix2world(x[keep], y[keep], 0)
        out[t] = dict(data=d, ra=ra, dec=dec, x=x[keep], y=y[keep])
    return out


def run_cell(ij):
    i, j = ij
    tile, ccds, boxes = _G["tile"], _G["ccds"], _G["boxes"]
    simulate = _G.get("sim", False)
    if simulate:  # every tile its own scene and noise; without the tile, all tiles repeated one scene set
        rng = np.random.RandomState(np.random.SeedSequence([_G["seed"], int(tile.name.replace(".", "")), i, j]).generate_state(1)[0])
    else:
        rng = np.random.RandomState((_G["seed"] * 1_000_003 + i * 1009 + j) % 2 ** 31)
    t0 = time.time()
    ox, oy = tile.cell_origin(i, j)
    xc, yc = ox + cc.CELL / 2, oy + cc.CELL / 2
    over = (boxes[:, 0] <= xc) & (boxes[:, 1] >= xc) & (boxes[:, 2] <= yc) & (boxes[:, 3] >= yc)
    nover = len({ccds[k].e for k in np.flatnonzero(over)})      # exposures covering the cell centre at all
    epoch_sim = _G.get("sim_epoch", False)
    render = None
    if epoch_sim:
        import sim
        import sim_epoch
        srng = np.random.RandomState(rng.randint(2 ** 31))
        sc = sim.scene(srng, tile.scale, cc.CELL)
        render = sim_epoch.make_render(sc, ox, oy, tile.scale, trails=_G.get("trails", ()),
                                       psf_err=_G.get("psf_err"), seed=_G["seed"])
    cell = cc.make_cell(tile, ccds, boxes, i, j, rng, nnoise=2 if simulate and not epoch_sim else 1, render=render)
    t1 = time.time()
    if cell is None:
        return ij, None, dict(ne=0, nover=nover, t_coadd=t1 - t0, t_mdet=0.0)
    meta = dict(ne=len(cell.epochs), nover=nover, sigma=cell.sigma, t_coadd=t1 - t0, mfrac_mean=float(cell.mfrac.mean()),
                epochs=cell.epochs, psf_peak=float(cell.psf.max()))
    meta["lsb_rms"], meta["lsb_mean"] = cc.lsb_stat(cell.image, cell.noise)
    if _G.get("coadd_only"):
        meta["t_mdet"] = 0.0
        return ij, None, meta
    try:
        if epoch_sim:
            out = {}
            mseed = srng.randint(2 ** 31)
            for sign in "pm":
                o = measure(tile, cell, cell.arms[sign], cell.noise, np.random.RandomState(mseed))
                out.update({f"{sign}_{t}": v for t, v in o.items()})
            meta["nsim_gal"] = len(sc["mag"])
        elif not simulate:
            out = measure(tile, cell, cell.image, cell.noise, rng)
        else:
            import sim
            srng = np.random.RandomState(rng.randint(2 ** 31))
            sc = sim.scene(srng, tile.scale, cc.CELL)
            out = {}
            mseed = srng.randint(2 ** 31)                  # the same metacal noise draws in both arms
            for sign, g in (("p", sim.SHEAR), ("m", -sim.SHEAR)):
                img = sim.render(sc, g, cell.psf, tile.scale, cc.CELL) + cell.noise
                o = measure(tile, cell, img, cell.noise2, np.random.RandomState(mseed))
                out.update({f"{sign}_{t}": v for t, v in o.items()})
            meta["nsim_gal"] = len(sc["mag"])
    except Exception as exc:                                           # noqa: BLE001 - record and carry on
        meta.update(t_mdet=time.time() - t1, error=repr(exc))
        return ij, None, meta
    meta["t_mdet"] = time.time() - t1
    return ij, out, meta


def write(tile, results, metas, outdir, args, wall):
    from astropy.io import fits
    from astropy.table import Table
    hdus = [fits.PrimaryHDU()]
    hdus[0].header["TILE"] = tile.name
    hdus[0].header["NCELLS"] = len(metas)
    hdus[0].header["WALL"] = wall
    hdus[0].header["NPROC"] = args.nproc
    hdus[0].header["SIM"] = bool(args.sim)
    hdus[0].header["SIMEPOCH"] = bool(args.sim_epoch)
    hdus[0].header["PSFERR"] = str(args.psf_err)
    hdus[0].header["TRAILS"] = json.dumps(_G.get("trails", []))[:60]
    if _G.get("trails"):
        hdus.append(fits.BinTableHDU(Table(rows=[(t["exp"], t["x"], t["y"], t["ang"], t["peak"]) for t in _G["trails"]],
                                           names=("exp", "x", "y", "ang", "peak")), name="SIMTRAILS"))
    hdus[0].header["EDGE"] = args.edge
    hdus[0].header["MAXPSFE"] = -1.0 if args.max_psf_e is None else args.max_psf_e
    hdus[0].header["NPSFREJ"] = len(cc.REJECTED_PSF)
    hdus[0].header["RECONCAP"] = -1.0 if args.recon_cap is None else args.recon_cap
    hdus[0].header["RECONPSF"] = args.recon_psf
    types = [f"{s}_{t}" for s in "pm" for t in TYPES] if args.sim else TYPES
    for t in types:
        parts = []
        for ij, out in results.items():
            if out is None or out.get(t) is None:
                continue
            o = out[t]
            if len(o["data"]) == 0:
                continue
            tab = Table(o["data"])
            for name in list(tab.colnames):
                if tab[name].ndim > 1 and tab[name].shape[1] == 2 and tab[name].ndim == 2:
                    tab[name + "_1"], tab[name + "_2"] = tab[name][:, 0], tab[name][:, 1]
                    del tab[name]
                elif tab[name].ndim > 2:
                    arr = np.asarray(tab[name]).reshape(len(tab), -1)
                    for k in range(arr.shape[1]):
                        tab[f"{name}_{k}"] = arr[:, k]
                    del tab[name]
            tab["ra"], tab["dec"], tab["tile_x"], tab["tile_y"] = o["ra"], o["dec"], o["x"], o["y"]
            tab["cell_i"], tab["cell_j"] = ij[0], ij[1]
            m = metas[ij]
            tab["cell_ne"], tab["cell_sigma"] = m["ne"], m["sigma"]
            parts.append(tab)
        if parts:
            from astropy.table import vstack
            tab = vstack(parts, metadata_conflicts="silent")
        else:
            tab = Table()
        h = fits.BinTableHDU(tab, name=t)
        hdus.append(h)
    rows = []
    for (i, j), m in metas.items():
        rows.append((i, j, m.get("ne", 0), m.get("nover", -1), m.get("sigma", np.nan), m.get("t_coadd", 0.0), m.get("t_mdet", 0.0),
                     m.get("mfrac_mean", np.nan), m.get("lsb_rms", np.nan), m.get("lsb_mean", np.nan),
                     m.get("error", "")[:200]))
    cells = Table(rows=rows, names=("i", "j", "ne", "nover", "sigma", "t_coadd", "t_mdet", "mfrac_mean", "lsb_rms",
                                    "lsb_mean", "error"))
    hdus.append(fits.BinTableHDU(cells, name="CELLS"))
    ep = [(i, j, e, c, w, f, r) for (i, j), m in metas.items() for (e, c, w, f, r) in m.get("epochs", [])]
    if ep:
        hdus.append(fits.BinTableHDU(Table(rows=ep, names=("i", "j", "exp", "ccd", "w", "masked", "affine_res")),
                                     name="EPOCHS"))
    path = Path(outdir) / (f"sim_{tile.name}.fits" if args.sim else f"mdet_{tile.name}.fits")
    tmp = path.with_suffix(".fits.tmp")
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("outdir")
    ap.add_argument("--ncell", type=int, default=0, help="only the first N cells (by distance from the centre)")
    ap.add_argument("--cells", default="")
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sim", action="store_true", help="paired +-0.02 image simulation on the real cells (sim.py)")
    ap.add_argument("--sim-epoch", action="store_true",
                    help="paired simulation drawn per epoch with each CCD's PSFEx (sim_epoch.py); implies --sim")
    ap.add_argument("--psf-err", default=None,
                    help="with --sim-epoch: 'SIG_E,SIG_S' per-CCD PSF-model error in the rendering, e.g. 0.0025,0.005")
    ap.add_argument("--trail-frac", type=float, default=0.0,
                    help="with --sim-epoch: probability that the tile carries one satellite trail")
    ap.add_argument("--edge", type=int, default=cc.EDGE, help="CCD edge buffer in px (DES Y6: 48)")
    ap.add_argument("--max-psf-e", type=float, default=None, help="skip CCDs whose PSF |e| exceeds this")
    ap.add_argument("--recon-psf", default="fitgauss", choices=["fitgauss", "gauss"],
                    help="metacal reconvolution target: fitgauss (DES Y6; moment-sized) or gauss (sized from the PSF's "
                         "Fourier transform, robust to trailed profiles)")
    ap.add_argument("--recon-cap", type=float, default=None,
                    help="cap on fitgauss's ellipticity dilation (ngmix: 1.1); default: ngmix's fitgauss")
    ap.add_argument("--coadd-only", action="store_true", help="coadd and per-cell statistics only (CELLS, EPOCHS)")
    args = ap.parse_args()
    if args.sim_epoch:
        args.sim = True
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    T0 = time.time()
    cc.EDGE = args.edge                  # read when the CCDs are loaded below; forked workers inherit it
    cc.MAX_PSF_E = args.max_psf_e
    global RECON_CAP
    RECON_CAP = args.recon_cap
    CONFIG["metacal"]["psf"] = args.recon_psf          # module global, so forked workers inherit it
    _G["coadd_only"] = args.coadd_only
    tile = cc.Tile(args.tile)
    tmp = Path(os.environ.get("SLURM_TMPDIR", tempfile.mkdtemp()))
    ccds, missing = cc.load_ccds(tile, tmp)
    boxes = cc.ccd_boxes(tile, ccds)
    if args.sim_epoch:
        import sim_epoch
        _G["sim_epoch"] = True
        _G["psf_err"] = None if args.psf_err is None else tuple(float(v) for v in args.psf_err.split(","))
        _G["trails"] = sim_epoch.draw_trails(np.random.RandomState((args.seed * 7919 + int(tile.name.replace(".", ""))) % 2 ** 31), tile,
                                             ccds, args.trail_frac)
        print(f"[{tile.name}] epoch sim, psf_err {_G['psf_err']}, trails {_G['trails']}", flush=True)
    print(f"[{tile.name}] {len(ccds)} CCDs from {len(set(c.e for c in ccds))} exposures in {time.time() - T0:.0f} s;"
          f" missing {missing}", flush=True)
    if args.cells:
        cells = [tuple(int(v) for v in s.split(",")) for s in args.cells.split(";")]
    else:
        n = tile.ncell
        cells = [(i, j) for j in range(n) for i in range(n)]
        if args.ncell:
            m = (n - 1) / 2
            cells = sorted(cells, key=lambda ij: (ij[0] - m) ** 2 + (ij[1] - m) ** 2)[:args.ncell]
    results, metas = {}, {}
    T1 = time.time()
    with Pool(args.nproc, initializer=_init, initargs=(tile, ccds, boxes, args.seed, args.sim)) as pool:
        for k, (ij, out, meta) in enumerate(pool.imap_unordered(run_cell, cells, chunksize=4)):
            results[ij], metas[ij] = out, meta
            if (k + 1) % 500 == 0:
                print(f"[{tile.name}] {k + 1}/{len(cells)} cells, {time.time() - T1:.0f} s", flush=True)
    wall = time.time() - T0
    import pickle
    raw = Path(args.outdir) / f"raw_{'sim_' if args.sim else ''}{tile.name}.pkl"
    with open(raw, "wb") as fh:                    # kept until the FITS is written, so a writer bug costs no compute
        pickle.dump(dict(results=results, metas=metas, wall=wall), fh)
    path = write(tile, results, metas, args.outdir, args, wall)
    raw.unlink()
    key = "p_noshear" if args.sim else "noshear"
    nobj = sum(len(o[key]["data"]) for o in results.values() if o and o.get(key))
    tc = np.array([m["t_coadd"] for m in metas.values()])
    tm = np.array([m["t_mdet"] for m in metas.values()])
    nerr = sum(1 for m in metas.values() if m.get("error"))
    print(f"[{tile.name}] {len(cells)} cells, {nobj} noshear objects, {nerr} errors; coadd {tc.sum():.0f} s, "
          f"mdet {tm.sum():.0f} s (core); wall {wall:.0f} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
