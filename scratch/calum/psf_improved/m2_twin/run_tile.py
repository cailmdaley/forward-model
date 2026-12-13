"""Cut 75-px stamps for one (sim, tile) of the g2c25 twin from the simulated exposures and run genshear Moments
for each PSF arm across the size cuts (adapted from psf_lead/neon_genshear/run_tile.py).

  python run_tile.py <task> [arm ...]     task = sim_index * 25 + tile_index; arms default: released stamp

Differences from the real-data driver, because this is the twin:
* the twin has zero background and white Gaussian noise at a known rms per (exposure, CCD) (MultiBand_ImSim
  unions/twin.py, ccds.parquet): no background subtraction, no cosmic rays, sigma = that rms (x FSCALE);
* epochs come from geometry (every CCD of the 49 exposures whose pixels hold the object), as the twin catalogue
  has no EXP_ID_k/CCD_k columns; masks are the twin's shared (real) flag and weight maps;
* the object list is each sim's own ShapePipe detections (identical in both arms), so detection is inside m as
  for metacal; seeds come from the nearest truth galaxy so a galaxy draws the same symmetrising noise in all sims;
* PSF per arm and per sim from that arm's PSFEx .psf files.  'released' (1.0 px): the model grid, centred, with
  the object at its sub-pixel position in the stamp.  'stamp' (0.7 px + position stamp): the model resampled onto
  the native grid at the object's sub-pixel offset (ShapePipe native_psf_stamps), the object at the stamp centre,
  as neon_genshear did for the real stamp campaign.

Output: /scratch/cmurray/psf_improved/m2_twin/tiles/<arm>/<sim>/gs_<tile>.h5
"""
from __future__ import annotations

import os
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

import galsim
import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from genshear.api import Config, measure
from genshear.interface import StampBatch
from genshear.selection import Selection

CHUNK = 4096
HALF = C.STAMP_SIZE // 2
# arm -> (PSF model source arm, position handling).  'centred': model grid at zero offset, object at its sub-pixel
# position; 'offset': model resampled to the object's sub-pixel offset, object at the stamp centre.
# released_o and stamp_c are the separating test (model vs position handling).
ARM_SPEC = {"released": ("released", "centred"), "stamp": ("stamp", "offset"),
            "stamp_c": ("stamp", "centred"), "released_o": ("released", "offset")}


def load_cat(sim, tile):
    out = {}
    for arm in C.ARMS:
        with h5py.File(C.final_cat(arm, sim), "r") as f:
            out[arm] = f["patches"][C.simname(sim)][tile][:]
    a, b = out["released"], out["stamp"]
    assert len(a) == len(b) and np.array_equal(a["NUMBER"], b["NUMBER"]) and np.array_equal(a["XWIN_WORLD"], b["XWIN_WORLD"])
    return a


def truth_seeds(tile, ra, dec):
    ra0, dec0 = C.tile_centre(tile)
    cd = np.cos(np.radians(dec0))
    with fits.open(C.SHARED / "truth.fits", memmap=True) as h:
        t = h[1].data
        tra, tdec = np.asarray(t["RA"], np.float64), np.asarray(t["DEC"], np.float64)
        near = (np.abs(tdec - dec0) < 0.3) & (np.abs((tra - ra0) * cd) < 0.3)
        tid = np.asarray(t["ID"])[near].astype(np.int64)
        tra, tdec = tra[near], tdec[near]
    tree = cKDTree(np.stack([tra * cd, tdec], 1))
    d, i = tree.query(np.stack([ra * cd, dec], 1))
    return tid[i], d * 3600.0


def run(task: int, arms: list[str]) -> None:
    t0 = time.time()
    sim, tile = C.SIMS[task // 25], C.TILES[task % 25]
    outs = {a: C.SCRATCH_OUT / "tiles" / a / sim / f"gs_{tile}.h5" for a in arms}
    arms = [a for a in arms if not outs[a].exists()]
    if not arms:
        print(f"[{sim} {tile}] all outputs exist", flush=True)
        return
    rms_tab = C.load_rms()

    d = load_cat(sim, tile)
    keep = C.pre_mask(tile, d)
    sub = d[keep]
    n_obj = len(sub)
    ra, dec = sub["XWIN_WORLD"].astype(np.float64), sub["YWIN_WORLD"].astype(np.float64)
    number = sub["NUMBER"].astype(np.int64)
    tid, tdist = truth_seeds(tile, ra, dec)
    print(f"[{sim} {tile}] {len(d)} detections, {n_obj} after pre-cut; truth match median {np.median(tdist):.3f}\" "
          f"({time.time()-t0:.1f}s)", flush=True)

    tra0, tdec0 = C.tile_centre(tile)
    # flat epoch records
    E = {k: [] for k in ("obj", "stamp", "mask", "jac", "sig", "dxdy", "exp", "ccd")}
    P = {a: [] for a in arms}            # PSF stamp per epoch per arm (None when that arm's PSF fails the gate)
    noise_log = []
    for expnum in C.list_exposures():
        tfs = {a: tarfile.open(C.psf_tar(ARM_SPEC[a][0], sim, expnum)) for a in arms}
        img_h = fits.open(C.exp_image(sim, expnum), memmap=True)
        wgt_h = fits.open(C.exp_image(sim, expnum, "weight"), memmap=True)
        flg_h = fits.open(C.exp_image(sim, expnum, "flag"), memmap=True)
        try:
            for ccd in range(C.N_CCD):
                hd = img_h[ccd + 1].header
                ny, nx = int(hd["NAXIS2"]), int(hd["NAXIS1"])
                wcs = WCS(hd)
                cr, cdc = wcs.all_pix2world([nx / 2.0], [ny / 2.0], 0)
                if np.hypot((cr[0] - tra0) * np.cos(np.radians(tdec0)), cdc[0] - tdec0) > 0.25 * np.sqrt(2) + 0.22:
                    continue
                # only objects within 0.2 deg of the CCD centre (half-diagonal ~0.13 deg): far ones can make the
                # distortion inversion fail to converge (tasks 12, 35 of 30234702)
                cand = np.flatnonzero(np.hypot((ra - cr[0]) * np.cos(np.radians(cdc[0])), dec - cdc[0]) < 0.2)
                if cand.size == 0:
                    continue
                x, y = wcs.all_world2pix(ra[cand], dec[cand], 0)
                on = (x >= -0.5) & (x < nx - 0.5) & (y >= -0.5) & (y < ny - 0.5)
                if not on.any():
                    continue
                objs, x, y = cand[on], x[on], y[on]
                fscale = float(hd["FSCALE"])
                rms = rms_tab[(int(expnum), ccd)]
                data = img_h[ccd + 1].data
                bad = (np.asarray(flg_h[ccd + 1].data) != 0) | (np.asarray(wgt_h[ccd + 1].data) <= 0)
                if sim == "1z2z":     # check the noise: clipped std of unflagged pixels vs the true rms
                    v = np.asarray(data[::3, ::3], np.float64)[~bad[::3, ::3]]
                    s = 1.4826 * np.median(np.abs(v - np.median(v)))
                    for _ in range(5):
                        c = v[np.abs(v - np.median(v)) < 3 * s]
                        s = c.std() / 0.986572
                    noise_log.append((int(expnum), ccd, rms, s))
                ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
                dx, dy = x - ix, y - iy
                gw = galsim.GSFitsWCS(header=hd)
                psf_arm = {}
                for a in arms:
                    basis, info = C.read_psfex(tfs[a], expnum, ccd)
                    if not C.psf_ok(basis, info):
                        psf_arm[a] = None
                        continue
                    mod = C.eval_psfex_model(basis, info, x + 1.0, y + 1.0)
                    if ARM_SPEC[a][1] == "centred":
                        ps = C.native_psf_stamps(mod, info["PSF_SAMP"], None)
                    else:
                        ps = C.native_psf_stamps(mod, info["PSF_SAMP"], np.stack([dx, dy], 1))
                    psf_arm[a] = C.fit_size(ps)
                if all(v is None for v in psf_arm.values()):
                    continue
                for j, oi in enumerate(objs):
                    r0, c0 = iy[j] - HALF, ix[j] - HALF
                    ra0_, ca0 = max(r0, 0), max(c0, 0)
                    ra1, ca1 = min(r0 + C.STAMP_SIZE, ny), min(c0 + C.STAMP_SIZE, nx)
                    st = np.zeros((C.STAMP_SIZE, C.STAMP_SIZE), np.float32)
                    mk = np.ones((C.STAMP_SIZE, C.STAMP_SIZE), bool)
                    sl_s = (slice(ra0_ - r0, ra1 - r0), slice(ca0 - c0, ca1 - c0))
                    sl_i = (slice(ra0_, ra1), slice(ca0, ca1))
                    st[sl_s] = np.asarray(data[sl_i], np.float32) * fscale
                    mk[sl_s] = bad[sl_i]
                    st[mk] = 0.0
                    E["obj"].append(oi); E["stamp"].append(st); E["mask"].append(mk)
                    E["jac"].append(gw.jacobian(galsim.PositionD(float(x[j] + 1.0), float(y[j] + 1.0))).getMatrix())
                    E["sig"].append(rms * fscale); E["dxdy"].append((dx[j], dy[j]))
                    E["exp"].append(int(expnum)); E["ccd"].append(ccd)
                    for a in arms:
                        P[a].append(None if psf_arm[a] is None else psf_arm[a][j])
        finally:
            for h in (img_h, wgt_h, flg_h):
                h.close()
            for tf in tfs.values():
                tf.close()
    n_ep = len(E["obj"])
    print(f"[{sim} {tile}] cut {n_ep} epochs ({time.time()-t0:.1f}s)", flush=True)

    obj = np.asarray(E["obj"], np.int64)
    order = np.argsort(obj, kind="stable")
    obj = obj[order]
    stamps = np.stack(E.pop("stamp"))[order]
    masks = np.stack(E.pop("mask"))[order]
    jacs = np.asarray(E["jac"], np.float64)[order]
    sigs = np.asarray(E["sig"], np.float64)[order]
    dxdy = np.asarray(E["dxdy"], np.float64)[order]
    exps = np.asarray(E["exp"], np.int64)[order]
    ccds = np.asarray(E["ccd"], np.int32)[order]
    cfgs = [Config(estimator="moments", selection=Selection(snr=(C.SNR_LO, C.SNR_HI), size=(s, C.SIZE_HI)))
            for s in C.SIZE_CUTS]
    seeds = (np.uint64(1_000_003) * tid.astype(np.uint64)) + np.uint64(17)

    for a in arms:
        ta = time.time()
        ok = np.array([p is not None for p in P[a]], bool)[order]
        psf_list = [P[a][k] for k in order[ok]]
        sel = np.flatnonzero(ok)
        o_a = obj[sel]
        psfs_a = np.stack(psf_list) if psf_list else np.zeros((0, C.PSF_NATIVE_SIZE, C.PSF_NATIVE_SIZE), np.float32)
        cen = np.full((len(sel), 2), float(HALF))
        if ARM_SPEC[a][1] == "centred":
            cen[:, 0] += dxdy[sel, 1]
            cen[:, 1] += dxdy[sel, 0]
        start_all = np.concatenate([[0], np.cumsum(np.bincount(o_a, minlength=n_obj))]).astype(np.int64)
        nc = len(cfgs)
        res = dict(w=np.zeros((nc, n_obj)), we=np.zeros((nc, n_obj, 2)), Rw=np.zeros((nc, n_obj, 2, 2)),
                   e=np.zeros((n_obj, 2)), R=np.zeros((n_obj, 2, 2)), flags=np.full(n_obj, -1, np.int32),
                   n_epoch_used=np.zeros(n_obj, np.int32), lnsnr=np.full((nc, n_obj), np.nan),
                   ln_rho=np.full((nc, n_obj), np.nan), T_psf=np.full(n_obj, np.nan))
        for s0 in range(0, n_obj, CHUNK):
            s1 = min(s0 + CHUNK, n_obj)
            e0, e1 = int(start_all[s0]), int(start_all[s1])
            idx = sel[e0:e1]
            batch = StampBatch(images=stamps[idx], masks=masks[idx], psfs=psfs_a[e0:e1], jacobians=jacs[idx],
                               centres=cen[e0:e1], sigma=sigs[idx], obj_start=start_all[s0:s1 + 1] - e0,
                               seed=seeds[s0:s1], object_id=number[s0:s1])
            for ci, cfg in enumerate(cfgs):
                est = measure(batch, cfg)
                res["w"][ci, s0:s1] = est.w
                res["we"][ci, s0:s1] = est.w[:, None] * est.e
                res["Rw"][ci, s0:s1] = est.Rw
                res["lnsnr"][ci, s0:s1] = est.extra["lnsnr"]
                res["ln_rho"][ci, s0:s1] = est.extra["ln_rho"]
                if ci == 0:
                    res["e"][s0:s1], res["R"][s0:s1], res["flags"][s0:s1] = est.e, est.R, est.flags
                    res["n_epoch_used"][s0:s1] = est.extra["n_epoch_used"]
                    res["T_psf"][s0:s1] = est.extra["T_psf"]
            print(f"[{sim} {tile} {a}] measured {s1}/{n_obj} ({time.time()-ta:.1f}s)", flush=True)
        out = outs[a]
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".h5.tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs.update(dict(sim=sim, tile=tile, arm=a, n_obj=n_obj, snr_lo=C.SNR_LO, snr_hi=C.SNR_HI,
                                size_hi=C.SIZE_HI, genshear="ab77986", n_epoch_cut=n_ep, n_epoch_psf=len(sel)))
            f["cuts"] = np.array(C.SIZE_CUTS)
            f["NUMBER"], f["ra"], f["dec"] = number, ra, dec
            f["truth_id"], f["truth_dist"] = tid, tdist
            f["n_epoch_geom"] = np.bincount(obj, minlength=n_obj).astype(np.int32)
            f["n_epoch_psf"] = np.diff(start_all).astype(np.int32)
            for k, v in res.items():
                f.create_dataset(k, data=v, compression="gzip", compression_opts=1)
            if noise_log and a == arms[0]:
                f["noise_check"] = np.array(noise_log)      # (exp, ccd, true rms, clipped std of 1z2z pixels)
        os.replace(tmp, out)
        print(f"[{sim} {tile} {a}] wrote {out} ({time.time()-ta:.1f}s, total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    task = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "-" else int(os.environ["SLURM_ARRAY_TASK_ID"])
    run(task, sys.argv[2:] or list(C.ARMS))
