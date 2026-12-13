"""Real g2c25 data: does ShapePipe's native_psf_stamps Lanczos-3 resampling under-size the PSF against real reserve stars?

For each arm (released ee368461373a: 1.0 px, stamp_phase False; stamp 5f99f071450b: 0.7 px, stamp_phase True), at every
reserve star (full_starcat = the validation_psf stars) of a sample of exposures, HSM adaptive T in sky units
(use_sky_coords, local WCS of the real exposure CCD, as ShapePipe's validation measures it) of:
  raw   the model grid at its own sampling (pixel scale = PSF_SAMP x native), centred: what PSFEx holds
  c     native_psf_stamps(model, samp, None): native grid, centred (= raw for 1.0 px; the released galaxy PSF)
  o     native_psf_stamps(model, samp, offset): native grid at the star's sub-pixel offset (the stamp-campaign galaxy PSF)
and the star's own HSM_T_STAR (catalogue), plus the catalogue HSM_T_PSF as a check of the reproduction.

  python real_psf_check.py [n_exp] [twin]  -> out/{real,twin}_psf_check.json
"""
import json, os, sys, glob, tarfile, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import galsim
import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning
warnings.simplefilter("ignore", FITSFixedWarning)

CAMP = {"released": "ee368461373a", "stamp": "5f99f071450b"}
ROOT = "/scratch/cmurray/psf_improved/cache/campaign/{}/products"
EXPDIR = "/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/exposures"


def T_sky(img, jac):
    """HSM adaptive T = 2 sigma^2 (arcsec^2) with use_sky_coords, as ShapePipe's _hsm_columns (sigma_to_T)."""
    r = galsim.hsm.FindAdaptiveMom(galsim.Image(np.asarray(img, np.float64), wcs=jac), strict=False,
                                   use_sky_coords=True)
    return 2 * r.moments_sigma ** 2 if r.moments_status == 0 else np.nan


TWIN = len(sys.argv) > 2 and sys.argv[2] == "twin"
if TWIN:     # the same test on the twin's own reserve stars (1z2z sim): arms released / stamp of the twin
    CAMP = {"released": "released", "stamp": "stamp"}
    ROOT = "/scratch/cmurray/psf_improved/twin/g2c25/{}/1z2z_skills_river1/sp_products"


def starcat(root, c):
    return f"{root}/full_starcat_1z2z_skills_river1.hdf5" if TWIN else f"{root}/full_starcat_river-g2c25-{c}.hdf5"


def exp_header(e, ccd, cache={}):
    if e not in cache:
        cache.clear()
        cache[e] = fits.open(str(C.exp_image("1z2z", e)) if TWIN else f"{EXPDIR}/{e}p.fits.fz", memmap=True)
    return cache[e][ccd + 1].header


def main(n_exp):
    out_rows = {a: [] for a in CAMP}
    with h5py.File(starcat(ROOT.format(CAMP['released']), CAMP['released'])) as f:
        exps = sorted(f["exposures"].keys())
    exps = exps[:: max(1, len(exps) // n_exp)][:n_exp]
    for a, c in CAMP.items():
        root = ROOT.format(c)
        with h5py.File(starcat(root, c)) as f:
            for e in exps:
                d = f["exposures"][e][:]
                d = d[(d["HSM_FLAG_STAR"] == 0) & (d["HSM_FLAG_PSF"] == 0)]
                tar = glob.glob(f"{root}/exp/*/{e}/psf/{e}.tar")[0]
                with tarfile.open(tar) as tf:
                    for ccd in np.unique(d["CCD_NB"]):
                        s = d[d["CCD_NB"] == ccd]
                        basis, info = C.read_psfex(tf, e, int(ccd))
                        if basis is None:
                            continue
                        gw = galsim.GSFitsWCS(header=exp_header(e, int(ccd)))
                        X, Y = s["X"].astype(float), s["Y"].astype(float)       # XWIN_IMAGE, 1-based
                        mod = C.eval_psfex_model(basis, info, X, Y)
                        samp = info["PSF_SAMP"]
                        # offset from the stamp-centre pixel; ShapePipe measures it from the X_IMAGE pixel, which can differ
                        # by a whole pixel: T is invariant to that (Lanczos weights are periodic under integer shifts)
                        off = np.stack([X - 1 - np.round(X - 1), Y - 1 - np.round(Y - 1)], 1)
                        st_c = C.native_psf_stamps(mod, samp, None)
                        st_o = C.native_psf_stamps(mod, samp, off)
                        for j in range(len(s)):
                            jac = gw.jacobian(galsim.PositionD(X[j], Y[j]))
                            jraw = galsim.JacobianWCS(*(np.array(jac.getMatrix()).ravel() * samp))
                            out_rows[a].append((int(e), int(ccd), off[j, 0], off[j, 1],
                                                T_sky(mod[j] / mod[j].sum(), jraw), T_sky(st_c[j], jac),
                                                T_sky(st_o[j], jac), float(s["HSM_T_STAR"][j]), float(s["HSM_T_PSF"][j]),
                                                float(s["SNR"][j])))
                print(a, e, len(out_rows[a]), flush=True)
    res = {"exposures": exps}
    rng = np.random.default_rng(0)

    def med(x):
        x = x[np.isfinite(x)]
        b = [np.median(rng.choice(x, len(x))) for _ in range(300)]
        return [float(np.median(x)), float(np.std(b)), int(len(x))]
    for a, rows in out_rows.items():
        r = np.array(rows)
        np.save(C.SCRATCH_OUT / f"{'twin' if TWIN else 'real'}_psf_check_{a}.npy", r)
        dx, dy, Traw, Tc, To, Ts, Tcat = r[:, 2], r[:, 3], r[:, 4], r[:, 5], r[:, 6], r[:, 7], r[:, 8]
        om = np.hypot(dx, dy)
        o = {}
        for name, sel in [("all", om >= 0), ("|off|<0.25", om < 0.25), ("0.25-0.5", (om >= 0.25) & (om < 0.5)),
                          ("|off|>=0.5", om >= 0.5)]:
            o[name] = {"(T_o-T_c)/T_c": med((To / Tc - 1)[sel]), "(T_c-T_raw)/T_raw": med((Tc / Traw - 1)[sel]),
                       "(T_o-T_raw)/T_raw": med((To / Traw - 1)[sel]),
                       "(T_star-T_raw)/T_raw": med((Ts / Traw - 1)[sel]), "(T_star-T_c)/T_c": med((Ts / Tc - 1)[sel]),
                       "(T_star-T_o)/T_o": med((Ts / To - 1)[sel]),
                       "check: (T_cat_psf - T_shapepipe_way)/T": med((Tcat / (To if a == "stamp" else Tc) - 1)[sel])}
        res[a] = o
        for name, v in o.items():
            print(a, name, {k: f"{1e3*x[0]:+.2f}±{1e3*x[1]:.2f}e-3 (n={x[2]})" for k, x in v.items()})
    json.dump(res, open(C.PROJ_OUT / f"{'twin' if TWIN else 'real'}_psf_check.json", "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
