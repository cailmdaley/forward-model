"""Side request (faint-end PSF leakage): genshear m, selected count and one-point PSF leakage alpha in magnitude bins,
per arm, at size cuts 0.4 and 0.707 (S/N > 10).

Bins on (a) the sim's own ShapePipe MAG_AUTO (measured; each sim's own value, so bin membership can differ between
+-g: a bin-migration term not in genshear's Rw) and (b) the truth MAG_R of the nearest truth galaxy (identical in
every sim, so no migration; but a blend gets the nearest galaxy's magnitude).
alpha on 1z2z: regression of calibrated genshear shear on the PSF ellipticity of the arm's model at the object
(final_cat NGMIX_G{1,2}_PSF_ORIG_NOSHEAR of that arm), alpha_i = sum w e_i (p_i - <p_i>_w) / (Rbar_ii sum w (p_i - <p_i>_w)^2),
Rbar_ii = sum Rw_ii / sum w, objects with a valid PSF ellipticity only.

  python magbins.py [tiles_glob_ok]   -> out/m2_twin_magbins.json
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import h5py
import numpy as np
from astropy.io import fits

EDGES = [15.0, 22.0, 23.0, 24.0, 24.5, 30.0]
CUTS = (0.707, 0.4)
PAIRS = {0: ("1p2z", "1m2z"), 1: ("1z2p", "1z2m")}
NB = len(EDGES) - 1


def gs_file(arm, sim, tile):
    return C.SCRATCH_OUT / "tiles" / arm / sim / f"gs_{tile}.h5"


def main():
    arms = [a for a in C.ARMS if all(gs_file(a, s, t).exists() for s in C.SIMS for t in C.TILES)]
    tiles = C.TILES
    if not arms:      # pilot mode: whatever tiles are complete for the released arm
        arms = ["released"]
        tiles = [t for t in C.TILES if all(gs_file("released", s, t).exists() for s in C.SIMS)]
    nt = len(tiles)
    with fits.open(C.SHARED / "truth.fits", memmap=True) as h:
        tmag = np.asarray(h[1].data["MAG_R"], np.float64)
    ci_of = {s: list(C.SIZE_CUTS).index(s) for s in CUTS}
    # sums[arm][binning][sim]: we (nt, ncut, NB, 2), Rw (nt, ncut, NB, 2, 2), sw (nt, ncut, NB)
    S = {a: {b: {sim: [np.zeros((nt, 2, NB, 2)), np.zeros((nt, 2, NB, 2, 2)), np.zeros((nt, 2, NB))] for sim in C.SIMS}
             for b in ("mag_auto", "truth")} for a in arms}
    # alpha sums on 1z2z: per arm, binning, cut, bin, comp: [sum w, sum w p, sum w p^2, sum we, sum we p, sum Rw_ii]
    A = {a: {b: np.zeros((nt, 2, NB, 2, 6)) for b in ("mag_auto", "truth")} for a in arms}
    for a in arms:
        for sim in C.SIMS:
            with h5py.File(C.final_cat(a, sim), "r") as fc:
                for ti, tile in enumerate(tiles):
                    d = fc["patches"][C.simname(sim)][tile][:]
                    dp = d[C.pre_mask(tile, d)]
                    with h5py.File(gs_file(a, sim, tile), "r") as f:
                        assert np.array_equal(f["NUMBER"][:], dp["NUMBER"].astype(np.int64))
                        we, Rw, w, tid = f["we"][:], f["Rw"][:], f["w"][:], f["truth_id"][:]
                    bins = {"mag_auto": np.digitize(dp["MAG_AUTO"], EDGES) - 1, "truth": np.digitize(tmag[tid], EDGES) - 1}
                    p = np.stack([dp["NGMIX_G1_PSF_ORIG_NOSHEAR"], dp["NGMIX_G2_PSF_ORIG_NOSHEAR"]], 1).astype(float)
                    pok = (p[:, 0] != -10) & (p[:, 1] != -10) & np.all(np.isfinite(p), 1)
                    for bn, bi in bins.items():
                        for k, s in enumerate(CUTS):
                            ci = ci_of[s]
                            for j in range(NB):
                                m = bi == j
                                S[a][bn][sim][0][ti, k, j] = we[ci, m].sum(0)
                                S[a][bn][sim][1][ti, k, j] = Rw[ci, m].sum(0)
                                S[a][bn][sim][2][ti, k, j] = w[ci, m].sum()
                                if sim == "1z2z":
                                    mm = m & pok
                                    for c in range(2):
                                        ww, pp, ee = w[ci, mm], p[mm, c], we[ci, mm, c]
                                        A[a][bn][ti, k, j, c] = [ww.sum(), (ww * pp).sum(), (ww * pp * pp).sum(),
                                                                 ee.sum(), (ee * pp).sum(), Rw[ci, mm, c, c].sum()]

    def m_of(Sb, keep, k, j):
        o = {}
        for comp, (sp, sm) in PAIRS.items():
            g = []
            for sim in (sp, sm):
                g.append(np.linalg.solve(Sb[sim][1][keep, k, j].sum(0), Sb[sim][0][keep, k, j].sum(0))[comp])
            o[f"m{comp+1}"] = (g[0] - g[1]) / (2 * C.G_IN) - 1
        return o

    def alpha_of(Ab, keep, k, j):
        o = {}
        for c in range(2):
            sw, swp, swpp, se, sep, sR = Ab[keep, k, j, c].sum(0)
            pbar = swp / sw
            o[f"alpha{c+1}"] = (sep - pbar * se) / ((sR / sw) * (swpp - sw * pbar ** 2))
        return o

    def jk(fn):
        full = fn(np.ones(nt, bool))
        if nt < 3:
            return {k: [float(v), float("nan")] for k, v in full.items()}
        reps = []
        for t in range(nt):
            kk = np.ones(nt, bool); kk[t] = False
            reps.append(fn(kk))
        return {k: [float(full[k]), float(np.sqrt((nt - 1) / nt * np.sum((np.array([r[k] for r in reps])
                     - np.mean([r[k] for r in reps])) ** 2)))] for k in full}

    out = {"edges": EDGES, "n_tiles": nt, "arms": arms, "rows": []}
    for a in arms:
        for bn in ("mag_auto", "truth"):
            for k, s in enumerate(CUTS):
                for j in range(NB):
                    row = dict(arm=a, binning=bn, cut=s, bin=[EDGES[j], EDGES[j + 1]],
                               sum_w_1z2z=float(S[a][bn]["1z2z"][2][:, k, j].sum()))
                    row.update(jk(lambda kk: m_of(S[a][bn], kk, k, j)))
                    row.update(jk(lambda kk: alpha_of(A[a][bn], kk, k, j)))
                    out["rows"].append(row)
                    f = lambda v: f"{1e3*v[0]:+7.1f}±{1e3*v[1]:5.1f}"
                    g = lambda v: f"{v[0]:+.3f}±{v[1]:.3f}"
                    print(f"{a:8s} {bn:8s} s>{s:<5} {EDGES[j]:4.1f}-{EDGES[j+1]:4.1f} sum_w {row['sum_w_1z2z']:9.0f} "
                          f"m1 {f(row['m1'])} m2 {f(row['m2'])} (e-3)  alpha1 {g(row['alpha1'])} alpha2 {g(row['alpha2'])}")
    C.PROJ_OUT.mkdir(exist_ok=True)
    json.dump(out, open(C.PROJ_OUT / "m2_twin_magbins.json", "w"), indent=1)


if __name__ == "__main__":
    main()
