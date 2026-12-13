"""m, c of genshear Moments on the g2c25 twin from +-g pairs, per arm and size cut; delete-one-tile jackknife
(each tile removed from every sim and both arms at once); paired stamp - released and cut - 0.707 differences;
metacal (ShapePipe ngmix columns, unweighted, R = R_gamma + R_S) on the same objects; information ratio.

  python analyze.py [arm ...]       -> out/m2_twin.json and a printed table
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

import h5py
import numpy as np

G = C.G_IN
PAIRS = {0: ("1p2z", "1m2z"), 1: ("1z2p", "1z2m")}
STEP = 0.01
SIG_REF = 0.26
AREA_ARCMIN2 = 25 * 0.25 * 3600.0          # 25 tiles of 0.5 x 0.5 deg (unique areas tile the field)


def gs_file(arm, sim, tile):
    return C.SCRATCH_OUT / "tiles" / arm / sim / f"gs_{tile}.h5"


def load_cat(sim, tile):
    with h5py.File(C.final_cat("released", sim), "r") as f:
        return f["patches"][C.simname(sim)][tile][:]


def mcal_sums(d, slo, nlo=C.SNR_LO):
    """Per-tile metacal sums: [N, g1, g2, Rg11, Rg22, N1p, g1_1p, N1m, g1_1m, N2p, g2_2p, N2m, g2_2m, sg1^2, sg2^2]."""
    def sel(t):
        T, Tr = d[f"NGMIX_T_{t}"].astype(float), d[f"NGMIX_T_PSF_RECONV_{t}"].astype(float)
        s = T / np.where(Tr > 0, Tr, np.nan)
        n = d[f"NGMIX_FLUX_{t}"] / np.where(d[f"NGMIX_FLUX_ERR_{t}"] > 0, d[f"NGMIX_FLUX_ERR_{t}"], np.nan)
        with np.errstate(invalid="ignore"):
            return (d[f"NGMIX_FLAGS_{t}"] == 0) & (s > slo) & (s < C.SIZE_HI) & (n > nlo) & (n < C.SNR_HI)
    g1, g2 = d["NGMIX_G1_NOSHEAR"].astype(float), d["NGMIX_G2_NOSHEAR"].astype(float)
    s0 = sel("NOSHEAR")
    r11 = (d["NGMIX_G1_1P"] - d["NGMIX_G1_1M"]) / (2 * STEP)
    r22 = (d["NGMIX_G2_2P"] - d["NGMIX_G2_2M"]) / (2 * STEP)
    out = [s0.sum(), g1[s0].sum(), g2[s0].sum(), r11[s0].sum(), r22[s0].sum()]
    for t, g in (("1P", g1), ("1M", g1), ("2P", g2), ("2M", g2)):
        s = sel(t)
        out += [s.sum(), g[s].sum()]
    out += [(g1[s0] ** 2).sum(), (g2[s0] ** 2).sum()]
    return np.array(out, float)


def mcal_g(S):
    """g (2,) and R (2,) from summed metacal sums."""
    N = S[0]
    R = np.array([S[3] / N + (S[6] / S[5] - S[8] / S[7]) / (2 * STEP),
                  S[4] / N + (S[10] / S[9] - S[12] / S[11]) / (2 * STEP)])
    return np.array([S[1], S[2]]) / N, R


def mc_mcal(sums, keep):
    """m, c (m1, m2, c1, c2) from metacal tile sums [sim][tile]; R shared by the +- pair (as deep_ana.mc_est)."""
    o = {}
    for comp, (sp, sm) in PAIRS.items():
        ep, Rp = mcal_g(sums[sp][keep].sum(0))
        em, Rm = mcal_g(sums[sm][keep].sum(0))
        R = 0.5 * (Rp[comp] + Rm[comp])
        gp, gm = ep[comp] / R, em[comp] / R
        o[f"m{comp+1}"] = (gp - gm) / (2 * G) - 1
        o[f"c{comp+1}"] = 0.5 * (gp + gm)
    return o


def gs_g(we, Rw):
    return np.linalg.solve(Rw, we)


def mc_gs(sums, keep, ci):
    """m, c from genshear tile sums: sums[sim] = (we (ntile, ncut, 2), Rw (ntile, ncut, 2, 2))."""
    o = {}
    for comp, (sp, sm) in PAIRS.items():
        gp = gs_g(sums[sp][0][keep, ci].sum(0), sums[sp][1][keep, ci].sum(0))
        gm = gs_g(sums[sm][0][keep, ci].sum(0), sums[sm][1][keep, ci].sum(0))
        o[f"m{comp+1}"] = (gp[comp] - gm[comp]) / (2 * G) - 1
        o[f"c{comp+1}"] = 0.5 * (gp[comp] + gm[comp])
    return o


def jack(fn, n):
    """full value and delete-one jackknife replicates of fn(keep) -> dict."""
    full = fn(np.ones(n, bool))
    if n < 3:
        return full, {key: np.full(2, full[key]) for key in full}
    reps = []
    for t in range(n):
        k = np.ones(n, bool); k[t] = False
        reps.append(fn(k))
    return full, {key: np.array([r[key] for r in reps]) for key in full}


def jk_err(r):
    n = len(r)
    return float(np.sqrt((n - 1) / n * ((r - r.mean()) ** 2).sum()))


def main(arms):
    tiles = [t for t in C.TILES if all(gs_file(a, sim, t).exists() for a in arms for sim in C.SIMS)]
    print(f"{len(tiles)} complete tiles", flush=True)
    nt, nc = len(tiles), len(C.SIZE_CUTS)
    # genshear sums [subset][arm][sim] = (we, Rw); subsets: 'all' (pre-cut) and 'mcal' (also ngmix ok)
    GS = {s: {a: {} for a in arms} for s in ("all", "mcal")}
    INFO = {s: {a: np.zeros((nc, 3)) for a in arms} for s in ("all", "mcal")}   # 1z2z: sum Rw11, Rw22, sum (we1^2+we2^2)/2
    MC = {sim: np.zeros((nc, nt, 15)) for sim in C.SIMS}
    nobj = {}
    for sim in C.SIMS:
        for a in arms:
            for s in ("all", "mcal"):
                GS[s][a][sim] = (np.zeros((nt, nc, 2)), np.zeros((nt, nc, 2, 2)))
        for ti, tile in enumerate(tiles):
            d = load_cat(sim, tile)
            pre = C.pre_mask(tile, d)
            dp = d[pre]
            okm = C.ngmix_ok(dp)
            for ci, s in enumerate(C.SIZE_CUTS):
                MC[sim][ci, ti] = mcal_sums(dp[okm], s)
            for a in arms:
                with h5py.File(gs_file(a, sim, tile), "r") as f:
                    num = f["NUMBER"][:]
                    assert np.array_equal(num, dp["NUMBER"].astype(np.int64))
                    we, Rw, fl = f["we"][:], f["Rw"][:], f["flags"][:]
                for sname, msk in (("all", np.ones(len(num), bool)), ("mcal", okm)):
                    GS[sname][a][sim][0][ti] = we[:, msk].sum(1)
                    GS[sname][a][sim][1][ti] = Rw[:, msk].sum(1)
                    if sim == "1z2z":
                        INFO[sname][a][:, 0] += Rw[:, msk, 0, 0].sum(1)
                        INFO[sname][a][:, 1] += Rw[:, msk, 1, 1].sum(1)
                        INFO[sname][a][:, 2] += 0.5 * (we[:, msk] ** 2).sum((1, 2))
                if sim == "1z2z":
                    nobj.setdefault(a, [0, 0, 0])
                    nobj[a][0] += len(num); nobj[a][1] += int(okm.sum()); nobj[a][2] += int((fl != 0).sum())
    res = {"genshear": {}, "metacal": {}, "paired": {}, "info": {}, "n_obj_1z2z": nobj}

    def summarize(full, reps):
        return {k: [float(full[k]), jk_err(reps[k])] for k in full}

    # metacal (same object set as genshear 'mcal', unweighted)
    mc_reps = {}
    for ci, s in enumerate(C.SIZE_CUTS):
        sums = {sim: MC[sim][ci] for sim in C.SIMS}
        full, reps = jack(lambda k: mc_mcal(sums, k), nt)
        res["metacal"][str(s)] = summarize(full, reps)
        mc_reps[s] = (full, reps)
    gs_reps = {}
    for sname in ("all", "mcal"):
        for a in arms:
            for ci, s in enumerate(C.SIZE_CUTS):
                full, reps = jack(lambda k: mc_gs(GS[sname][a], k, ci), nt)
                res["genshear"][f"{sname}/{a}/{s}"] = summarize(full, reps)
                gs_reps[(sname, a, s)] = (full, reps)

    def diff(A, B):
        (fa, ra), (fb, rb) = A, B
        return {k: [float(fa[k] - fb[k]), jk_err(ra[k] - rb[k])] for k in fa}
    for sname in ("all", "mcal"):
        if set(arms) >= {"released", "stamp"}:
            for s in C.SIZE_CUTS:
                res["paired"][f"{sname}/stamp-released/{s}"] = diff(gs_reps[(sname, "stamp", s)], gs_reps[(sname, "released", s)])
        for a in arms:
            for s in C.SIZE_CUTS[1:]:
                res["paired"][f"{sname}/{a}/{s}-0.707"] = diff(gs_reps[(sname, a, s)], gs_reps[(sname, a, 0.707)])
    for a in arms:
        for s in C.SIZE_CUTS:
            res["paired"][f"mcal/{a}/{s}/genshear-metacal"] = diff(gs_reps[("mcal", a, s)], mc_reps[s])
    for s in C.SIZE_CUTS[1:]:
        res["paired"][f"metacal/{s}-0.707"] = diff(mc_reps[s], mc_reps[0.707])

    # information (1z2z): genshear (sum Rw)^2 / sum (w e)^2 per component; metacal N R^2 / sum g^2
    for ci, s in enumerate(C.SIZE_CUTS):
        S = MC["1z2z"][ci].sum(0)
        _, R = mcal_g(S)
        i_mc = 0.5 * (S[0] * R[0] ** 2 / (S[13] / S[0]) + S[0] * R[1] ** 2 / (S[14] / S[0]))
        res["info"][f"metacal/{s}"] = dict(info=float(i_mc), n=float(S[0]), R=R.tolist(),
                                          neff_arcmin2=float(SIG_REF ** 2 * i_mc / AREA_ARCMIN2))
        for sname in ("all", "mcal"):
            for a in arms:
                r11, r22, q = INFO[sname][a][ci]
                i_gs = 0.5 * (r11 ** 2 + r22 ** 2) / q
                res["info"][f"genshear/{sname}/{a}/{s}"] = dict(
                    info=float(i_gs), ratio_to_metacal=float(i_gs / i_mc),
                    neff_arcmin2=float(SIG_REF ** 2 * i_gs / AREA_ARCMIN2))
    C.PROJ_OUT.mkdir(exist_ok=True)
    out = C.PROJ_OUT / "m2_twin.json"
    json.dump(res, open(out, "w"), indent=1)

    f3 = lambda v: f"{1e3*v[0]:+7.2f} ± {1e3*v[1]:5.2f}"
    print("e-3 units; jackknife over 25 tiles")
    for k, v in res["genshear"].items():
        print(f"GS   {k:28s} m1 {f3(v['m1'])}  m2 {f3(v['m2'])}  c1 {f3(v['c1'])}  c2 {f3(v['c2'])}")
    for k, v in res["metacal"].items():
        print(f"MCAL {k:28s} m1 {f3(v['m1'])}  m2 {f3(v['m2'])}  c1 {f3(v['c1'])}  c2 {f3(v['c2'])}")
    for k, v in res["paired"].items():
        print(f"DIFF {k:40s} m1 {f3(v['m1'])}  m2 {f3(v['m2'])}  c1 {f3(v['c1'])}  c2 {f3(v['c2'])}")
    for k, v in res["info"].items():
        print(f"INFO {k:28s} {json.dumps(v)}")
    print(f"n_obj (1z2z): {nobj}; wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(C.ARMS))
