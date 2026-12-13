"""PSF leakage binned by PSF |e|, for metadetect and v2, with the same PSF for both.

The question (coordinator, 28 Nov): ngmix's fitgauss caps the reconvolution target's dilation at 1.1, which binds near
|e_psf| ~ 0.1. If leakage turns on above that, metadetect's alpha should grow with |e_psf|; if v2's per-epoch
metacal hits the same cap, so should v2's. Blind-safe: one-point statistics only.

The PSF is v2's PSFEx e_PSF; each metadetect object takes the nearest v2 object's within 10". In each |e_psf| bin,
alpha is the weighted regression slope of g_+ (the shear component along the PSF's axis) on |e_psf| through the bin
mean, i.e. alpha_bin = <g_+> / <|e_psf|>, and per component by regression. Errors: delete-one jackknife over 2 x 2-tile
blocks.
Usage: python alpha_epsf.py RUNDIR OUTDIR
"""
import json
import sys
import glob
from pathlib import Path
HERE = Path("/scratch/cmurray/mdet/wt/research/metadetect")
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import build_cat as BC
import compare as C

rundir, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
tiles = [Path(f).stem.split("_", 1)[1] for f in sorted(glob.glob(f"{rundir}/mdet_*.fits"))]
md, _ = BC.load(rundir, "gauss", tiles)
C.des_weights(md)
R = C.response(md)
Rinv = np.linalg.inv(R)
ns = md["noshear"]
g = (Rinv @ np.stack([ns["g1"], ns["g2"]])).T
g -= np.average(g, axis=0, weights=ns["w"])
v2, _ = C.load_v2(tiles)
im, d = C.match(ns["ra"], ns["dec"], v2["RA"], v2["Dec"], 10.0)
ok = im >= 0
print(f"md {len(ok)}, with a v2 PSF within 10\": {ok.mean():.3f}")


def block(tk):
    tk = np.asarray(tk, np.int64)
    return (tk // 1000 // 2) * 1000 + (tk % 1000) // 2


def tk_of(tilecol):           # build_cat's tile column is int(tile.replace('.', '')), e.g. 263289
    t = np.asarray(tilecol, np.int64)
    return (t // 1000) * 1000 + t % 1000


sets = {
    "metadetect": dict(e=g[ok], p=np.stack([v2["e1_PSF"][im[ok]], v2["e2_PSF"][im[ok]]], 1), w=ns["w"][ok],
                       jk=block(tk_of(ns["tile"][ok]))),
    "v2": dict(e=np.stack([v2["e1"], v2["e2"]], 1), p=np.stack([v2["e1_PSF"], v2["e2_PSF"]], 1), w=v2["w_des"],
               jk=block(v2["TILE_KEY"])),
}
sets["v2"]["e"] = sets["v2"]["e"] - np.average(sets["v2"]["e"], axis=0, weights=sets["v2"]["w"])
edges = np.array([0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.17, 0.30])


def stats(s, m):
    p, e, w = s["p"][m], s["e"][m], s["w"][m]
    ap = np.hypot(p[:, 0], p[:, 1])
    c2, s2 = p[:, 0] / np.maximum(ap, 1e-9), p[:, 1] / np.maximum(ap, 1e-9)
    gplus = e[:, 0] * c2 + e[:, 1] * s2
    res = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (ap >= lo) & (ap < hi)
        if b.sum() < 50:
            res.append([np.nan] * 3); continue
        res.append([np.average(ap[b], weights=w[b]), np.average(gplus[b], weights=w[b]), b.sum()])
    return np.array(res)


summary = {}
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for name, col in (("metadetect", "#2a78d6"), ("v2", "#eb6834")):
    s = sets[name]
    full = stats(s, np.ones(len(s["w"]), bool))
    labs = np.unique(s["jk"])
    jk = np.array([stats(s, s["jk"] != L)[:, 1] for L in labs])
    n = len(labs)
    err = np.sqrt((n - 1) / n * np.sum((jk - jk.mean(0)) ** 2, 0))
    alpha = full[:, 1] / full[:, 0]
    aerr = err / full[:, 0]
    summary[name] = dict(edges=edges.tolist(), mean_abs_epsf=full[:, 0].tolist(), gplus=full[:, 1].tolist(),
                         gplus_err=err.tolist(), alpha=alpha.tolist(), alpha_err=aerr.tolist(), n=full[:, 2].tolist())
    print(name)
    for k in range(len(full)):
        print(f"  |e_psf| {edges[k]:.2f}-{edges[k+1]:.2f}: n {int(full[k,2]) if np.isfinite(full[k,2]) else 0:8d} "
              f"<g+> {full[k,1]*1e3:+7.2f} ± {err[k]*1e3:5.2f} e-3  alpha {alpha[k]:+.3f} ± {aerr[k]:.3f}")
    ax[0].errorbar(full[:, 0], full[:, 1] * 1e3, err * 1e3, fmt="o-", ms=3, color=col, label=name)
    ax[1].errorbar(full[:, 0], alpha, aerr, fmt="o-", ms=3, color=col, label=name)
for a in ax:
    a.axhline(0, color="0.6", lw=0.8); a.axvline(0.10, color="0.6", ls=":", lw=0.8)
    a.set_xlabel("PSF |e| (v2 PSFEx at the object)")
ax[0].set_ylabel("<g$_+$> along the PSF axis × 10$^3$")
ax[1].set_ylabel("α = <g$_+$> / <|e$_{psf}$|>")
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(out / "H_alpha_by_epsf.png")
(out / "alpha_epsf.json").write_text(json.dumps(summary, indent=1))
