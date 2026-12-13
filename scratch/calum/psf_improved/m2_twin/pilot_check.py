"""Pilot checks on one tile: noise sigma, +-g object matching by truth id, m with an object-level error.

  python pilot_check.py <arm> <tile>
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import h5py
import numpy as np

arm, tile = sys.argv[1], sys.argv[2]
D = {}
for sim in C.SIMS:
    with h5py.File(C.SCRATCH_OUT / "tiles" / arm / sim / f"gs_{tile}.h5", "r") as f:
        D[sim] = {k: f[k][:] for k in f.keys()}
        D[sim]["attrs"] = dict(f.attrs)
nc = D["1z2z"]["noise_check"]
r = nc[:, 3] / nc[:, 2]
print(f"noise: clipped std of 1z2z pixels / true rms over {len(r)} CCDs: median {np.median(r):.4f}, "
      f"range {r.min():.4f}-{r.max():.4f} (galaxies inflate it slightly)")
for sim in C.SIMS:
    d = D[sim]
    print(f"{sim}: n_obj {len(d['NUMBER'])}, flags!=0 {(d['flags']!=0).sum()}, epochs geom/psf/used "
          f"{d['n_epoch_geom'].mean():.2f}/{d['n_epoch_psf'].mean():.2f}/{d['n_epoch_used'].mean():.2f}, "
          f"truth dist>1\" {(d['truth_dist']>1).mean():.3f}, sum w per cut {np.round(d['w'].sum(1))}")
for ci, s in enumerate(C.SIZE_CUTS):
    line = [f"cut {s}:"]
    for comp, (sp, sm) in {0: ("1p2z", "1m2z"), 1: ("1z2p", "1z2m")}.items():
        gp = np.linalg.solve(D[sp]["Rw"][ci].sum(0), D[sp]["we"][ci].sum(0))
        gm = np.linalg.solve(D[sm]["Rw"][ci].sum(0), D[sm]["we"][ci].sum(0))
        m = (gp[comp] - gm[comp]) / (2 * C.G_IN) - 1
        # object-level error from truth-matched pairs (unique truth ids present in both)
        a, b = D[sp], D[sm]
        ua, ia = np.unique(a["truth_id"], return_index=True)
        ub, ib = np.unique(b["truth_id"], return_index=True)
        com, ja, jb = np.intersect1d(ua, ub, return_indices=True)
        ia, ib = ia[ja], ib[jb]
        R = 0.5 * (a["Rw"][ci][ia, comp, comp].sum() + b["Rw"][ci][ib, comp, comp].sum())
        dif = a["we"][ci][ia, comp] - b["we"][ci][ib, comp]
        m_pair = dif.sum() / R / (2 * C.G_IN) - 1
        err = np.sqrt(len(dif)) * dif.std() / R / (2 * C.G_IN)
        err_unp = np.sqrt(len(ia) * (a["we"][ci][ia, comp].var() + b["we"][ci][ib, comp].var())) / R / (2 * C.G_IN)
        c = 0.5 * (gp[comp] + gm[comp])
        line.append(f"m{comp+1} {1e3*m:+.1f}e-3 (matched {1e3*m_pair:+.1f} ± {1e3*err:.1f}, unpaired err {1e3*err_unp:.1f}; "
                    f"{len(com)}/{len(a['NUMBER'])} matched) c{comp+1} {1e3*c:+.2f}e-3")
    print(" ".join(line))
