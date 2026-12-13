"""Separating test: PSF model (0.7 px vs 1.0 px) vs position handling (centred vs offset-resampled), paired on the same
objects, sims and noise.  Arms: released (1.0, centred), stamp (0.7, offset), stamp_c (0.7, centred), released_o (1.0, offset).
Error: delete-one-block jackknife over sky blocks (5 x 5 per tile, by object position; a block is deleted from all sims
and arms at once).

  python split_test.py [tile ...]       -> out/m2_split.json
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import h5py
import numpy as np

ARMS = ["released", "stamp", "stamp_c", "released_o"]
PAIRS = {0: ("1p2z", "1m2z"), 1: ("1z2p", "1z2m")}
NBLK = 5


def f(arm, sim, tile):
    return C.SCRATCH_OUT / "tiles" / arm / sim / f"gs_{tile}.h5"


tiles = sys.argv[1:] or [t for t in C.TILES if all(f(a, s, t).exists() for a in ARMS for s in C.SIMS)]
nc = len(C.SIZE_CUTS)
nb = NBLK * NBLK * len(tiles)
# sums[arm][sim] = we (nb, nc, 2), Rw (nb, nc, 2, 2)
S = {a: {s: [np.zeros((nb, nc, 2)), np.zeros((nb, nc, 2, 2))] for s in C.SIMS} for a in ARMS}
for ti, tile in enumerate(tiles):
    ra0, dec0 = C.tile_centre(tile)
    for s in C.SIMS:
        for a in ARMS:
            with h5py.File(f(a, s, tile)) as h:
                ra, dec, we, Rw = h["ra"][:], h["dec"][:], h["we"][:], h["Rw"][:]
            bx = np.clip(((ra - ra0) * np.cos(np.radians(dec0)) / 0.5 + 0.5) * NBLK, 0, NBLK - 1).astype(int)
            by = np.clip(((dec - dec0) / 0.5 + 0.5) * NBLK, 0, NBLK - 1).astype(int)
            b = ti * NBLK * NBLK + by * NBLK + bx
            for ci in range(nc):
                for k in range(2):
                    S[a][s][0][:, ci, k] += np.bincount(b, we[ci, :, k], nb)
                    for l in range(2):
                        S[a][s][1][:, ci, k, l] += np.bincount(b, Rw[ci, :, k, l], nb)


def m_of(a, keep, ci):
    o = []
    for comp, (sp, sm) in PAIRS.items():
        g = [np.linalg.solve(S[a][s][1][keep, ci].sum(0), S[a][s][0][keep, ci].sum(0))[comp] for s in (sp, sm)]
        o.append((g[0] - g[1]) / (2 * C.G_IN) - 1)
    return np.array(o)


def jk(fn):
    full = fn(np.ones(nb, bool))
    reps = []
    for t in range(nb):
        k = np.ones(nb, bool); k[t] = False
        reps.append(fn(k))
    reps = np.array(reps)
    return full, np.sqrt((nb - 1) / nb * ((reps - reps.mean(0)) ** 2).sum(0))


out = {"tiles": tiles, "n_blocks": nb}
print(f"tiles {tiles}; {nb} sky blocks; units 1e-3 (m1, m2)")
for ci, cut in enumerate(C.SIZE_CUTS):
    for a in ARMS:
        v, e = jk(lambda k: m_of(a, k, ci))
        out[f"{cut}/{a}"] = [v.tolist(), e.tolist()]
        print(f"s>{cut:<5} {a:11s} m1 {1e3*v[0]:+7.2f} ± {1e3*e[0]:.2f}  m2 {1e3*v[1]:+7.2f} ± {1e3*e[1]:.2f}")
    for A, B, what in [("stamp", "released", "total"), ("stamp_c", "released", "model (centred)"),
                       ("stamp", "released_o", "model (offset)"), ("released_o", "released", "position (1.0 model)"),
                       ("stamp", "stamp_c", "position (0.7 model)")]:
        v, e = jk(lambda k: m_of(A, k, ci) - m_of(B, k, ci))
        out[f"{cut}/{A}-{B}"] = [v.tolist(), e.tolist()]
        print(f"s>{cut:<5} {A+'-'+B:22s} [{what:20s}] m1 {1e3*v[0]:+6.2f} ± {1e3*e[0]:.2f}  m2 {1e3*v[1]:+6.2f} ± {1e3*e[1]:.2f}")
json.dump(out, open(C.PROJ_OUT / "m2_split.json", "w"), indent=1)
