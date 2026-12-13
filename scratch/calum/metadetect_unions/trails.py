"""Satellite and asteroid trails: a cell veto from the unsheared catalogue alone.

A trail crossing one exposure is unflagged in the UNIONS flag maps and, diluted by the other ~1.5 epochs, too faint to
saturate. Metadetect shreds it into a straight line of faint, large detections elongated along the track, which in
the 317 deg^2 run made per-tile xi+ excesses of up to 26 sigma (287.278, 212.303, 216.302, 274.277, ...).

Detector: the per-cell count of large noshear detections (flags 0, T/Tpsf > BIG_TR) is reduced to occupancy (cells
with at least one), and averaged along L-cell lines at NANG angles and over a disc of equal area. A cell is on a trail if
some line through it is >= OCC occupied and beats the disc by DOCC; candidate cells are
grouped into straight segments (see trail_cells), which are extended across the
tile (a satellite crosses the field; its faint and dashed stretches go undetected) and dilated by DILATE. The map
comes from the noshear catalogue only and the veto is applied to all five types alike, as for the ghost veto, so it
does not depend on the applied shear.

Usage (evaluation): python trails.py RUNDIR OUT.png TILE...
"""
from __future__ import annotations

import numpy as np

BIG_TR, L, NANG, OCC, DOCC, DILATE, NMIN, RHO_W, MAX_GAP, SPAN, EXTEND = 5.0, 15, 36, 0.67, 0.35, 2, 8, 3.0, 25, 7, True


def count_map(ns, n):
    ok = (ns["gauss_flags"] == 0) & (ns["gauss_T_ratio"] > BIG_TR)
    C = np.zeros((n, n))
    np.add.at(C, (ns["cell_j"][ok], ns["cell_i"][ok]), 1.0)
    return C


def trail_map(C, has):
    """Cells on a trail: some L-cell line through the cell has at least OCC of its cells holding a large detection,
    and that occupancy exceeds the occupancy of a disc of equal area by DOCC. A trail fills a line and a third of the
    disc; a shredded bright galaxy or a star halo fills both; background fills ~10-20% of either."""
    from scipy import ndimage
    H = (C > 0).astype(float)
    best = np.zeros(C.shape); bang = np.zeros(C.shape)
    t = np.linspace(-(L - 1) / 2, (L - 1) / 2, 4 * L)
    h = L // 2 + 1
    for a in np.linspace(0, np.pi, NANG, endpoint=False):
        K = np.zeros((2 * h + 1, 2 * h + 1))
        K[np.round(h + t * np.sin(a)).astype(int), np.round(h + t * np.cos(a)).astype(int)] = 1.0
        o = ndimage.convolve(H, K, mode="constant") / K.sum()
        up = o > best
        best[up] = o[up]; bang[up] = a
    r = np.sqrt(L / np.pi)
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    D = (xx ** 2 + yy ** 2 <= r * r).astype(float)
    od = ndimage.convolve(H, D, mode="constant") / D.sum()
    T = has & (H > 0) & (best >= OCC) & (best - od >= DOCC)
    return T, best, bang


def trail_cells(ns, cells, tilekey):
    """Cell keys to veto for one tile, from its raw noshear table and CELLS table."""
    from scipy import ndimage
    n = int(cells["i"].max()) + 1
    has = np.zeros((n, n), bool)
    has[cells["j"], cells["i"]] = cells["ne"] > 0
    C = count_map(ns, n) * has
    T, best, bang = trail_map(C, has)
    # Consolidate: cells of one trail share their best angle and lie on one line. Group the candidate cells by angle
    # (+-1 step) and perpendicular offset (RHO_W cells); a group of >= NMIN cells whose run along the line (gaps up to
    # MAX_GAP) has at least SPAN cells between its ends is a trail. Rims of blobs give short,
    # scattered groups and are dropped.
    yy, xx = np.nonzero(T)
    step = np.pi / NANG
    kb = np.round(bang[yy, xx] / step).astype(int) % NANG
    V0 = np.zeros_like(T)
    segs, cand = [], []
    for k in range(NANG):
        a = k * step
        sel = np.isin(kb, [(k - 1) % NANG, k, (k + 1) % NANG])
        if sel.sum() < NMIN:
            continue
        x, y = xx[sel], yy[sel]
        rho = -x * np.sin(a) + y * np.cos(a)
        tt = x * np.cos(a) + y * np.sin(a)
        for r0 in np.arange(rho.min(), rho.max() + RHO_W, RHO_W / 2):
            on = np.abs(rho - r0) <= RHO_W / 2
            if on.sum() < NMIN:
                continue
            t = np.sort(tt[on])
            br = np.flatnonzero(np.diff(t) > MAX_GAP)
            st, en = np.r_[0, br + 1], np.r_[br + 1, len(t)]
            for i0, i1 in zip(st, en):
                if i1 - i0 >= NMIN and t[i1 - 1] - t[i0] >= SPAN:
                    cand.append((int(i1 - i0), a, float(np.median(rho[on])), float(t[i0]), float(t[i1 - 1])))
    # One trail is found at neighbouring angles and offsets; keep the best-populated line of each family.
    lines = []
    for nh, a, rr, t0, t1 in sorted(cand, reverse=True):
        if any(min(abs(a - b), np.pi - abs(a - b)) <= np.radians(10) and abs(rr - r2) <= 4 for _, b, r2, *_ in lines):
            continue
        lines.append((nh, a, rr, t0, t1))
    for nh, a, rr, t0, t1 in lines:
        # A satellite crosses the whole field: veto the full line across the tile, which also covers its faint and
        # dashed stretches. EXTEND=False keeps only the detected segment.
        lo, hi = (-2.0 * T.shape[0], 2.0 * T.shape[0]) if EXTEND else (t0, t1)
        u = np.linspace(lo, hi, int(4 * (hi - lo)) + 2)
        X = np.round(u * np.cos(a) - rr * np.sin(a)).astype(int)
        Y = np.round(u * np.sin(a) + rr * np.cos(a)).astype(int)
        ok = (X >= 0) & (X < T.shape[1]) & (Y >= 0) & (Y < T.shape[0])
        V0[Y[ok], X[ok]] = True
        segs.append((nh, round(float(np.degrees(a)))))
    T = V0
    V = ndimage.binary_dilation(T, iterations=DILATE) & has
    jj, ii = np.nonzero(V)
    return tilekey * 1_000_000 + ii.astype(np.int64) * 1000 + jj, segs


if __name__ == "__main__":
    import sys
    from astropy.io import fits
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rundir, outpng, tiles = sys.argv[1], sys.argv[2], sys.argv[3:]
    fig, axs = plt.subplots(len(tiles), 2, figsize=(6, 3 * len(tiles)), squeeze=False)
    for ax, t in zip(axs, tiles):
        with fits.open(f"{rundir}/mdet_{t}.fits") as h:
            ns, cells = h["noshear"].data, h["CELLS"].data
            keys, segs = trail_cells(ns, cells, int(t.replace(".", "")))
            n = int(cells["i"].max()) + 1
            has = np.zeros((n, n), bool); has[cells["j"], cells["i"]] = cells["ne"] > 0
            H = count_map(ns, n) * has
            ok = (ns["gauss_flags"] == 0) & (ns["gauss_s2n"] > 10) & (ns["gauss_T_ratio"] > 0.5)
            vk = set(keys.tolist())
            ck = int(t.replace(".", "")) * 1_000_000 + ns["cell_i"].astype(np.int64) * 1000 + ns["cell_j"]
            inv = np.isin(ck, list(vk)) & ok
            g = np.stack([ns["gauss_g_1"], ns["gauss_g_2"]], 1)
            msg = (f"{t}: {len(segs)} trails, {len(keys)} cells ({100*len(keys)/has.sum():.2f}%), "
                   f"objects vetoed {inv.sum()} <g>=({g[inv,0].mean()*1e3 if inv.any() else 0:+.0f},"
                   f"{g[inv,1].mean()*1e3 if inv.any() else 0:+.0f})e-3")
            print(msg, [(a, round(b)) for a, b in segs], flush=True)
        ax[0].imshow(np.minimum(H, 3), origin="lower", cmap="gray_r"); ax[0].set_title(f"{t}: T/Tpsf>{BIG_TR:g} cells", fontsize=8)
        V = np.zeros((n, n)); 
        for k in keys: V[k % 1000, (k // 1000) % 1000] = 1
        ax[1].imshow(np.minimum(H, 3), origin="lower", cmap="gray_r"); ax[1].imshow(np.ma.masked_equal(V, 0), origin="lower", cmap="autumn", alpha=0.5)
        ax[1].set_title(f"veto: {len(segs)} trails, {100*len(keys)/has.sum():.1f}% cells", fontsize=8)
    fig.tight_layout(); fig.savefig(outpng, dpi=110)
