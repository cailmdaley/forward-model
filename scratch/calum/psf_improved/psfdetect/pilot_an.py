"""Pilot analysis of the psf-detect branch (detection only). Runs in the ShapePipe container, in a Slurm job.

  python pilot_an.py NPROC [RUN ...]       RUN = kernel-thresh pairs to measure shapes for, e.g. coadd_psf-0.7

Part A  how much the coadd PSF varies across a tile (kernel grids of the 25 twin tiles and the real tile): the share
        of the PSF-ellipticity variance (about the patch mean, as alpha is defined) and of the second moment
        sum |p|^2 that a constant kernel per tile, or per cell of 2x2 / 4x4 / 8x8 cells, follows.
Part B  detection counts per filter and threshold: real tile 253.246, twin 1z2z all tiles; twin completeness against
        truth by r_true, and spurious detections (no truth galaxy or star within 1"). Fidelity: the round 1.0 run
        against the twin stamp arm's final_cat (same image, same SExtractor configuration).
Part C  faint-end alignment with the PSF, both filters, twin (SIMULATED):
        alpha_int  intrinsic (truth) ellipticity of detected truth galaxies with r_true > 24.5 (selection on shapes)
        alpha_u    an image-moment proxy of what metacal sees: u = (M_obs - M_psf)_aniso / T_psf from HSM adaptive
                   moments of the coadd stamp and of the local coadd PSF, for detections with MAG_AUTO 24.5-26.
                   The noise excess selected through filter F adds f (A_F - A_PSF) to the numerator, so a round F
                   gives alpha_u < 0 and a PSF-shaped F none. Calibrated against ngmix on the round sample (stamp arm).
        alpha = pooled Cov(x, p)/Var(p) about the means (as psf_lead/faint_detection/an_twin.py), delete-one-tile
        jackknife; p = local coadd PSF g from the kernel grid (nearest of 16x16 points).
        The same proxy on the real tile (REAL, one tile, noisy).
Writes out/pilot.json and prints a report.
"""
import sys, os, json, glob
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from multiprocessing import Pool
import galsim

NP = int(sys.argv[1]); RUNS = sys.argv[2:] or ['coadd_psf-0.7', 'gauss3_psf_e-1.0']
OUT = '/scratch/cmurray/psf_improved/psfdetect'
K = f'{OUT}/kernels'
TILES = open('/project/6001537/cmurray/psf_improved/regions/g2c25.txt').read().split()
SIMS = '/scratch/cmurray/psf_improved/twin/g2c25/sims'
TIMG = SIMS + '/1z2z_skills_river1/images/SP_tiles/CFIS_simu_{k}-{td}.fits'
RIMG = '/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.253.246.r.fits'
ARM = '/scratch/cmurray/psf_improved/twin/g2c25/stamp/1z2z_skills_river1/sp_products/final_cat_1z2z_skills_river1.hdf5'
R_MATCH = 0.6 / 3600
REP = {}


def alpha(x1, x2, q1, q2, tile, m, nt=25):
    """psf_lead/faint_detection/an_twin.py: pooled Cov/Var about the means, delete-one-tile jackknife."""
    def a(mm):
        X1, X2, Q1, Q2 = x1[mm], x2[mm], q1[mm], q2[mm]
        return (np.sum((X1 - X1.mean()) * (Q1 - Q1.mean())) + np.sum((X2 - X2.mean()) * (Q2 - Q2.mean()))) / \
               (np.sum((Q1 - Q1.mean())**2) + np.sum((Q2 - Q2.mean())**2))
    f = a(m)
    ts = np.unique(tile[m])
    jk = np.array([a(m & (tile != t)) for t in ts])
    n = len(ts)
    return [float(f), float(np.sqrt((n - 1) / n * np.sum((jk - jk.mean())**2))) if n > 1 else float('nan'), int(m.sum())]


def cat(mode, t, run):
    p = f'{OUT}/cats/{mode}-{t}-{run.rsplit("-", 1)[0]}-{run.rsplit("-", 1)[1]}.fits'
    return fits.getdata(p, 1) if os.path.exists(p) else None


def grid(mode, t):
    j = json.load(open(f'{K}/{mode}/{t}/coadd_psf.json'))['points']
    return {k: np.array(v) for k, v in j.items()}


# ---------------------------------------------------------------- A: PSF variation across a tile
def part_a():
    G = {t: grid('twin', t) for t in TILES}
    gr = grid('real', '253.246')
    out = {}
    allp = np.concatenate([np.c_[G[t]['g1'], G[t]['g2']] for t in TILES])
    mu = allp.mean(0)
    for ncell in (1, 2, 4, 8, 16):
        fol_var, fol_tot = [], []
        for t in TILES:
            g = G[t]; p = np.c_[g['g1'], g['g2']]
            cx = np.floor(g['x'] / 10000 * ncell).astype(int); cy = np.floor(g['y'] / 10000 * ncell).astype(int)
            c = cx * 100 + cy
            pm = np.zeros_like(p)
            for cc in np.unique(c): pm[c == cc] = p[c == cc].mean(0)
            fol_var.append(np.sum((pm - mu) * (p - mu))); fol_tot.append(np.sum((p - mu)**2))
        out[f'{ncell}x{ncell}'] = float(np.sum(fol_var) / np.sum(fol_tot))
    within = np.mean([np.var(G[t]['g1']) + np.var(G[t]['g2']) for t in TILES])
    between = np.var([G[t]['g1'].mean() for t in TILES]) + np.var([G[t]['g2'].mean() for t in TILES])
    REP['A'] = dict(share_of_PSF_variance_followed=out, within_tile_var=float(within), between_tile_var=float(between),
                    patch_mean_g=mu.tolist(),
                    tile_mean_abs_g=float(np.mean([np.hypot(G[t]['g1'].mean(), G[t]['g2'].mean()) for t in TILES])),
                    within_tile_std_g1g2=[float(np.mean([np.std(G[t]['g1']) for t in TILES])),
                                          float(np.mean([np.std(G[t]['g2']) for t in TILES]))],
                    real_253_246=dict(mean_g=[float(gr['g1'].mean()), float(gr['g2'].mean())],
                                      std_g=[float(gr['g1'].std()), float(gr['g2'].std())],
                                      sigma_mean=float(gr['sigma'].mean()), sigma_std=float(gr['sigma'].std())),
                    twin_253_246=dict(mean_g=[float(G['253.246']['g1'].mean()), float(G['253.246']['g2'].mean())],
                                      std_g=[float(G['253.246']['g1'].std()), float(G['253.246']['g2'].std())]))


def part_a2():
    """coadd_psf_map: share of the PSF-g variance (32x32 reference grid, about its patch mean) followed by the bilinear
    16x16 map and by the tile mean (share/share-<t>.npz from pilot_map.py)."""
    fs = sorted(glob.glob(f'{OUT}/share/share-*.npz'))
    if not fs: return
    G, M, T = [], [], []
    for f in fs:
        z = np.load(f); ok = np.isfinite(z['g32']).all(1) & np.isfinite(z['gmap']).all(1)
        G.append(z['g32'][ok]); M.append(z['gmap'][ok]); T.append(np.repeat(z['gtile'][None], ok.sum(), 0))
    G, M, T = map(np.concatenate, (G, M, T)); mu = G.mean(0)
    sh = lambda F: float(np.sum((F - mu) * (G - mu)) / np.sum((G - mu)**2))
    REP['A2'] = dict(n_tiles=len(fs), share_followed_map16_bilinear=sh(M), share_followed_tile_mean=sh(T),
                     residual_rms_map=float(np.sqrt(np.mean(np.sum((G - M)**2, 1)))),
                     residual_rms_tile=float(np.sqrt(np.mean(np.sum((G - T)**2, 1)))))


# ---------------------------------------------------------------- B: counts, completeness
def runs_of(mode, t):
    fs = sorted(glob.glob(f'{OUT}/cats/{mode}-{t}-*.fits'))
    return [os.path.basename(f)[len(f'{mode}-{t}-'):-5] for f in fs]


def tile_truth(t):
    """Truth galaxies and stars on tile t's pixels (weight > 0), with tile pixel coordinates."""
    td = t.replace('.', '-')
    h = fits.getheader(TIMG.format(k='image', td=td)); w = WCS(h)
    wt = fits.getdata(TIMG.format(k='weight', td=td))
    T = TRUTH
    ra0, de0 = w.wcs.crval
    box = (np.abs(T['DEC'] - de0) < 0.3) & (np.abs((T['RA'] - ra0) * np.cos(np.deg2rad(de0))) < 0.3)
    T = {k: v[box] for k, v in T.items()}
    x, y = w.all_world2pix(T['RA'], T['DEC'], 0)
    ix, iy = np.round(x).astype(int), np.round(y).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < wt.shape[1]) & (iy < wt.shape[0])
    ok[ok] = wt[iy[ok], ix[ok]] > 0
    S = STARS
    sbox = (np.abs(S['DEC'] - de0) < 0.3) & (np.abs((S['RA'] - ra0) * np.cos(np.deg2rad(de0))) < 0.3)
    return dict(ra=np.asarray(T['RA'][ok]), dec=np.asarray(T['DEC'][ok]), mag=np.asarray(T['MAG_R'][ok]),
                g1=np.asarray(T['G1_INT'][ok]), g2=np.asarray(T['G2_INT'][ok]), x=x[ok], y=y[ok],
                sra=np.asarray(S['RA'][sbox]), sdec=np.asarray(S['DEC'][sbox]), de0=de0)


def xy(ra, de, de0):
    return np.c_[ra * np.cos(np.deg2rad(de0)), de]


def tile_b(t):
    tr = tile_truth(t)
    ttree = cKDTree(xy(tr['ra'], tr['dec'], tr['de0'])); stree = cKDTree(xy(tr['sra'], tr['sdec'], tr['de0']))
    g = grid('twin', t); gtree = cKDTree(np.c_[g['x'], g['y']])
    _, gi = gtree.query(np.c_[tr['x'], tr['y']]); tp1, tp2 = g['g1'][gi], g['g2'][gi]
    res = {}
    for run in runs_of('twin', t):
        c = cat('twin', t, run)
        dxy = xy(c['XWIN_WORLD'], c['YWIN_WORLD'], tr['de0'])
        dist, ti = ttree.query(dxy); sd, _ = stree.query(dxy)
        gal = (dist < R_MATCH) & ~(sd < dist)
        det = np.zeros(len(tr['ra']), bool); det[ti[gal]] = True
        spur = (dist > 1 / 3600) & (sd > 1 / 3600)
        res[run] = dict(n=len(c), n_spur=int(spur.sum()), det=det,
                        faint_spur=int((spur & (c['MAG_AUTO'] > 24.5)).sum()), n_faint=int((c['MAG_AUTO'] > 24.5).sum()))
    return t, dict(mag=tr['mag'], g1=tr['g1'], g2=tr['g2'], p1=tp1, p2=tp2), res


# ---------------------------------------------------------------- C: image-moment proxy
def mom(img):
    try:
        m = galsim.hsm.FindAdaptiveMom(galsim.Image(img, scale=1.0), strict=True)
    except Exception:
        return np.nan, np.nan, np.nan
    A = m.observed_shape.getMatrix() * m.moments_sigma
    M = A @ A.T
    return M[0, 0], M[1, 1], M[0, 1]


def psf_moments(g):
    A = np.array([galsim.Shear(g1=a, g2=b).getMatrix() * s for a, b, s in zip(g['g1'], g['g2'], g['sigma'])])
    M = A @ np.transpose(A, (0, 2, 1))
    return M[:, 0, 0], M[:, 1, 1], M[:, 0, 1]


def proxy(args):
    mode, t, run = args
    c = cat(mode, t, run)
    img = fits.getdata(RIMG if mode == 'real' else TIMG.format(k='image', td=t.replace('.', '-'))).astype(np.float64)
    g = grid(mode, t); gtree = cKDTree(np.c_[g['x'], g['y']])
    Pxx, Pyy, Pxy = psf_moments(g)
    sel = (c['MAG_AUTO'] > 24.5) & (c['MAG_AUTO'] < 26) & (c['FLAGS'] < 4)
    c = c[sel]
    x, y = c['XWIN_IMAGE'] - 1, c['YWIN_IMAGE'] - 1
    _, gi = gtree.query(np.c_[x, y])
    u1 = np.full(len(c), np.nan); u2 = u1.copy()
    h = 12
    for k in range(len(c)):
        ix, iy = int(round(x[k])), int(round(y[k]))
        if ix < h or iy < h or ix >= img.shape[1] - h or iy >= img.shape[0] - h: continue
        st = img[iy - h:iy + h + 1, ix - h:ix + h + 1] - c['BACKGROUND'][k]
        mxx, myy, mxy = mom(np.ascontiguousarray(st))
        j = gi[k]; Tp = Pxx[j] + Pyy[j]
        u1[k] = ((mxx - myy) - (Pxx[j] - Pyy[j])) / Tp
        u2[k] = (2 * mxy - 2 * Pxy[j]) / Tp
    pe = np.array([galsim.Shear(g1=a, g2=b).e1 for a, b in zip(g['g1'][gi], g['g2'][gi])]), \
        np.array([galsim.Shear(g1=a, g2=b).e2 for a, b in zip(g['g1'][gi], g['g2'][gi])])
    return mode, t, run, dict(ra=c['XWIN_WORLD'], dec=c['YWIN_WORLD'], mag=c['MAG_AUTO'], snr=c['SNR_WIN'],
                              u1=u1, u2=u2, p1=pe[0], p2=pe[1], pg1=g['g1'][gi], pg2=g['g2'][gi])


def load_truth():
    """Truth galaxies and stars of the patch, read once before the pool forks."""
    global TRUTH, STARS
    with fits.open(f'{SIMS}/skills_river1_shared/truth.fits', memmap=True) as h:
        d = h[1].data
        m = (d['RA'] > 146.5) & (d['RA'] < 154.5) & (d['DEC'] > 31.3) & (d['DEC'] < 34.7)
        TRUTH = {k: np.asarray(d[k][m]) for k in ('RA', 'DEC', 'MAG_R', 'G1_INT', 'G2_INT')}
    with fits.open(f'{SIMS}/skills_river1_shared/stars.fits', memmap=True) as h:
        STARS = {k: np.asarray(h[1].data[k]) for k in ('RA', 'DEC')}


if __name__ == '__main__':
    load_truth()
    part_a(); part_a2()
    # counts
    REP['B'] = {'real_253.246': {r: int(len(cat('real', '253.246', r))) for r in runs_of('real', '253.246')}}
    MC = json.load(open(f'{OUT}/kernels/real/253.246/coadd_psf.json'))
    # the real tile against the MegaPipe catalogue (what the unions_catalogue join would keep)
    mp = np.loadtxt('/scratch/cmurray/psf_improved/inputs/catalogues/CFIS.253.246.r.cat', usecols=(1, 2, 5))
    mtree = cKDTree(mp[:, :2])
    REP['B']['real_vs_megapipe'] = {}
    for r in runs_of('real', '253.246'):
        c = cat('real', '253.246', r)
        d, _ = mtree.query(np.c_[c['X_IMAGE'], c['Y_IMAGE']])
        REP['B']['real_vs_megapipe'][r] = dict(n=len(c), paired_1px=float(np.mean(d < 1.0)), megapipe_n=len(mp),
                                               unpaired_faint=int(((d >= 1) & (c['MAG_AUTO'] > 24.5)).sum()))
    with Pool(NP) as pool:
        tb = pool.map(tile_b, TILES)
    TR = {t: tr for t, tr, _ in tb}; RES = {t: r for t, _, r in tb}
    runs = sorted(set.intersection(*[set(RES[t]) for t in TILES]))
    tidx = np.concatenate([np.full(len(TR[t]['mag']), i) for i, t in enumerate(TILES)])
    mag = np.concatenate([TR[t]['mag'] for t in TILES])
    g1 = np.concatenate([TR[t]['g1'] for t in TILES]); g2 = np.concatenate([TR[t]['g2'] for t in TILES])
    p1 = np.concatenate([TR[t]['p1'] for t in TILES]); p2 = np.concatenate([TR[t]['p2'] for t in TILES])
    bins = [22, 23, 23.5, 24, 24.5, 25, 25.5, 26, 27]
    B = {}
    for r in runs:
        det = np.concatenate([RES[t][r]['det'] for t in TILES])
        comp = [float(det[(mag >= lo) & (mag < hi)].mean()) for lo, hi in zip(bins[:-1], bins[1:])]
        B[r] = dict(n=int(sum(RES[t][r]['n'] for t in TILES)), n_spurious=int(sum(RES[t][r]['n_spur'] for t in TILES)),
                    n_faint=int(sum(RES[t][r]['n_faint'] for t in TILES)),
                    faint_spurious=int(sum(RES[t][r]['faint_spur'] for t in TILES)),
                    completeness=dict(zip([f'{lo}-{hi}' for lo, hi in zip(bins[:-1], bins[1:])], comp)),
                    compl_245_255=float(det[(mag >= 24.5) & (mag < 25.5)].mean()),
                    alpha_int_r245=alpha(g1, g2, p1, p2, tidx, det & (mag > 24.5)),
                    alpha_int_r245_26=alpha(g1, g2, p1, p2, tidx, det & (mag > 24.5) & (mag < 26)))
    REP['B']['twin'] = B
    REP['B']['twin_parent_alpha_int_r245'] = alpha(g1, g2, p1, p2, tidx, (mag > 24.5) & (mag < 26))
    # fidelity: round 1.0 against the stamp arm's final_cat (whose sexcat ran on the same image)
    import h5py
    f = h5py.File(ARM, 'r')['patches/1z2z_skills_river1']
    REP['B']['fidelity_round1.0_vs_arm_final_cat'] = {t: [int(RES[t]['round-1.0']['n']), int(len(f[t]))] for t in TILES[:5]}
    # C: proxies
    jobs = [('twin', t, r) for t in TILES for r in ['round-1.0'] + RUNS] + [('real', '253.246', r) for r in ['round-1.0'] + RUNS]
    with Pool(NP) as pool:
        PR = pool.map(proxy, jobs)
    C = {}
    for mode in ('twin', 'real'):
        for r in ['round-1.0'] + RUNS:
            rows = [(t, d) for m, t, rr, d in PR if m == mode and rr == r]
            ti = np.concatenate([np.full(len(d['u1']), i) for i, (t, d) in enumerate(rows)])
            D = {k: np.concatenate([d[k] for _, d in rows]) for k in rows[0][1]}
            ok = np.isfinite(D['u1']) & np.isfinite(D['u2']) & (np.abs(D['u1']) < 5) & (np.abs(D['u2']) < 5)
            C[f'{mode} {r}'] = dict(alpha_u_mag245_26=alpha(D['u1'], D['u2'], D['p1'], D['p2'], ti, ok),
                                    alpha_u_mag245_25=alpha(D['u1'], D['u2'], D['p1'], D['p2'], ti, ok & (D['mag'] < 25)),
                                    alpha_u_mag25_26=alpha(D['u1'], D['u2'], D['p1'], D['p2'], ti, ok & (D['mag'] >= 25)),
                                    mean_u=[float(np.mean(D['u1'][ok])), float(np.mean(D['u2'][ok]))],
                                    mean_p=[float(np.mean(D['p1'][ok])), float(np.mean(D['p2'][ok]))],
                                    # no-mean-subtraction slope, for a single tile where the PSF hardly varies
                                    slope_u_on_p=float((np.sum(D['u1'][ok] * D['p1'][ok]) + np.sum(D['u2'][ok] * D['p2'][ok])) /
                                                       (np.sum(D['p1'][ok]**2) + np.sum(D['p2'][ok]**2))),
                                    n=int(ok.sum()))
            np.savez_compressed(f'{OUT}/proxy-{mode}-{r}.npz', tile=ti, **D)
    REP['C'] = C
    # calibrate the proxy against ngmix on the round sample: match round-1.0 faint detections to the arm's final_cat
    cal = []
    rows = [(t, d) for m, t, rr, d in PR if m == 'twin' and rr == 'round-1.0']
    for i, (t, d) in enumerate(rows):
        a = f[t]
        cols = a.dtype.names
        tree = cKDTree(np.c_[a['XWIN_WORLD'], a['YWIN_WORLD']])
        dd, j = tree.query(np.c_[d['ra'], d['dec']])
        m = dd < 0.2 / 3600
        G1, G2 = a['NGMIX_G1_NOSHEAR'][j], a['NGMIX_G2_NOSHEAR'][j]
        P1, P2 = a['NGMIX_G1_PSF_ORIG_NOSHEAR'][j], a['NGMIX_G2_PSF_ORIG_NOSHEAR'][j]
        fl = a['NGMIX_FLAGS_NOSHEAR'][j]
        cal.append(dict(t=np.full(m.sum(), i), u1=d['u1'][m], u2=d['u2'][m], p1=d['p1'][m], p2=d['p2'][m],
                        G1=G1[m], G2=G2[m], P1=P1[m], P2=P2[m], fl=fl[m]))
    cal = {k: np.concatenate([c[k] for c in cal]) for k in cal[0]}
    ok = np.isfinite(cal['u1']) & (np.abs(cal['u1']) < 5) & (np.abs(cal['u2']) < 5) & (cal['fl'] == 0) & \
        np.isfinite(cal['G1']) & (np.abs(cal['G1']) < 1) & (cal['P1'] > -9)
    REP['C']['proxy_vs_ngmix_round_twin'] = dict(
        alpha_u=alpha(cal['u1'], cal['u2'], cal['p1'], cal['p2'], cal['t'], ok),
        alpha_ngmix_raw_on_grid_psf=alpha(cal['G1'], cal['G2'], cal['p1'], cal['p2'], cal['t'], ok),
        alpha_ngmix_raw_on_ngmix_psf=alpha(cal['G1'], cal['G2'], cal['P1'], cal['P2'], cal['t'], ok),
        n=int(ok.sum()))

    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if not isinstance(v, np.ndarray)}
        return o
    json.dump(clean(REP), open(os.environ.get('PILOT_JSON', '/project/6001537/cmurray/psf_improved/psfdetect/pilot.json'), 'w'), indent=1)
    print(json.dumps(clean(REP), indent=1))
