"""Moments of every base PSF model at the scored held-out stars of one exposure (Piff venv).
Scored stars and their moments follow psf_lead/deschain/des_chain.py fit_main (imported, not edited): HSM in sky
coordinates, g1, g2, T and Piff's fourth-order M11, M20, M02, M22, M31, M13 (9 numbers). Each base is drawn at the
star's sub-pixel position unless '_cen' (centred, as ShapePipe's released catalogue gives galaxies).
  python score_exp.py PKG SEL.npz PSFDIR OUT.npz"""
import sys, os, glob, json, time
import numpy as np
sys.path.insert(0, '/project/6001537/cmurray/psf_lead/deschain')
import des_chain as DC
FS = DC.FS
d, selpath, psfdir, outf = sys.argv[1:5]
E = os.path.basename(d.rstrip('/'))
hd, hdrs, _ = FS.load(d, E)
S = dict(np.load(selpath, allow_pickle=True))
jac = {c: DC.local_jac(hdrs[c]) for c in hdrs}
sc = np.flatnonzero(S['score']); ns = len(sc)
o = {k: S[k][sc] for k in ['ccd', 'MAG_AUTO', 'SNR_WIN', 'XWIN_IMAGE', 'YWIN_IMAGE', 'XWIN_WORLD', 'YWIN_WORLD', 'r1_reserve',
                           'g_match', 'g_clean', 'gi', 'des_like', 'peak']}
o['exp'] = np.full(ns, int(E))
rows = [hd[int(S['ccd'][k])][2].data[int(S['row'][k])] for k in sc]
off = np.array([DC.star_offset(r, hdrs[int(S['ccd'][k])]) for r, k in zip(rows, sc)])
ds = [DC.detsec(hdrs[int(S['ccd'][k])]) for k in sc]
o['xfp'] = np.array([a[0] + a[1] * (S['XWIN_IMAGE'][k] - 1) for a, k in zip(ds, sc)])
o['yfp'] = np.array([a[2] + a[3] * (S['YWIN_IMAGE'][k] - 1) for a, k in zip(ds, sc)])
J = [jac[int(S['ccd'][k])](S['XWIN_IMAGE'][k], S['YWIN_IMAGE'][k]) for k in sc]
# local Jacobian (sky arcsec per pixel) kept so moment-space corrections can be mapped to chip axes
o['jac'] = np.array([[j.dudx, j.dudy, j.dvdx, j.dvdy] for j in J], np.float32)
st = np.full((ns, 9), np.nan)
for i, r in enumerate(rows):
    vig = np.asarray(r['VIGNET'], float); st[i] = DC.moments(vig, J[i], vig <= -1e30)
o['star'] = st.astype(np.float32)
def score(tag, pathfn, centred=False):
    a = np.full((ns, 9), np.nan); mods = {}
    for i, k in enumerate(sc):
        c = int(S['ccd'][k])
        if c not in mods:
            p = pathfn(c); mods[c] = DC.PSFExModel(p) if p and os.path.exists(p) else None
            if mods[c] is not None and mods[c].accepted < 1: mods[c] = None
        if mods[c] is None: continue
        a[i] = DC.moments(mods[c].render(S['XWIN_IMAGE'][k], S['YWIN_IMAGE'][k], 0. if centred else off[i, 0],
                                         0. if centred else off[i, 1]), J[i])
    o[tag] = a.astype(np.float32)
t0 = time.time()
rel = lambda c: f'{d}/psf/star_split_ratio_80-{E}-{c}.psf'
ref = lambda arm: (lambda c: (glob.glob(f'{psfdir}/{arm}/{c}/*.psf') or [None])[0])
score('r1_cen', rel, True); score('r1', rel)
score('p10A_cen', ref('p10A'), True)
for arm in ('r07', 'p10A', 'p07A', 'p07Ap'): score(arm, ref(arm))
# sample A's own training stars, with p07A and p07Ap at them (PSFEx's fit error is hidden here: kept to test
# whether corrections may also be fitted on training stars, as the MegaCam thread found they gain less)
tr = np.flatnonzero(S['A']); nt = len(tr)
trows = [hd[int(S['ccd'][k])][2].data[int(S['row'][k])] for k in tr]
toff = np.array([DC.star_offset(r, hdrs[int(S['ccd'][k])]) for r, k in zip(trows, tr)]).reshape(-1, 2)
TJ = [jac[int(S['ccd'][k])](S['XWIN_IMAGE'][k], S['YWIN_IMAGE'][k]) for k in tr]
for k in ['ccd', 'MAG_AUTO', 'SNR_WIN', 'XWIN_IMAGE', 'YWIN_IMAGE', 'XWIN_WORLD', 'YWIN_WORLD', 'peak']: o['t_' + k] = S[k][tr]
ts = np.full((nt, 9), np.nan)
for i, r in enumerate(trows):
    vig = np.asarray(r['VIGNET'], float); ts[i] = DC.moments(vig, TJ[i], vig <= -1e30)
o['t_star'] = ts.astype(np.float32)
for arm in ('p07A', 'p07Ap'):
    a = np.full((nt, 9), np.nan); mods = {}
    for i, k in enumerate(tr):
        c = int(S['ccd'][k])
        if c not in mods:
            p = ref(arm)(c); mods[c] = DC.PSFExModel(p) if p and os.path.exists(p) else None
            if mods[c] is not None and mods[c].accepted < 1: mods[c] = None
        if mods[c] is None: continue
        a[i] = DC.moments(mods[c].render(S['XWIN_IMAGE'][k], S['YWIN_IMAGE'][k], toff[i, 0], toff[i, 1]), TJ[i])
    o['t_' + arm] = a.astype(np.float32)
o['t_inAp'] = S['peak'][tr] < 2e4
# training-star counts per CCD for each set (fit-noise covariate)
o['ntrain'] = np.array([[np.sum(S[s] & (S['ccd'] == c)) for s in ('r1t', 'A')] for c in o['ccd']], np.int16)
o['meta'] = np.array(json.dumps(dict(E=E, nscore=ns, s=round(time.time() - t0, 1))))
np.savez_compressed(outf, **o)
print(E, 'wrote', outf, ns, 'stars', round(time.time() - t0, 1), 's', flush=True)
