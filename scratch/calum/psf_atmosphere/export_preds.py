"""Export gp4/gp5 predictions at the held-out (c_test) stars for the MegaCam thread's rho1 scorer, in box_pha's frame and
units: sky-frame HSM g1, g2 (reduced shear) and T (arcsec^2), the same measurement as the build thread's stack2, keyed by expnum and row (index into the fit file's c_* arrays).
  python export_preds.py -> out/gp_preds_for_megacam.npz
Models: W4, NB4 (GP alone), MIX4 = (PSFEx + NB4)/2, MIXF = (PSFEx+fp6 + NB4)/2, W5/NB5 if gp5 has run, and W8/NB8 if
gp8 has run (S/N-weighted star noise, size corrected for magnitude; T includes the magnitude curve at each star). Checked: FP
round-trips to fit5_corr_pha.npz's model_* and PX to box_pha."""
import glob, numpy as np
MF = '/project/6001537/cmurray/megacam_fp_psf/'
coef = np.load(MF + 'out/fp.npz')['coef']; J = coef[:, :, 1:]; _U, _s, _Vt = np.linalg.svd(J); J = _U @ _Vt
def rot(e1, e2, cc, inv=False):
    Jc = J[cc]; Jc = np.swapaxes(Jc, 1, 2) if inv else Jc
    m = np.zeros((len(e1), 2, 2)); m[:, 0, 0] = 1 + e1; m[:, 1, 1] = 1 - e1; m[:, 0, 1] = m[:, 1, 0] = e2
    mp = np.einsum('nij,njk,nlk->nil', Jc, m, Jc); tr = mp[:, 0, 0] + mp[:, 1, 1]
    return (mp[:, 0, 0] - mp[:, 1, 1])/tr, 2*mp[:, 0, 1]/tr
def load(f):   # gp4.load, returning only what the export needs
    z = np.load(f)
    anysel = np.zeros(len(z['all_ccd']), bool)
    for k in z.files:
        if k.startswith('all_sel_'): anysel |= z[k]
    meas = (z['all_MAG_AUTO'] > 16.5) & (z['all_MAG_AUTO'] < 22.5) & (z['all_g_match'] | anysel)
    sb = z['all_sel_box'][meas]; s, m = z['star'], z['box_pha']
    ok = np.isfinite(s).all(1) & np.isfinite(m).all(1) & (s[:, 2] > 0) & (m[:, 2] > 0) & sb
    cc = z['c_ccd'][ok].astype(int); test = z['c_test'][ok]
    return cc[test], np.where(ok)[0][test], np.median(s[ok, 2][~test]), m[np.where(ok)[0][test]]
G = {}
for pat in ('out/gp4_[0-9]*.npy', 'out/gp5_[0-9]*.npy', 'out/gp8_[0-9]*.npy'):
    for f in glob.glob(pat):
        for r in np.load(f, allow_pickle=True): G.setdefault(r['name'], {}).update(r)
CF = np.load(MF + 'out/fit5_corr_pha.npz')
names = sorted(G); out = {k: [] for k in ('expnum', 'row')}; worst = dict(PX=0., FP=0.)
for n in names:
    r = G[n]; cc, row, Texp, bp = load('/scratch/cmurray/starsel/fit5/fit-%s.npz' % n)
    m1, m2 = rot(bp[:, 0], bp[:, 1], cc); PX = np.stack([m1, m2, bp[:, 2]/Texp - 1], 1)
    mods = {'W4': r['W4_1'], 'NB4': r['NB4_1'], 'MIX4': 0.5*(PX + r['NB4_1']), 'MIXF': 0.5*(r['FP'] + r['NB4_1']), 'FP': r['FP'], 'PX': PX}
    for k in ('W5', 'NB5', 'W8', 'NB8'):
        if k + '_1' in r: mods[k] = r[k + '_1']
    out['expnum'].append(np.full(len(row), int(n))); out['row'].append(row)
    for k, P in mods.items():
        g1, g2 = rot(P[:, 0], P[:, 1], cc, inv=True); T = (P[:, 2] + 1)*Texp
        for c, v in (('g1', g1), ('g2', g2), ('T', T)): out.setdefault('%s_%s' % (k, c), []).append(v)
        if k == 'PX': worst['PX'] = max(worst['PX'], abs(np.stack([g1, g2, T], 1) - bp[:, :3]).max())
        if k == 'FP':
            j = np.where(CF['expnum'] == int(n))[0][0]; sel = CF['exp'] == j; d = dict(zip(CF['row'][sel], range(sel.sum())))
            ii = np.array([d.get(q, -1) for q in row]); h = ii >= 0
            ref = np.stack([CF['model_g1'][sel][ii[h]], CF['model_g2'][sel][ii[h]], CF['model_T'][sel][ii[h]]], 1)
            worst['FP'] = max(worst['FP'], abs(np.stack([g1, g2, T], 1)[h] - ref).max())
out = {k: np.concatenate(v) for k, v in out.items()}
print('exposures', len(names), 'stars', len(out['row']), 'max round-trip error', worst)
out['readme'] = np.array(__doc__)
np.savez_compressed('out/gp_preds_for_megacam.npz', **out); print(sorted(out))
