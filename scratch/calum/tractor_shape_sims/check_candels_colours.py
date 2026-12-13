"""Truth colours inside the catalogue's 0.7" aperture against the catalogue's colours (same HST weights),
and the truth's total colours: python check_candels_colours.py <truth dir>"""
import json, sys
import numpy as np
d = sys.argv[1]
meta = json.load(open(f'{d}/meta.json'))
rows = []
for m in meta:
    f = np.load(f"{d}/{m['ident']}.npz")
    T = {b: f[f'T_{b}'].astype(float) for b in 'griz'}
    n = T['r'].shape[0]
    y, x = np.mgrid[:n, :n] - n // 2
    ap = np.hypot(x, y) < 0.35 / m['pix_arcsec']
    ca = {b: T[b][ap].sum() / T['r'][ap].sum() for b in 'giz'}
    rows.append([2.5 * np.log10(ca[b] / m['col_cat'][b]) for b in 'gz'] + [2.5 * np.log10(m['col'][b] / m['col_cat'][b]) for b in 'gz'])
r = np.array(rows)
print('median mag offsets (truth - catalogue), F_b/F_r: aperture g %.3f z %.3f | total g %.3f z %.3f' % tuple(np.median(r, 0)))
print('16-84 %% aperture g %.3f..%.3f z %.3f..%.3f' % (*np.percentile(r[:, 0], [16, 84]), *np.percentile(r[:, 1], [16, 84])))
