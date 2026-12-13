"""The p3ab400 region: 400 contiguous P3a+P3b tiles (rows 277-296, the 20 central tiles of each row of the genshear
100 deg2 footprint), split into 16 compact chunks of 25 by recursive median bisection on the sky, and its exposures
(from each tile's HISTORY, as ShapePipe's find_exposures reads them).

  python make_p3ab400.py        -> p3ab400.txt, p3ab400/chunk-NN.txt, p3ab400/exposures.txt, p3ab400/chunk_exposures.json
"""
import json, os, re
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
GS = '/project/6001537/cmurray/psf_lead/genshear_100deg2/tiles.txt'      # the 709 P3a+P3b tiles (read only)
WL = '/project/def-mjhudson/unions-wl'
rows = {}
for t in open(GS).read().split():
    x, y = map(int, t.split('.')); rows.setdefault(y, []).append(x)
tiles = []
for y in range(277, 297):
    xs = sorted(rows[y]); s = int(round((xs[0] + xs[-1]) / 2 - 9.5))
    assert all(x in xs for x in range(s, s + 20)), y
    tiles += [f'{x:03d}.{y:03d}' for x in range(s, s + 20)]
assert len(tiles) == 400
for t in tiles:
    for f in (f'{WL}/tiles/CFIS.{t}.r.fits', f'{WL}/tiles/CFIS.{t}.r.weight.fits.fz', f'{WL}/catalogues/CFIS.{t}.r.cat',
              f'{WL}/catalogues/CFIS.{t}.r.seg.fits.fz'):
        assert os.path.exists(f), f
x = np.array([int(t.split('.')[0]) for t in tiles]); y = np.array([int(t.split('.')[1]) for t in tiles])
dec = y / 2 - 90; ra = x / 2 / np.cos(np.radians(dec))
X = np.c_[(ra - ra.mean()) * np.cos(np.radians(dec.mean())), dec]


def split(idx, n):
    if n == 1: return [idx]
    p = X[idx]; ax = np.argmax(p.max(0) - p.min(0)); o = idx[np.argsort(p[:, ax], kind='stable')]
    h = len(o) // 2
    return split(o[:h], n // 2) + split(o[h:], n // 2)


chunks = split(np.arange(400), 16)
chunks.sort(key=lambda c: (-X[c, 1].mean(), X[c, 0].mean()))
open(f'{HERE}/p3ab400.txt', 'w').write('\n'.join(tiles) + '\n')
hist = {}
for t in tiles:
    h = fits.getheader(f'{WL}/tiles/CFIS.{t}.r.fits')
    hist[t] = sorted(set(re.findall(r'(\d{7})p', ' '.join(str(v) for v in h.get('HISTORY', [])))))
ce = {}
for i, c in enumerate(chunks):
    tl = sorted(tiles[j] for j in c); assert len(tl) == 25
    open(f'{HERE}/p3ab400/chunk-{i:02d}.txt', 'w').write('\n'.join(tl) + '\n')
    ce[f'chunk-{i:02d}'] = sorted(set(e for t in tl for e in hist[t]))
allexp = sorted(set(e for t in tiles for e in hist[t]))
open(f'{HERE}/p3ab400/exposures.txt', 'w').write('\n'.join(allexp) + '\n')
json.dump(dict(tile_exposures=hist, chunk_exposures=ce), open(f'{HERE}/p3ab400/chunk_exposures.json', 'w'), indent=0)
have = set(f[:7] for f in os.listdir(f'{WL}/exposures') if f.endswith('p.fits.fz'))
print('tiles 400; exposures', len(allexp), 'missing on disk', [e for e in allexp if e not in have])
print('exposures per chunk', [len(v) for v in ce.values()], 'sum', sum(len(v) for v in ce.values()))
