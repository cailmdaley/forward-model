"""Real-data PSF leakage of the full own selections: stamp+psfdetect (coadd_psf kernel, 0.68) vs stamp (round filter).

  python real_alpha.py ROUND_PRODUCTS PSFDETECT_PRODUCTS ROUND_PHOTJOIN PSFDETECT_PHOTJOIN OUT.json

Each branch keeps its own object list and its own v2 selection (river deliver.py `selected`), except that the
17.5 < MAG < 24.7 cut and the magnitude bins use the MegaPipe r MAG_AUTO joined by photjoin.py (mutual nearest
neighbour 0.5") for both branches, so the magnitude axis is the same for both (SExtractor's own MAG_AUTO moves by
-0.02 mag with the PSF-shaped filter). Objects photjoin cannot match have no MegaPipe magnitude and drop out; their
count is reported.

alpha = sum_c sum_i e_c p~_c / sum_c sum_i p~_c^2, e = g / R with R = R_gamma + R_S (each the mean of its 11 and 22
diagonals): R_gamma = <g_1P - g_1M>/0.02 on the selection, R_S = (<g>_{cuts on 1P} - <g>_{cuts on 1M})/0.02 with the
S/N and T/T_PSF_ORIG_NOSHEAR cuts (and S/N bins) re-made on each sheared branch (as an_twin_alpha.py); p~ = PSF ellipticity (NGMIX_G*_PSF_ORIG_NOSHEAR) minus its sample mean. Errors: delete-one-tile jackknife
(25 tiles); the difference is jackknifed with the same tile removed from both branches.
round-only / psfdetect-only: selected objects whose MegaPipe object (TILE_UNIQUE_ID_MP) is not selected in the other.
"""
import glob
import json
import sys

import h5py
import numpy as np
from astropy.io import fits

RP, PP, RJ, PJ, OUT = sys.argv[1:6]
LABEL = sys.argv[6] if len(sys.argv) > 6 else 'psfdetect'   # name of the test branch in the output
SH = ('NOSHEAR', '1P', '1M', '2P', '2M')
MASKS = ['MASK_1_Faint_star_halos', 'MASK_2_Bright_star_halos', 'MASK_4_Stars', 'MASK_8_Manual', 'MASK_64_r', 'MASK_1024_Maximask']
COLS = ['NUMBER', 'FLAGS', 'NGMIX_MCAL_FLAGS', 'NGMIX_G1_PSF_ORIG_NOSHEAR', 'NGMIX_G2_PSF_ORIG_NOSHEAR', 'NGMIX_T_PSF_ORIG_NOSHEAR',
        'NGMIX_T_NOSHEAR', 'NGMIX_FLUX_NOSHEAR', 'NGMIX_FLUX_ERR_NOSHEAR', 'MAG_AUTO', 'NGMIX_IMAFLAGS_ISO'] + \
       [f'NGMIX_G{c}_{s}' for c in (1, 2) for s in SH] + [f'NGMIX_FLAGS_{s}' for s in SH] + \
       [f'NGMIX_{q}_{s}' for q in ('FLUX', 'FLUX_ERR', 'T') for s in SH[1:]]


def load(prod, join):
    f = h5py.File(glob.glob(prod + '/final_cat_*.hdf5')[0], 'r'); g = f['patches'][list(f['patches'].keys())[0]]
    tiles = sorted(g.keys())
    o = {k: np.concatenate([g[t][k] for t in tiles]) for k in COLS}
    o['MASK'] = np.concatenate([np.sum([g[t][k] != 0 for k in MASKS], 0) for t in tiles])
    o['tile'] = np.concatenate([np.full(len(g[t]), i) for i, t in enumerate(tiles)])
    j = fits.getdata(join, 1)
    ti = {t: i for i, t in enumerate(tiles)}
    jk_ = np.array([ti[t.strip()] for t in j['TILE']]) * 10**7 + j['NUMBER']
    ok_ = o['tile'] * 10**7 + o['NUMBER']
    srt = np.argsort(jk_); pos = np.searchsorted(jk_[srt], ok_); pos = np.clip(pos, 0, len(jk_) - 1)
    hit = jk_[srt][pos] == ok_
    assert hit.all(), (prod, (~hit).sum())
    r = srt[pos]
    o['MP_MAG'] = np.where(j['MP_FLAG'][r] == 0, j['MP_MAG_AUTO'][r], np.nan)
    o['MPID'] = np.where(j['MP_FLAG'][r] == 0, j['TILE_UNIQUE_ID_MP'][r], -1)
    return o, tiles


def selected(g, mag, s='NOSHEAR'):
    with np.errstate(all='ignore'):
        m = (g['FLAGS'] == 0) & (g['MASK'] == 0) & (g['NGMIX_IMAFLAGS_ISO'] == 0) & (g['NGMIX_MCAL_FLAGS'] == 0)
        m &= g[f'NGMIX_FLUX_{s}'] / g[f'NGMIX_FLUX_ERR_{s}'] > 10
        m &= g[f'NGMIX_T_{s}'] / g['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0.5
        m &= (mag > 17.5) & (mag < 24.7)
        m &= np.isfinite(g['NGMIX_T_PSF_ORIG_NOSHEAR']) & (g['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0)
        for s in SH:
            m &= g['NGMIX_FLAGS_' + s] == 0
            for cc in (1, 2):
                x = g[f'NGMIX_G{cc}_{s}']; m &= np.isfinite(x) & (np.abs(x) < 1)
    return m


def alpha(g, ms):
    """ms: dict shear branch -> selection mask (cuts re-made on that branch, same bin and tile restriction)."""
    m = ms['NOSHEAR']
    if m.sum() < 50: return np.nan, np.nan, np.nan
    Rg = 0.5 * (np.mean((g['NGMIX_G1_1P'][m] - g['NGMIX_G1_1M'][m]) / 0.02) + np.mean((g['NGMIX_G2_2P'][m] - g['NGMIX_G2_2M'][m]) / 0.02))
    Rs = 0.5 * ((np.mean(g['NGMIX_G1_NOSHEAR'][ms['1P']]) - np.mean(g['NGMIX_G1_NOSHEAR'][ms['1M']])) +
                (np.mean(g['NGMIX_G2_NOSHEAR'][ms['2P']]) - np.mean(g['NGMIX_G2_NOSHEAR'][ms['2M']]))) / 0.02
    R = Rg + Rs
    num = den = 0.
    for c in (1, 2):
        p = g[f'NGMIX_G{c}_PSF_ORIG_NOSHEAR'][m].astype(float); p = p - p.mean()
        num += np.sum(g[f'NGMIX_G{c}_NOSHEAR'][m] / R * p); den += np.sum(p ** 2)
    return num / den, R, Rs


def jk(fn, ntile):
    full = np.array(fn(None), float)
    reps = np.array([fn(k) for k in range(ntile)], float)
    return full, np.sqrt((ntile - 1) / ntile * np.nansum((reps - np.nanmean(reps, 0)) ** 2, 0))


R_, tr = load(RP, RJ); P_, tp = load(PP, PJ)
assert tr == tp
NT = len(tr)
G = dict(round=R_, psfdetect=P_)
with np.errstate(all='ignore'):
    snr = {k: {s: g[f'NGMIX_FLUX_{s}'] / g[f'NGMIX_FLUX_ERR_{s}'] for s in SH} for k, g in G.items()}
SEL = {k: {s: selected(g, g['MP_MAG'], s) for s in SH} for k, g in G.items()}
SEL_OWN = {k: {s: selected(g, g['MAG_AUTO'], s) for s in SH} for k, g in G.items()}
ONLY = {}
for a, b in (('round', 'psfdetect'), ('psfdetect', 'round')):
    # the only-sets are defined on the NOSHEAR selection; their R_S re-makes the cuts within the same objects
    o = ~np.isin(G[a]['MPID'], G[b]['MPID'][SEL[b]['NOSHEAR']])
    ONLY[a] = {s: SEL[a][s] & o for s in SH}

BINS = {'all': lambda k, s: np.ones(len(G[k]['tile']), bool)}
for lo, hi in ((23, 24), (24, 24.5), (24.5, 24.7)):
    BINS[f'mag {lo}-{hi}'] = (lambda lo, hi: lambda k, s: (G[k]['MP_MAG'] >= lo) & (G[k]['MP_MAG'] < hi))(lo, hi)
for lo, hi in ((10, 15), (15, 25)):
    BINS[f'snr {lo}-{hi}'] = (lambda lo, hi: lambda k, s: (snr[k][s] >= lo) & (snr[k][s] < hi))(lo, hi)


def restrict(ms, g, drop):
    return ms if drop is None else {s: m & (g['tile'] != drop) for s, m in ms.items()}


def stat(sel):
    def fn(drop):
        out = []
        for k in ('round', 'psfdetect'):
            a, R, Rs = alpha(G[k], restrict(sel[k], G[k], drop)); out += [a, R, Rs]
        out += [out[3] - out[0], out[4] - out[1], out[5] - out[2]]
        return out
    return fn


def fmt(x, e, i): return [float(x[i]), float(e[i])]


res = dict(test_branch=LABEL, round_products=RP, psfdetect_products=PP, round_photjoin=RJ, psfdetect_photjoin=PJ, n_tiles=NT,
           note='v2 cuts with 17.5<MP_MAG_AUTO<24.7 (MegaPipe r via photjoin, 0.5 arcsec mutual NN); R=R_gamma+R_S per sample; '
                'tile jackknife, same tile removed from both', results={})
for nm, bf in BINS.items():
    sel = {k: {s: SEL[k][s] & bf(k, s) for s in SH} for k in G}
    x, e = jk(stat(sel), NT)
    r = dict(n_round=int(sel['round']['NOSHEAR'].sum()), n_psfdetect=int(sel['psfdetect']['NOSHEAR'].sum()),
             alpha_round=fmt(x, e, 0), R_round=fmt(x, e, 1), R_S_round=fmt(x, e, 2),
             alpha_psfdetect=fmt(x, e, 3), R_psfdetect=fmt(x, e, 4), R_S_psfdetect=fmt(x, e, 5),
             d_alpha=fmt(x, e, 6), d_R=fmt(x, e, 7), d_R_S=fmt(x, e, 8))
    for k in ('round', 'psfdetect'):
        ms = {s: ONLY[k][s] & bf(k, s) for s in SH}
        x2, e2 = jk(lambda d, ms=ms, k=k: list(alpha(G[k], restrict(ms, G[k], d))), NT)
        r[f'{k}_only'] = dict(n=int(ms['NOSHEAR'].sum()), alpha=fmt(x2, e2, 0), R=fmt(x2, e2, 1), R_S=fmt(x2, e2, 2))
    res['results'][nm] = r
    print(nm, json.dumps(r), flush=True)
# checks: the own-MAG_AUTO selection (as the mouth), and what the MegaPipe join drops
x, e = jk(stat(SEL_OWN), NT)
res['check_own_mag_auto'] = dict(n_round=int(SEL_OWN['round']['NOSHEAR'].sum()), n_psfdetect=int(SEL_OWN['psfdetect']['NOSHEAR'].sum()),
                                 alpha_round=fmt(x, e, 0), alpha_psfdetect=fmt(x, e, 3), d_alpha=fmt(x, e, 6))
for k, g in G.items():
    nomag = selected(g, g['MAG_AUTO']) & ~np.isfinite(g['MP_MAG'])
    res['check_own_mag_auto'][f'{k}_selected_own_mag_but_no_megapipe_match'] = int(nomag.sum())
print('check', json.dumps(res['check_own_mag_auto']), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
print('wrote', OUT)
