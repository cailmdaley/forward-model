"""The river's g2c25 galaxy numbers against the released v2.0.0 calibrated catalogue on the same 25 tiles.

  python release_check.py release OUT_REL.json        (system python + arrow module: pyarrow)
  python release_check.py river OUT_REL.json OUT.json (psffix env: h5py)

release: n, n_eff and alpha of v2.0.0's calibrated sample (catalogs/calibrated, read only) on the tiles of g2c25.
river: the river's released-PSF branch, first as deliver.py defines it, then moved one step at a time onto the
release's definition, so each difference between the two n_eff values has its own number:
  deliver   v2 cuts of stages.py (T/T_PSF_ORIG > 0.5, S/N > 10, FLAGS 0, masks 1 2 4 8 64 1024), w = 1/(0.34^2 + sg^2)
  +relcuts  the release's cuts (config_mask.yaml: FLAGS & ~16 <= 2, masks 4 8 64 1024, N_EPOCH >= 2, 15 <= MAG <= 30,
            10 < S/N < 500, 0.707 < T/T_PSF_RECONV < 9), same weights
  +overlap  the release's overlap cut (sp_validation galaxy.classification_galaxy_overlap_ra_dec, 79e1d48): inside
            the tile's Dec band (centre +- 0.25 deg) and between the RA midpoints to its same-row neighbours; g2c25
            is survey interior, so every neighbour exists
  +w_des    the release's weight table (catalogs/des_weights.fits), the release's definition
and the size cuts 0.4 and 0.3 on the release's definition (w_des is undefined below 0.707: those objects take the
table's lowest-size cell at their S/N, the nearest the table has; quoted as a gain and flagged). The floor assumes a
galaxy below 0.707 is no noisier per unit weight than one just above it; it is not, so n_eff at 0.4 and 0.3 overstates
what the cut buys. fom_shear (n_eff / sigma_e^2, sigma_e after response) is the number to compare across cuts: it
charges the admitted galaxies for their larger e/R.
n_eff = (sum w)^2 / sum w^2 / area; area nominal (0.25 deg^2 per tile) for both, so the ratio river/release is exact.
alpha = sum(e . p) / sum(p . p), means removed, e calibrated by the sample's own global R (river) or as released,
p the PSF ellipticity at the galaxy; unweighted and w-weighted; delete-one-tile jackknife, and for each step its
change in alpha from the step before with a paired jackknife (the same tile deleted from both)
(25 adjacent tiles share exposures, so the jackknife may understate the error).
"""
import sys, os, json, glob
import numpy as np

TILES = ['%d.%d' % (x, y) for x in range(251, 256) for y in range(244, 249)]
AREA = 0.25 * len(TILES) * 3600.          # arcmin^2, nominal
V2 = '/project/6001537/cdaley/unions/data/v2.x/v2.0.0/catalogs'


def neff(w): return float(w.sum() ** 2 / (w ** 2).sum() / AREA)


def alpha(e1, e2, p1, p2, w, tile):
    def f(m):
        ww = w[m]; mu = lambda x: (ww * x[m]).sum() / ww.sum()
        x1, x2 = p1[m] - mu(p1), p2[m] - mu(p2); y1, y2 = e1[m] - mu(e1), e2[m] - mu(e2)
        return (ww * (x1 * y1 + x2 * y2)).sum() / (ww * (x1 * x1 + x2 * x2)).sum()
    full = f(np.ones(len(e1), bool)); ut = np.unique(tile)
    reps = np.array([f(tile != t) for t in ut]); k = len(ut)
    return [float(full), jk(reps), reps.tolist()]


def jk(reps):
    reps = np.asarray(reps); k = len(reps); return float(np.sqrt((k - 1) / k * ((reps - reps.mean()) ** 2).sum()))


def fom(e1, e2, w, tile):
    """Shear-noise figure of merit per arcmin^2: 1 / (area * var of the w-weighted mean shear, per component), with e
    already divided by R. Equals n_eff / sigma_e^2 with sigma_e^2 = sum w^2 (e1^2+e2^2)/2 / sum w^2 (after response),
    i.e. n_eff R^2 / sigma_raw^2. Jackknife over tiles of the per-tile-area-scaled value."""
    nt = len(np.unique(tile))
    def f(m):
        ww = w[m]; frac = len(np.unique(tile[m])) / nt
        return float(ww.sum() ** 2 / (ww ** 2 * 0.5 * (e1[m] ** 2 + e2[m] ** 2)).sum() / (AREA * frac))
    def s(m):
        ww = w[m]; return float(np.sqrt((ww ** 2 * 0.5 * (e1[m] ** 2 + e2[m] ** 2)).sum() / (ww ** 2).sum()))
    ut = np.unique(tile); full = f(np.ones(len(e1), bool))
    return [full, jk([f(tile != t) for t in ut])], s(np.ones(len(e1), bool))


def summary(e1, e2, p1, p2, w, tile):
    one = np.ones(len(e1)); fm, se = fom(e1, e2, w, tile)
    return dict(n=int(len(e1)), n_per_arcmin2=float(len(e1) / AREA), n_eff=neff(w), n_eff_unit=float(len(e1) / AREA),
                sigma_e_w=se, fom_shear=fm,
                alpha_unweighted=alpha(e1, e2, p1, p2, one, tile), alpha_weighted=alpha(e1, e2, p1, p2, w, tile))


if sys.argv[1] == 'release':
    import pyarrow.parquet as pq
    want = np.array([float(t) for t in TILES]); cols = ['e1', 'e2', 'w_des', 'e1_PSF', 'e2_PSF', 'SIZE_RATIO', 'SNR', 'TILE_ID', 'NUMBER']
    parts = []
    for f in sorted(glob.glob(f'{V2}/calibrated/dataset/Norder=5/*/*.parquet')):
        t = pq.read_table(f, columns=['TILE_ID']).column(0).to_numpy()
        h = np.isin(np.round(t, 3), want)
        if h.any():
            d = pq.read_table(f, columns=cols); parts.append({c: d.column(c).to_numpy()[h] for c in cols})
    R = {c: np.concatenate([p[c] for p in parts]) for c in cols}
    tile = np.round(R['TILE_ID'], 3)
    o = dict(tiles=TILES, area_arcmin2_nominal=AREA, survey=json.load(open(f'{V2}/survey.json'))['samples']['all'],
             per_tile_n={'%.3f' % t: int((tile == t).sum()) for t in want},
             release=summary(R['e1'], R['e2'], R['e1_PSF'], R['e2_PSF'], R['w_des'].astype(float), tile))
    np.savez_compressed(sys.argv[2].replace('.json', '.npz'), tile=tile, NUMBER=R['NUMBER'], w_des=R['w_des'], SNR=R['SNR'], SIZE_RATIO=R['SIZE_RATIO'],
                        e1=R['e1'], e2=R['e2'])
    json.dump(o, open(sys.argv[2], 'w'), indent=1); print(json.dumps(o['release'])); sys.exit()

# ------------------------------------------------------------------ river side
import h5py
from astropy.io import fits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stages as S
REL = json.load(open(sys.argv[2])); RN = np.load(sys.argv[2].replace('.json', '.npz'))
k, _ = S.key('g2c25', 'released', 'campaign')
f = h5py.File(glob.glob(f'{S.CACHE}/campaign/{k}/products/final_cat_*.hdf5')[0], 'r'); g = f['patches'][list(f['patches'])[0]]
tiles = sorted(g.keys()); assert tiles == TILES, tiles
SH = ('NOSHEAR', '1P', '1M', '2P', '2M')
cols = ['NUMBER', 'XWIN_WORLD', 'YWIN_WORLD', 'FLAGS', 'NGMIX_MCAL_FLAGS', 'NGMIX_G1_PSF_ORIG_NOSHEAR', 'NGMIX_G2_PSF_ORIG_NOSHEAR',
        'NGMIX_T_PSF_ORIG_NOSHEAR', 'NGMIX_T_PSF_RECONV_NOSHEAR', 'NGMIX_T_NOSHEAR', 'NGMIX_FLUX_NOSHEAR', 'NGMIX_FLUX_ERR_NOSHEAR',
        'MAG_AUTO', 'NGMIX_IMAFLAGS_ISO', 'NGMIX_G1_ERR_NOSHEAR', 'N_EPOCH', 'NGMIX_N_EPOCH'] + \
       [f'NGMIX_G{c}_{s}' for c in (1, 2) for s in SH] + [f'NGMIX_FLAGS_{s}' for s in SH] + \
       [f'NGMIX_{q}_{s}' for q in ('T', 'T_PSF_RECONV', 'FLUX', 'FLUX_ERR') for s in SH[1:]]
M = ['MASK_1_Faint_star_halos', 'MASK_2_Bright_star_halos', 'MASK_4_Stars', 'MASK_8_Manual', 'MASK_64_r', 'MASK_1024_Maximask']
G = {c: np.concatenate([g[t][c] for t in tiles]).astype(float) for c in cols}
for m in M: G[m] = np.concatenate([g[t][m] != 0 for t in tiles])
tile = np.concatenate([np.full(len(g[t]), float(t)) for t in tiles])
snr = G['NGMIX_FLUX_NOSHEAR'] / G['NGMIX_FLUX_ERR_NOSHEAR']
with np.errstate(all='ignore'):
    s_orig = G['NGMIX_T_NOSHEAR'] / G['NGMIX_T_PSF_ORIG_NOSHEAR']; s_rec = G['NGMIX_T_NOSHEAR'] / G['NGMIX_T_PSF_RECONV_NOSHEAR']
mc = (G['NGMIX_MCAL_FLAGS'] == 0) & np.isfinite(G['NGMIX_T_PSF_ORIG_NOSHEAR']) & (G['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0)
for s in SH:
    mc &= G['NGMIX_FLAGS_' + s] == 0
    for c in (1, 2): x = G[f'NGMIX_G{c}_{s}']; mc &= np.isfinite(x) & (np.abs(x) < 1)
sg = G['NGMIX_G1_ERR_NOSHEAR']; w_iv = 1 / (0.34 ** 2 + sg ** 2)
# tile overlap, the release's rule (CFIS tile xxx.yyy: dec = yyy/2 - 90, ra = xxx/2/cos dec; tiles 0.5 deg)
tx = np.floor(tile); ty = np.round((tile - tx) * 1000)
dec0 = ty / 2 - 90; cd0 = np.cos(np.radians(dec0))
ra, dec = G['XWIN_WORLD'], G['YWIN_WORLD']
nearest = (dec >= dec0 - 0.25) & (dec < dec0 + 0.25) & (ra >= (tx - 0.5) / 2 / cd0) & (ra < (tx + 0.5) / 2 / cd0)
# DES weight table
W = fits.open(f'{V2}/des_weights.fits'); wt = W['W_DES'].data; ed = W['W_EDGES'].data
def w_des(snr_, size_, T=False):
    i = np.clip(np.searchsorted(ed[0], snr_) - 1, 0, 19); j = np.clip(np.searchsorted(ed[1], size_) - 1, 0, 19)
    return wt[j, i] if T else wt[i, j]
# the table's axis order, from the release's own objects: which order gives back their w_des
_err = [float(np.median(np.abs(w_des(RN['SNR'], RN['SIZE_RATIO'], T) / RN['w_des'] - 1))) for T in (False, True)]
WT = bool(np.argmin(_err)); print('w_des table: median |w/w_release - 1| for (snr,size), (size,snr):', _err, flush=True)
assert min(_err) < 1e-6, _err
R1 = (G['NGMIX_G1_1P'] - G['NGMIX_G1_1M']) / 0.02; R2 = (G['NGMIX_G2_2P'] - G['NGMIX_G2_2M']) / 0.02


def stats(m, w):
    r1, r2 = np.average(R1[m], weights=w[m]), np.average(R2[m], weights=w[m])
    e1, e2 = G['NGMIX_G1_NOSHEAR'][m] / r1, G['NGMIX_G2_NOSHEAR'][m] / r2
    o = summary(e1, e2, G['NGMIX_G1_PSF_ORIG_NOSHEAR'][m], G['NGMIX_G2_PSF_ORIG_NOSHEAR'][m], w[m], tile[m])
    o.update(R11=float(r1), R22=float(r2)); return o


with np.errstate(all='ignore'):
    allm = M
    dl = (G['FLAGS'] == 0) & ~np.any([G[x] for x in allm], 0) & (G['NGMIX_IMAFLAGS_ISO'] == 0) & mc & (snr > 10) & (s_orig > 0.5) \
         & (G['MAG_AUTO'] > 17.5) & (G['MAG_AUTO'] < 24.7)
    fl = (G['FLAGS'].astype(int) & ~16) <= 2
    rel_base = fl & ~np.any([G[x] for x in M[2:]], 0) & (G['N_EPOCH'] >= 2) & (G['NGMIX_N_EPOCH'] >= 1) & mc \
               & (G['MAG_AUTO'] >= 15) & (G['MAG_AUTO'] <= 30) & (snr > 10) & (snr < 500) & (s_rec < 9)
    rel = rel_base & (s_rec > 0.707)
wd = w_des(snr, s_rec, WT)
O = dict(release=REL['release'], survey=REL['survey'], w_des_check=_err, steps={})
O['steps']['deliver'] = stats(dl, w_iv)
O['steps']['+relcuts'] = stats(rel, w_iv)
O['steps']['+overlap'] = stats(rel & nearest, w_iv)
O['steps']['+w_des'] = stats(rel & nearest, wd)
for c in (0.4, 0.3):
    O['steps'][f'size{c}_w_des_floor'] = stats(rel_base & nearest & (s_rec > c), wd)
    O['steps'][f'size{c}_ivar'] = stats(rel_base & nearest & (s_rec > c), w_iv)
O['steps']['+overlap_ivar_0707'] = O['steps']['+overlap']
# unweighted, how-deep's definition (N R^2 / var g): the gain from a deeper cut without weighting to absorb the noisy ones
unit = np.ones(len(snr))
# with metacal's selection response (the cut re-made on each sheared type's own size and S/N), as how-deep's R = Rg + RS
with np.errstate(all='ignore'):
    pre = fl & ~np.any([G[x] for x in M[2:]], 0) & (G['N_EPOCH'] >= 2) & (G['NGMIX_N_EPOCH'] >= 1) & mc \
          & (G['MAG_AUTO'] >= 15) & (G['MAG_AUTO'] <= 30) & nearest
    def cut_t(t, c):
        sn = G[f'NGMIX_FLUX_{t}'] / G[f'NGMIX_FLUX_ERR_{t}']; sz = G[f'NGMIX_T_{t}'] / G[f'NGMIX_T_PSF_RECONV_{t}']
        return pre & (sn > 10) & (sn < 500) & (sz < 9) & (sz > c)
for c in (0.707, 0.4, 0.3):
    m = rel_base & nearest & (s_rec > c)
    o = stats(m, unit)
    RS = [(G['NGMIX_G1_NOSHEAR'][cut_t('1P', c)].mean() - G['NGMIX_G1_NOSHEAR'][cut_t('1M', c)].mean()) / 0.02,
          (G['NGMIX_G2_NOSHEAR'][cut_t('2P', c)].mean() - G['NGMIX_G2_NOSHEAR'][cut_t('2M', c)].mean()) / 0.02]
    o.update(RS11=float(RS[0]), RS22=float(RS[1]))
    r1, r2 = o['R11'] + RS[0], o['R22'] + RS[1]
    fm, se = fom(G['NGMIX_G1_NOSHEAR'][m] / r1, G['NGMIX_G2_NOSHEAR'][m] / r2, unit[m], tile[m])
    o.update(fom_shear_with_Rsel=fm, sigma_e_with_Rsel=se)
    O['steps'][f'size{c}_unweighted'] = o
    print('unweighted s>%g: N %d R %.3f RS %.4f %.4f FoM R_shear %.1f, with R_sel %.1f' % (c, m.sum(), o['R11'], *RS, o['fom_shear'][0], fm[0]), flush=True)
# match to the release by (tile, NUMBER): how many of each side the other has
def key(t, n):          # (x, y, NUMBER) packed without collisions: NUMBER < 1e7
    x = np.floor(t).astype(np.int64); y = np.round((t - x) * 1000).astype(np.int64)
    return (x * 1000 + y) * 10 ** 7 + np.asarray(n).astype(np.int64)
kr = key(RN['tile'], RN['NUMBER']); kk = key(tile, G['NUMBER'])
m = rel & nearest
O['match'] = dict(river_in_release=float(np.isin(kk[m], kr).mean()), release_in_river=float(np.isin(kr, kk[m]).mean()),
                  release_in_river_any=float(np.isin(kr, kk).mean()))
assert len(np.unique(kr)) == len(kr)
# why the release-definition arm's FoM (same n_eff) differs from the release's: on the matched galaxies, the release's
# effective response (its e against the river's raw g) and each side's w-weighted shape dispersion after response
_, ia, ib = np.intersect1d(kk[m], kr, return_indices=True); mi = np.flatnonzero(m)[ia]; wv = RN['w_des'][ib].astype(float)
O['fom_gap'] = dict(n_matched=int(len(ia)), R11_river=O['steps']['+w_des']['R11'], R22_river=O['steps']['+w_des']['R22'])
for c in (1, 2):
    g_raw = G[f'NGMIX_G{c}_NOSHEAR'][mi].astype(float); e_rel = RN[f'e{c}'][ib].astype(float)
    O['fom_gap'][f'R{c}{c}_release_effective'] = float((wv * g_raw * e_rel).sum() / (wv * e_rel ** 2).sum())
    O['fom_gap'][f'sigma_raw_g{c}_w2'] = float(np.sqrt((wv ** 2 * g_raw ** 2).sum() / (wv ** 2).sum()))
    O['fom_gap'][f'sigma_e{c}_release_w2'] = float(np.sqrt((wv ** 2 * e_rel ** 2).sum() / (wv ** 2).sum()))
    O['fom_gap'][f'corr_g{c}_e{c}'] = float(np.corrcoef(g_raw, e_rel)[0, 1])
print('fom_gap', O['fom_gap'])
# each step's change in alpha, paired jackknife (both samples lose the same tile)
names = ['deliver', '+relcuts', '+overlap', '+w_des']
O['step_changes'] = {}
for a_, b_ in zip(names[:-1], names[1:]):
    for wk in ('alpha_unweighted', 'alpha_weighted'):
        A_, B_ = O['steps'][a_][wk], O['steps'][b_][wk]
        O['step_changes'][f'{a_} -> {b_} {wk}'] = [B_[0] - A_[0], jk(np.array(B_[2]) - np.array(A_[2]))]
Rl, Rv = REL['release'], O['steps']['+w_des']
for wk in ('alpha_unweighted', 'alpha_weighted'):
    O['step_changes'][f'+w_des vs release {wk} (unpaired)'] = [Rl[wk][0] - Rv[wk][0], None]
json.dump(O, open(sys.argv[3], 'w'), indent=1)
for k_, v in O['steps'].items():
    print('%-22s n %7d n_eff %.2f (unit %.2f) sig_e %.3f FoM %.1f+-%.1f alpha %+.3f+-%.3f (w %+.3f+-%.3f) R11 %.3f' % (
        k_, v['n'], v['n_eff'], v['n_eff_unit'], v['sigma_e_w'], *v['fom_shear'], *v['alpha_unweighted'][:2], *v['alpha_weighted'][:2], v['R11']))
r = O['release']
print('%-22s n %7d n_eff %.2f (unit %.2f) sig_e %.3f FoM %.1f+-%.1f alpha %+.3f+-%.3f (w %+.3f+-%.3f)' % ('RELEASE', r['n'], r['n_eff'],
      r['n_eff_unit'], r['sigma_e_w'], *r['fom_shear'], *r['alpha_unweighted'][:2], *r['alpha_weighted'][:2]))
print('match', O['match'])
for k_, v in O['step_changes'].items(): print('%-48s %+.4f +- %s' % (k_, v[0], '%.4f' % v[1] if v[1] is not None else '-'))
