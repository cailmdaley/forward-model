"""Gates G1-G5 of psf-fixed-definition on a region, for the released and stamp+A branches, as the ledger beside
the fiber prepare-and-run-the-100-deg fixes them (definitions, bins, decision rules, amendments).

  python gates.py REGION OUT.json [--g4rot 500] [--g5rot 20] [--skip g5]   (psffit venv: h5py, treecorr, astropy)

Writes OUT.json (every number with its error and verdict) and OUT.chips.npz (per exposure-CCD: PSFEx ACCEPTED and LOADED
for both branches, and the flag for chips that have a PSF only under sample A).
Blinding: galaxy xi+- is formed only inside G5 and only B-mode COSEBIs leave it; no E-mode or xi+ is written or printed.
"""
import argparse, glob, io, json, os, sys, tarfile, time
import numpy as np, h5py, treecorr
from scipy.spatial import cKDTree
from scipy.special import jv
from scipy.stats import chi2 as CHI2
from astropy.io import fits
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stages as S
from cosebis import LogCOSEBIs

ap = argparse.ArgumentParser()
ap.add_argument('region'); ap.add_argument('out')
ap.add_argument('--g4rot', type=int, default=500); ap.add_argument('--g5rot', type=int, default=20)
ap.add_argument('--skip', nargs='*', default=[])
ap.add_argument('--colours', default=None)
A = ap.parse_args()
R = A.region; REF, BR = 'released', ['released', 'stamp+A']
NT = int(os.environ.get('SLURM_CPUS_PER_TASK', 4)); NJK = 48
SH = ('NOSHEAR', '1P', '1M', '2P', '2M')
MASKS = ['MASK_1_Faint_star_halos', 'MASK_2_Bright_star_halos', 'MASK_4_Stars', 'MASK_8_Manual', 'MASK_64_r', 'MASK_1024_Maximask']
NEP = 12
WL = '/project/def-mjhudson/unions-wl'
INP = dict(dict(tiles=f'{WL}/tiles', exposures=f'{WL}/exposures'), **S.REGIONS[A.region].get('inputs', {}))
COLOURS = A.colours or f'/scratch/cmurray/psf_improved/sampleA/colours_{R}_gri.npz'
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)
def xyz(ra, dec):
    a, d = np.radians(ra), np.radians(dec); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
ONE = 2 * np.sin(np.radians(1 / 3600) / 2)

# ------------------------------------------------------------------ loading (as deliver.py, chunk-aware)
GC = ['NUMBER', 'XWIN_WORLD', 'YWIN_WORLD', 'FLAGS', 'NGMIX_MCAL_FLAGS', 'NGMIX_G1_PSF_ORIG_NOSHEAR', 'NGMIX_G2_PSF_ORIG_NOSHEAR',
      'NGMIX_T_PSF_ORIG_NOSHEAR', 'NGMIX_T_NOSHEAR', 'NGMIX_FLUX_NOSHEAR', 'NGMIX_FLUX_ERR_NOSHEAR', 'MAG_AUTO', 'NGMIX_IMAFLAGS_ISO',
      'NGMIX_N_EPOCH'] + [f'NGMIX_G{c}_{s}' for c in (1, 2) for s in SH] + [f'NGMIX_FLAGS_{s}' for s in SH]
EC = [f'EXP_ID_{k}' for k in range(1, NEP + 1)] + [f'CCD_{k}' for k in range(1, NEP + 1)]


def load_gal(prods, epochs):
    gs = {}
    for p in prods:
        f = h5py.File(glob.glob(p + '/final_cat_*.hdf5')[0], 'r'); g = f['patches'][list(f['patches'].keys())[0]]
        for t in g.keys(): assert t not in gs, t; gs[t] = g[t]
    tiles = sorted(gs)
    cols = GC + (EC if epochs else [])
    o = {k: np.concatenate([gs[t][k] for t in tiles]) for k in cols}
    o['MASK'] = np.concatenate([np.sum([gs[t][k] != 0 for k in MASKS], 0) for t in tiles])
    o['tile'] = np.concatenate([np.full(len(gs[t]), i) for i, t in enumerate(tiles)]); o['tiles'] = tiles
    return o


def load_star(prods):
    es = {}
    for p in prods:
        f = h5py.File(glob.glob(p + '/full_starcat_*.hdf5')[0], 'r')['exposures']
        for e in f.keys(): es.setdefault(e, f[e])
    d = np.concatenate([es[e][:] for e in sorted(es)])
    T, Tp = d['HSM_T_STAR'].astype(float), d['HSM_T_PSF'].astype(float)
    with np.errstate(all='ignore'): dT = (T - Tp) / T
    k = (d['HSM_FLAG_PSF'] == 0) & (d['HSM_FLAG_STAR'] == 0) & d['ACCEPTED'].astype(bool) & np.isfinite(dT) & (np.abs(dT) < 0.5)
    d, dT = d[k], dT[k]
    p1, p2 = d['HSM_G1_PSF'].astype(float), d['HSM_G2_PSF'].astype(float)
    return dict(ra=d['RA'].astype(float), dec=d['DEC'].astype(float), p1=p1, p2=p2,
                q1=d['HSM_G1_STAR'] - p1, q2=d['HSM_G2_STAR'] - p2, dT=dT, w1=d['HSM_G1_STAR'] * dT, w2=d['HSM_G2_STAR'] * dT,
                q41=(d['HSM_M4_1_STAR'] - d['HSM_M4_1_PSF']).astype(float), q42=(d['HSM_M4_2_STAR'] - d['HSM_M4_2_PSF']).astype(float),
                Tp=Tp[k], exp=d['EXP_ID'].astype(np.int64), ccd=d['CCD_NB'].astype(np.int64))


def selected(g, sel):
    c = dict(S.STAGES)['selection'][sel]
    with np.errstate(all='ignore'):
        m = (g['FLAGS'] == 0) & (g['MASK'] == 0) & (g['NGMIX_IMAFLAGS_ISO'] == 0) & (g['NGMIX_MCAL_FLAGS'] == 0)
        m &= g['NGMIX_FLUX_NOSHEAR'] / g['NGMIX_FLUX_ERR_NOSHEAR'] > c['snr']
        m &= g['NGMIX_T_NOSHEAR'] / g['NGMIX_T_PSF_ORIG_NOSHEAR'] > c['size']
        m &= (g['MAG_AUTO'] > 17.5) & (g['MAG_AUTO'] < 24.7)
        m &= np.isfinite(g['NGMIX_T_PSF_ORIG_NOSHEAR']) & (g['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0)
        for s in SH:
            m &= g['NGMIX_FLAGS_' + s] == 0
            for cc in (1, 2):
                x = g[f'NGMIX_G{cc}_{s}']; m &= np.isfinite(x) & (np.abs(x) < 1)
    return m


PROD = {b: tuple(S.chunk_products(R, b)) for b in BR}
log('products', {b: len(v) for b, v in PROD.items()})
G = {b: load_gal(PROD[b], b == REF) for b in BR}
for b in BR:
    assert G[b]['tiles'] == G[REF]['tiles'] and np.array_equal(G[b]['NUMBER'], G[REF]['NUMBER']), f'{b}: chunks differ from {REF}'
SEL = {b: selected(G[b], S.BRANCHES[b]['selection']) for b in BR}
ST = {b: load_star(PROD[b]) for b in BR}
g0 = G[REF]; ra, dec = g0['XWIN_WORLD'].astype(float), g0['YWIN_WORLD'].astype(float)
anysel = SEL[REF] | SEL['stamp+A']
kc = treecorr.Catalog(ra=ra[anysel], dec=dec[anysel], ra_units='deg', dec_units='deg', npatch=NJK, rng=np.random.default_rng(1))
CEN = kc.patch_centers
def cell_of(r, d):
    return treecorr.Catalog(ra=r, dec=d, ra_units='deg', dec_units='deg', patch_centers=CEN).patch
GCELL = np.full(len(ra), -1); GCELL[anysel] = kc.patch
for b in BR: ST[b]['cell'] = cell_of(ST[b]['ra'], ST[b]['dec'])
log('galaxies', {b: int(SEL[b].sum()) for b in BR}, 'reserve stars', {b: len(ST[b]['ra']) for b in BR})
out = dict(region=R, n_tiles=len(g0['tiles']), branches=BR, products={b: list(v) for b, v in PROD.items()},
           n_selected={b: int(SEL[b].sum()) for b in BR}, n_reserve={b: len(ST[b]['ra']) for b in BR}, njk=NJK, gates={})


def wmean_jk(x, w, cell):
    """weighted mean and delete-one-cell jackknife error"""
    Sx = np.bincount(cell, w * x, NJK); Sw = np.bincount(cell, w, NJK)
    full = Sx.sum() / Sw.sum(); jk = (Sx.sum() - Sx) / (Sw.sum() - Sw)
    return float(full), float(np.sqrt((NJK - 1) / NJK * np.sum((jk - jk.mean()) ** 2)))


def verdict_interval(vals, errs, thr):
    lo = [abs(v) - 1.96 * e for v, e in zip(vals, errs)]; hi = [abs(v) + 1.96 * e for v, e in zip(vals, errs)]
    if all(h < thr for h in hi): return 'pass'
    if any(l > thr for l in lo): return 'fail'
    return 'not resolved'


# ------------------------------------------------------------------ per exposure-CCD PSFEx counts and the sample-A flag
def fitted(prods):
    o = {}
    for t in [t for p in prods for t in glob.glob(p + '/exp/*/*/psf/*.tar')]:
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if not m.name.endswith('.psf'): continue
                e, c = (int(x) for x in m.name[:-4].split('-')[-2:])
                if (e, c) in o: continue
                h = fits.open(io.BytesIO(tf.extractfile(m).read()))[1].header
                o[(e, c)] = (int(h['ACCEPTED']), int(h['LOADED']))
    return o


NF = {b: fitted(PROD[b]) for b in BR}
keys = sorted(set(NF[REF]) | set(NF['stamp+A']))
acc = {b: np.array([NF[b].get(k, (0, 0))[0] for k in keys]) for b in BR}
lod = {b: np.array([NF[b].get(k, (0, 0))[1] for k in keys]) for b in BR}
has = {b: np.array([k in NF[b] and NF[b][k][0] > 0 for k in keys]) for b in BR}
flagA = has['stamp+A'] & ~has[REF]
# A chip has a PSF only under sample A if stamp+A galaxies have epochs on it and released galaxies never do (the build
# thread's 21 on g2c25; PSFEx writes a model for the chip in both branches, so ACCEPTED alone does not show it).
o_ = load_gal(PROD['stamp+A'], True); G['stamp+A'].update({c: o_[c] for c in EC}); del o_
def epochkeys(gb):
    k = np.concatenate([gb[f'EXP_ID_{i}'].astype(np.int64) * 100 + gb[f'CCD_{i}'].astype(np.int64)
                        for i in range(1, NEP + 1)])
    return np.unique(k[k > 0])
EKA = np.setdiff1d(epochkeys(G['stamp+A']), epochkeys(g0))
key100 = np.array([k[0] * 100 + k[1] for k in keys], np.int64)
np.savez(A.out.replace('.json', '.chips.npz'), exp=np.array([k[0] for k in keys]), ccd=np.array([k[1] for k in keys]),
         accepted_released=acc[REF], loaded_released=lod[REF], accepted_stampA=acc['stamp+A'], loaded_stampA=lod['stamp+A'],
         sampleA_only=np.isin(key100, EKA), sampleA_only_by_accepted=flagA)
gal_flag = np.zeros(len(ra), bool)                       # galaxies with any stamp+A epoch on such a chip
for k in range(1, NEP + 1):
    e, c = G['stamp+A'][f'EXP_ID_{k}'].astype(np.int64), G['stamp+A'][f'CCD_{k}'].astype(np.int64)
    gal_flag |= (e > 0) & np.isin(e * 100 + c, EKA)
out['chips'] = dict(n_exposure_ccds=len(keys), n_sampleA_only=int(len(EKA)), n_sampleA_only_by_accepted=int(flagA.sum()),
                    mean_accepted={b: float(acc[b][has[b]].mean()) for b in BR}, mean_loaded={b: float(lod[b][has[b]].mean()) for b in BR},
                    selected_galaxies_on_flagged_chips={b: int((SEL[b] & gal_flag).sum()) for b in BR})
log('chips', out['chips'])

# ------------------------------------------------------------------ colours (GAaP g-i from v2.0.0, matched within 1")
if os.path.exists(COLOURS):
    Cz = np.load(COLOURS); ct = cKDTree(xyz(Cz['RA'], Cz['DEC']))
    def gi_of(r, d):
        dd, ii = ct.query(xyz(r, d), distance_upper_bound=ONE); ok = np.isfinite(dd)
        x = np.full(len(r), np.nan); x[ok] = Cz['gi'][ii[ok]]; return x
    gal_gi = np.full(len(ra), np.nan); gal_gi[SEL[REF]] = gi_of(ra[SEL[REF]], dec[SEL[REF]])
    gg = gal_gi[SEL[REF] & np.isfinite(gal_gi)]
    GI_EDGES = np.quantile(gg, np.linspace(0, 1, 11)); FG = np.histogram(gg, GI_EDGES)[0] / len(gg)
    colour_note = f'{COLOURS}; {len(gg)} of {int(SEL[REF].sum())} selected galaxies have g-i'
else:
    gi_of = None; colour_note = f'missing: {COLOURS}'
log('colours', colour_note)


def star_weights(st):
    """(a) reweighted to the selected galaxies' g-i histogram (0 outside it or without colour); (b) all 1"""
    if gi_of is None: return None
    x = gi_of(st['ra'], st['dec']); b = np.digitize(x, GI_EDGES) - 1; ok = np.isfinite(x) & (b >= 0) & (b < 10)
    fs = np.bincount(b[ok], minlength=10) / ok.sum()
    w = np.zeros(len(x)); w[ok] = (FG / np.where(fs > 0, fs, np.inf))[b[ok]]
    return w


SEE = np.quantile(ST[REF]['Tp'], [0, 1 / 3, 2 / 3, 1]); SEE[0], SEE[-1] = -np.inf, np.inf

# ------------------------------------------------------------------ G1, G2
o1, o2 = {}, {}
for b in BR:
    st = ST[b]; sb = np.digitize(st['Tp'], SEE) - 1; wa = star_weights(st)
    r1, r2 = {}, {}
    for wn, w in (('stars_own_colours', np.ones(len(sb))), ('galaxy_gi', wa)):
        if w is None: r1[wn] = r2[wn] = 'missing: no colour file'; continue
        v = [wmean_jk(st['dT'][sb == i], w[sb == i], st['cell'][sb == i]) for i in range(3)]
        r1[wn] = dict(dT_over_T=[x[0] for x in v], err=[x[1] for x in v], all=wmean_jk(st['dT'], w, st['cell']),
                      verdict=verdict_interval([x[0] for x in v], [x[1] for x in v], 1e-3))
        e = {c: [wmean_jk(st[c][sb == i], w[sb == i], st['cell'][sb == i]) for i in range(3)] for c in ('q1', 'q2')}
        r2[wn] = dict(de1=[x[0] for x in e['q1']], de1_err=[x[1] for x in e['q1']], de2=[x[0] for x in e['q2']], de2_err=[x[1] for x in e['q2']],
                      verdict=verdict_interval([x[0] for x in e['q1'] + e['q2']], [x[1] for x in e['q1'] + e['q2']], 1e-4))
    # reserve stars through the galaxy fit (reported, not gating): ngmix T/T_PSF of the final_cat row at the star
    tr = cKDTree(xyz(ra, dec)); dd, ii = tr.query(xyz(st['ra'], st['dec']), distance_upper_bound=0.5 * ONE); ok = np.isfinite(dd)
    gb = G[b]; ii = ii[ok]
    with np.errstate(all='ignore'): rt = gb['NGMIX_T_NOSHEAR'][ii] / gb['NGMIX_T_PSF_ORIG_NOSHEAR'][ii]
    good = np.isfinite(rt) & (gb['NGMIX_FLAGS_NOSHEAR'][ii] == 0) & (np.abs(rt) < 1)
    sbf = sb[ok][good]; cf = st['cell'][ok][good]; rt = rt[good]
    r1['in_galaxy_fit'] = dict(T_over_TPSF=[wmean_jk(rt[sbf == i], np.ones((sbf == i).sum()), cf[sbf == i])[0] for i in range(3)],
                               err=[wmean_jk(rt[sbf == i], np.ones((sbf == i).sum()), cf[sbf == i])[1] for i in range(3)],
                               n=int(len(rt)), label='reported, not gating; responds ~0.85 to a model size change')
    o1[b], o2[b] = r1, r2
    log('G1', b, r1['stars_own_colours'] if isinstance(r1['stars_own_colours'], dict) else '', 'G2', r2['stars_own_colours'].get('verdict'))
# paired size residual on common reserve stars
def skey(st): return st['exp'] * 10 ** 12 + np.round(st['ra'] * 3600).astype(np.int64) % 10 ** 6 * 10 ** 6 + np.round(st['dec'] * 3600).astype(np.int64) % 10 ** 6
_, ia, ib = np.intersect1d(skey(ST['stamp+A']), skey(ST[REF]), return_indices=True)
d = ST['stamp+A']['dT'][ia] - ST[REF]['dT'][ib]
o1['paired_stampA_minus_released'] = dict(n=int(len(ia)), dT_over_T=wmean_jk(d, np.ones(len(d)), ST[REF]['cell'][ib]))
out['gates']['G1'] = dict(threshold=1e-3, seeing_edges_TPSF=SEE[1:3].tolist(), colours=colour_note, primary='HSM dT/T of reserve stars',
                          gating_weighting='both reported; Calum has not ruled (ledger)', **o1)
out['gates']['G2'] = dict(threshold=1e-4, gating_weighting='stars_own_colours', **o2)

# ------------------------------------------------------------------ G3: rho matrix, tau, GLS, xi_sys against sigma(xi+)
CFG = dict(min_sep=1., max_sep=250., nbins=20, sep_units='arcmin', bin_slop=0.1, var_method='jackknife', num_threads=NT)
FIELDS = [('p1', 'p2'), ('q1', 'q2'), ('w1', 'w2'), ('q41', 'q42')]


def gcat(r, d, g1, g2):
    return treecorr.Catalog(ra=r, dec=d, g1=g1, g2=g2, ra_units='deg', dec_units='deg', patch_centers=CEN)


def galaxy_e(b, m):
    gb = G[b]; g1, g2 = gb['NGMIX_G1_NOSHEAR'][m].astype(float), gb['NGMIX_G2_NOSHEAR'][m].astype(float)
    R1 = np.mean((gb['NGMIX_G1_1P'][m] - gb['NGMIX_G1_1M'][m]) / 0.02); R2 = np.mean((gb['NGMIX_G2_2P'][m] - gb['NGMIX_G2_2M'][m]) / 0.02)
    return g1 / R1, g2 / R2, float(R1), float(R2)


# sigma(xi+): v2.0.0 survey, non-tomographic, Gaussian; shape noise exact for unique pairs, CV and mixed from theory EE
A_SR = 5223 * (np.pi / 180) ** 2; NEFF = 7.3 * (180 * 60 / np.pi) ** 2; SIGE = 0.26
th_ = np.load('/project/6001537/cmurray/unions_shear_systematics/out/theory_v2.0.0.npz'); cl = th_['EE_00']; L = np.arange(cl.size)
ll = np.arange(2, 100001, dtype=float); s_ = np.polyfit(np.log(L[-300:]), np.log(cl[-300:]), 1)
C_ = np.where(ll < cl.size, np.interp(ll, L, cl), np.exp(np.polyval(s_, np.log(ll)))); N_ = SIGE ** 2 / NEFF
EDG = np.geomspace(1, 250, 21); TH = np.radians(np.sqrt(EDG[1:] * EDG[:-1]) / 60); DTH = np.radians(np.diff(EDG) / 60)
var_sn = 2 * SIGE ** 4 / (NEFF ** 2 * A_SR * np.pi * TH * DTH)
var_cv = np.array([np.sum(ll * jv(0, ll * t) ** 2 * (C_ ** 2 + 2 * C_ * N_)) for t in TH]) / (np.pi * A_SR)
SIG_XIP = np.sqrt(var_sn + var_cv)

if 'g3' not in A.skip:
    o3 = {}
    for b in BR:
        st = ST[b]; scs = []
        for f1, f2 in FIELDS: scs.append(gcat(st['ra'], st['dec'], st[f1] - st[f1].mean(), st[f2] - st[f2].mean()))   # centred
        m = SEL[b]; e1, e2, _, _ = galaxy_e(b, m); gc = gcat(ra[m], dec[m], e1, e2)
        pairs = [(i, j) for i in range(4) for j in range(i, 4)]
        rho = []
        for i, j in pairs:
            c = treecorr.GGCorrelation(**CFG); c.process(scs[i]) if i == j else c.process(scs[i], scs[j]); rho.append(c)
        tau = []
        for i in range(4):
            c = treecorr.GGCorrelation(**CFG); c.process(gc, scs[i]); tau.append(c)
        tvar = np.concatenate([t.varxip for t in tau])

        def chain(cs):
            Rm = np.zeros((4, 4, 20))
            for (i, j), c in zip(pairs, cs[:10]): Rm[i, j] = Rm[j, i] = c.xip
            t = np.concatenate([c.xip for c in cs[10:]])
            M = np.concatenate([Rm[i].T for i in range(4)])                # (80, 4): tau_i(theta) = sum_j c_j rho_ij(theta)
            W = 1 / tvar
            cf = np.linalg.solve(M.T @ (W[:, None] * M), M.T @ (W * t))
            xs = np.einsum('i,j,ijt->t', cf, cf, Rm)
            return np.concatenate([cf, xs])

        full = chain(rho + tau)
        cov = treecorr.estimate_multi_cov(rho + tau, 'jackknife', func=chain)
        err = np.sqrt(np.diag(cov))
        r = full[4:] / SIG_XIP; re_ = err[4:] / SIG_XIP
        o3[b] = dict(coeffs=dict(zip(['alpha(p)', 'beta(q)', 'eta(w)', 'gamma(q4)'], full[:4].tolist())), coeffs_err=err[:4].tolist(),
                     theta_arcmin=np.degrees(TH * 60).tolist(), xi_sys=full[4:].tolist(), xi_sys_err=err[4:].tolist(),
                     ratio_to_sigma_xip=r.tolist(), ratio_err=re_.tolist(), verdict=verdict_interval(r, re_, 0.1),
                     rho_diag_xip={f'{FIELDS[i][0][:-1]}x{FIELDS[j][0][:-1]}': c.xip.tolist() for (i, j), c in zip(pairs, rho)},
                     tau_xip=[c.xip.tolist() for c in tau], tau_err=[np.sqrt(c.varxip).tolist() for c in tau])
        log('G3', b, o3[b]['verdict'], 'max |ratio|', float(np.max(np.abs(r))))
    out['gates']['G3'] = dict(threshold=0.1, sigma_xip=SIG_XIP.tolist(),
                              sigma_def='v2.0.0 non-tomographic Gaussian: 5223 deg2, n_eff 7.3, sigma_e 0.26, theory EE_00', **o3)

# ------------------------------------------------------------------ G4: mean shear against PSF and position, rotations
if 'g4' not in A.skip:
    tw = {}
    for i, t in enumerate(g0['tiles']):
        tw[i] = WCS(fits.getheader(f"{INP['tiles']}/CFIS.{t}.r.fits"))
    exps = sorted(set(int(e) for k in range(1, NEP + 1) for e in np.unique(g0[f'EXP_ID_{k}'][anysel]) if e > 0))
    EXPS = np.array(exps, np.int64); PT = np.array([[float(h['RA_DEG']), float(h['DEC_DEG'])] for h in
                                                    (fits.getheader(f"{INP['exposures']}/{e}p.fits.fz", 0) for e in exps)])
    rng = np.random.default_rng(12)
    o4 = {}
    for b in BR:
        for excl in (False, True):
            m = SEL[b] & (~gal_flag if excl else True); idx = np.where(m)[0]; n = len(idx)
            e1, e2, R1, R2 = galaxy_e(b, m)
            tx, ty = np.zeros(n), np.zeros(n)
            for i, w in tw.items():
                s = g0['tile'][idx] == i
                if s.any(): tx[s], ty[s] = w.all_world2pix(ra[idx][s], dec[idx][s], 0)
            gb = G[b]
            per_gal = dict(psf_e1=gb['NGMIX_G1_PSF_ORIG_NOSHEAR'][idx].astype(float), psf_e2=gb['NGMIX_G2_PSF_ORIG_NOSHEAR'][idx].astype(float),
                           psf_T=gb['NGMIX_T_PSF_ORIG_NOSHEAR'][idx].astype(float), tile_x=tx, tile_y=ty)
            # epochs: (galaxy row, ccd, focal radius) with weight 1/N_epoch
            gi_, cc_, fr_ = [], [], []
            for k in range(1, NEP + 1):
                ek = g0[f'EXP_ID_{k}'][idx]; ok = ek > 0
                if not ok.any(): continue
                pr = PT[np.searchsorted(EXPS, ek[ok].astype(np.int64))]
                cosd = np.sum(xyz(ra[idx][ok], dec[idx][ok]) * xyz(pr[:, 0], pr[:, 1]), 1)
                gi_.append(np.where(ok)[0]); cc_.append(g0[f'CCD_{k}'][idx][ok]); fr_.append(np.degrees(np.arccos(np.clip(cosd, -1, 1))))
            gi_, cc_, fr_ = np.concatenate(gi_), np.concatenate(cc_), np.concatenate(fr_)
            wep = 1 / np.bincount(gi_, minlength=n)[gi_]
            tests = {}
            for name, x in per_gal.items():
                q = np.quantile(x, np.linspace(0, 1, 11)); tests[name] = (np.arange(n), np.clip(np.digitize(x, q[1:-1]), 0, 9), np.ones(n), 10)
            q = np.quantile(fr_, np.linspace(0, 1, 11))
            tests['focal_radius'] = (gi_, np.clip(np.digitize(fr_, q[1:-1]), 0, 9), wep, 10)
            tests['ccd'] = (gi_, cc_.astype(int), wep, 40)
            mu1, mu2 = e1.mean(), e2.mean()

            def stats(a1, a2):
                a1 = a1 - a1.mean(); a2 = a2 - a2.mean(); o = {}
                for nm, (rows, bins, w, nb) in tests.items():
                    W = np.bincount(bins, w, nb); W = np.where(W > 0, W, np.nan)
                    o[nm] = np.concatenate([np.bincount(bins, w * a1[rows], nb) / W, np.bincount(bins, w * a2[rows], nb) / W])
                return o

            dat = stats(e1, e2); rot = []
            for r_ in range(A.g4rot):
                ph = rng.uniform(0, np.pi, n); c2, s2 = np.cos(2 * ph), np.sin(2 * ph)
                rot.append(stats(e1 * c2 - e2 * s2, e1 * s2 + e2 * c2))
            # covariance of the bin means under random rotation, exact: each galaxy's component variance is
            # s_g = (e1^2 + e2^2)/2, the two components independent, and a galaxy's epochs share one rotation, so
            # C_ab = sum_g s_g M_ga M_gb / (W_a W_b) with M_ga the galaxy's summed weight in bin a. (A covariance
            # estimated from the same rotations it is judged against deflates their chi2: the g2c25 test hit p = 1/N.)
            from scipy import sparse
            sg = 0.5 * ((e1 - mu1) ** 2 + (e2 - mu2) ** 2)
            res = {}; jd = 0; jr = np.zeros(A.g4rot)
            for nm, (rows, bins, w, nb) in tests.items():
                X = np.array([r_[nm] for r_ in rot]); ok = np.all(np.isfinite(X), 0) & np.isfinite(dat[nm])
                M = sparse.coo_matrix((w, (rows, bins)), shape=(n, nb)).tocsr(); W = np.asarray(M.sum(0)).ravel()
                Cb = (M.T @ sparse.diags(sg) @ M).toarray() / np.outer(W, W)
                Ci = np.linalg.pinv(np.kron(np.eye(2), Cb)[np.ix_(ok, ok)])
                cd = float(dat[nm][ok] @ Ci @ dat[nm][ok]); cr = np.einsum('ri,ij,rj->r', X[:, ok], Ci, X[:, ok])
                res[nm] = dict(chi2=cd, ndata=int(ok.sum()), p=float((1 + np.sum(cr >= cd)) / (1 + A.g4rot))); jd += cd; jr += cr
            pj = float((1 + np.sum(jr >= jd)) / (1 + A.g4rot))
            al = lambda x1, x2: float((np.sum((e1 - mu1) * (x1 - x1.mean())) + np.sum((e2 - mu2) * (x2 - x2.mean()))) /
                                      (np.sum((x1 - x1.mean()) ** 2) + np.sum((x2 - x2.mean()) ** 2)))
            cell = GCELL[idx]
            a_full = al(per_gal['psf_e1'], per_gal['psf_e2'])
            a_jk = []
            for kk in range(NJK):
                s = cell != kk; x1, x2 = per_gal['psf_e1'][s], per_gal['psf_e2'][s]; y1, y2 = e1[s] - e1[s].mean(), e2[s] - e2[s].mean()
                a_jk.append((np.sum(y1 * (x1 - x1.mean())) + np.sum(y2 * (x2 - x2.mean()))) / (np.sum((x1 - x1.mean()) ** 2) + np.sum((x2 - x2.mean()) ** 2)))
            a_jk = np.array(a_jk)
            o4[f'{b}{" excl. sample-A-only chips" if excl else ""}'] = dict(
                n=n, R11=R1, R22=R2, mean_shear=[float(mu1), float(mu2)], tests=res, joint_chi2=float(jd), joint_p=pj,
                verdict='pass' if pj > 0.01 else 'fail', alpha=a_full, alpha_err=float(np.sqrt((NJK - 1) / NJK * np.sum((a_jk - a_jk.mean()) ** 2))))
            log('G4', b, 'excl' if excl else '', 'joint p', pj, 'alpha', a_full)
    out['gates']['G4'] = dict(rotations=A.g4rot, centred='bin means after subtracting the region mean shear (ledger)', **o4)

# ------------------------------------------------------------------ G5: COSEBIs B_n (blind: only B leaves this block)
if 'g5' not in A.skip:
    am = np.radians(1 / 60); K = LogCOSEBIs(1 * am, 250 * am, 6)
    C5 = dict(min_sep=1., max_sep=250., nbins=1000, sep_units='arcmin', bin_slop=1.0, var_method='shot', num_threads=NT)
    rng = np.random.default_rng(55); o5 = {}
    for b in BR:
        m = SEL[b]; e1, e2, _, _ = galaxy_e(b, m)
        def bmodes(a1, a2):
            gg = treecorr.GGCorrelation(**C5); gg.process(treecorr.Catalog(ra=ra[m], dec=dec[m], g1=a1, g2=a2, ra_units='deg', dec_units='deg'))
            th = np.radians(gg.rnom / 60); dth = np.radians((gg.right_edges - gg.left_edges) / 60)
            op, om = K.operator(th, dth)
            Bn = op @ gg.xip - om @ gg.xim
            cB = op @ np.diag(gg.varxip) @ op.T + om @ np.diag(gg.varxim) @ om.T
            del gg
            return Bn, cB
        Bn, cB = bmodes(e1, e2)
        Br = []
        for r_ in range(A.g5rot):
            ph = rng.uniform(0, np.pi, len(e1)); c2, s2 = np.cos(2 * ph), np.sin(2 * ph)
            Br.append(bmodes(e1 * c2 - e2 * s2, e1 * s2 + e2 * c2)[0])
        Br = np.array(Br); ratio = float(np.mean(Br.var(0, ddof=1) / np.diag(cB))) if A.g5rot > 1 else None
        scale = ratio if (ratio is not None and not (0.7 <= ratio <= 1.4)) else 1.0
        cBu = cB * scale; c2_ = float(Bn @ np.linalg.solve(cBu, Bn)); p = float(CHI2.sf(c2_, 6))
        o5[b] = dict(B_n=Bn.tolist(), B_err=np.sqrt(np.diag(cBu)).tolist(), chi2=c2_, dof=6, p=p, verdict='pass' if p > 0.01 else 'fail',
                     rotation_var_over_analytic=ratio, covariance_rescaled_by=scale, n_rotations=A.g5rot)
        log('G5', b, 'chi2', c2_, 'p', p, 'rot/analytic', ratio)
    out['gates']['G5'] = dict(statistic='log-COSEBIs B_1..B_6, 1-250 arcmin, shape-noise covariance (ledger amendment)', **o5)

json.dump(out, open(A.out, 'w'), indent=1)
log('wrote', A.out)
