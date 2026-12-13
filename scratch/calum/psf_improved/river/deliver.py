"""The mouth: the same numbers for every branch on one region, paired against a reference branch.

  python deliver.py REGION REF BRANCH [BRANCH ...]   -> ../out/mouth/<REGION>.json   (psffix env: h5py, treecorr)

Each branch's campaign products are read from its cache entry (stages.key), never from another branch's. Galaxies are
matched across branches by (tile, NUMBER); paired differences use the same galaxies, so shape noise cancels. Errors:
delete-one jackknife over NJK k-means sky cells shared by every branch, galaxies and stars alike.

Delivered, with a label on every number (real/simulated, measured/projected):
 stars (the branch's own validation star catalogue; HSM moments)
   rho0..rho5 and the fourth-moment rho4q4 = <q4 q4>, 1-120 arcmin; mean dT/T; per-exposure offset (coherent part
   of the exposure-mean q, noise removed); validation (reserve) stars only, as the catalogue holds
 galaxies (metacal, the branch's selection and calibration)
   n, n_eff (unit and inverse-variance weights), shape noise, R11 R22, mean shear;
   one-point leakage alpha on the branch's own PSF e and on the reference's, by seeing third, by galaxy-size half;
   tau0 <e p*>, tau2 <e q*>, tau5 <e w*> with the branch's stars; projected delta xi+ from (alpha, beta, eta) fitted to
   the taus (Gatti et al. 2021 form); PSF size at galaxies and, paired with the reference, dT_P/T_P and the m it implies,
   Delta m_PSF = <(dT_P/T_P) T_P/T_gal> (projected: the PSF-size term of m, as psf_lead/terms)
 twin: not yet (no simulated twin of this region) -- reported as missing, not skipped silently.
"""
import sys, os, json, glob
import numpy as np, h5py, treecorr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stages as S

REGION, REF = sys.argv[1], sys.argv[2]
BR = [REF] + [b for b in sys.argv[3:] if b != REF]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'mouth', os.environ.get('OUTNAME', REGION) + '.json')
NJK = 48; NT = int(os.environ.get('NT', 8))
SH = ('NOSHEAR', '1P', '1M', '2P', '2M')
MASKS = ['MASK_1_Faint_star_halos', 'MASK_2_Bright_star_halos', 'MASK_4_Stars', 'MASK_8_Manual', 'MASK_64_r', 'MASK_1024_Maximask']
SIG_E = 0.34          # per-component intrinsic shape noise for inverse-variance weights


def products(b):
    """(tuple of products directories, manifest): one directory, or every finished chunk of a chunked region"""
    k, _ = S.key(REGION, b, 'campaign'); d = f'{S.CACHE}/campaign/{k}'
    m = json.load(open(f'{d}/manifest.json')); assert m['branch'] in BR and m['choices'] == S.key(REGION, b, 'campaign')[1]
    return tuple(S.chunk_products(REGION, b)), m


def load_gal(prods):
    gs = {}                                             # tile -> its group; a chunked region's tiles are disjoint by chunk
    for prod in prods:
        f = h5py.File(glob.glob(prod + '/final_cat_*.hdf5')[0], 'r'); g = f['patches'][list(f['patches'].keys())[0]]
        for t in g.keys():
            assert t not in gs, t
            gs[t] = g[t]
    tiles = sorted(gs); g = gs
    cols = ['NUMBER', 'XWIN_WORLD', 'YWIN_WORLD', 'FLAGS', 'NGMIX_MCAL_FLAGS', 'NGMIX_G1_PSF_ORIG_NOSHEAR', 'NGMIX_G2_PSF_ORIG_NOSHEAR',
            'NGMIX_T_PSF_ORIG_NOSHEAR', 'NGMIX_T_NOSHEAR', 'NGMIX_FLUX_NOSHEAR', 'NGMIX_FLUX_ERR_NOSHEAR', 'MAG_AUTO', 'NGMIX_IMAFLAGS_ISO',
            'NGMIX_G1_ERR_NOSHEAR', 'NGMIX_N_EPOCH'] + [f'NGMIX_G{c}_{s}' for c in (1, 2) for s in SH] + [f'NGMIX_FLAGS_{s}' for s in SH] \
        + [f'NGMIX_{q}_{s}' for q in ('T', 'FLUX', 'FLUX_ERR') for s in SH[1:]]
    o = {k: np.concatenate([g[t][k] for t in tiles]) for k in cols}
    o['MASK'] = np.concatenate([np.sum([g[t][k] != 0 for k in MASKS], 0) for t in tiles])
    o['tile'] = np.concatenate([np.full(len(g[t]), i) for i, t in enumerate(tiles)])
    o['tiles'] = tiles
    return o


def load_star(prods):
    es = {}                                             # adjacent chunks share exposures: each exposure once, from its first chunk
    for prod in prods:
        f = h5py.File(glob.glob(prod + '/full_starcat_*.hdf5')[0], 'r')['exposures']
        for e in f.keys(): es.setdefault(e, f[e])
    d = np.concatenate([es[e][:] for e in sorted(es)])
    d = d[(d['HSM_FLAG_PSF'] == 0) & (d['HSM_FLAG_STAR'] == 0)]
    T, Tp = d['HSM_T_STAR'].astype(float), d['HSM_T_PSF'].astype(float)
    dT = (T - Tp) / T
    p1, p2 = d['HSM_G1_PSF'].astype(float), d['HSM_G2_PSF'].astype(float)
    return dict(ra=d['RA'], dec=d['DEC'], p1=p1, p2=p2, q1=d['HSM_G1_STAR'] - p1, q2=d['HSM_G2_STAR'] - p2, dT=dT,
                w1=d['HSM_G1_STAR'] * dT, w2=d['HSM_G2_STAR'] * dT,
                q41=(d['HSM_M4_1_STAR'] - d['HSM_M4_1_PSF']).astype(float), q42=(d['HSM_M4_2_STAR'] - d['HSM_M4_2_PSF']).astype(float),
                exp=d['EXP_ID'], acc=d['ACCEPTED'].astype(bool))


# ------------------------------------------------------------------ galaxies, matched across branches
PROD = {b: products(b) for b in BR}
camp = {}
for b in BR:
    p = PROD[b][0]
    if p not in camp: camp[p] = load_gal(p)
G = {b: camp[PROD[b][0]] for b in BR}
g0 = G[REF]


def detection(b): return S.BRANCHES[b].get('detection', S.DEFAULTS['detection'])


def align(gb, ga, tol_arcsec=0.2):
    """gb's rows put on ga's rows by mutual nearest neighbour within tol per tile; ga rows with no partner get FLAGS 999
    (never selected). Returns the aligned dict and, for gb, a mask of its rows that have a partner."""
    from scipy.spatial import cKDTree
    n = len(ga['NUMBER']); ib = np.full(n, -1); hit = np.zeros(len(gb['NUMBER']), bool)
    for t in np.unique(ga['tile']):
        ia_t = np.flatnonzero(ga['tile'] == t); ib_t = np.flatnonzero(gb['tile'] == t)
        if not len(ib_t): continue
        c = np.cos(np.radians(np.median(ga['YWIN_WORLD'][ia_t])))
        xa = np.c_[ga['XWIN_WORLD'][ia_t] * c, ga['YWIN_WORLD'][ia_t]] * 3600; xb = np.c_[gb['XWIN_WORLD'][ib_t] * c, gb['YWIN_WORLD'][ib_t]] * 3600
        da, ja = cKDTree(xb).query(xa); db, jb = cKDTree(xa).query(xb)
        ok = (da < tol_arcsec) & (jb[ja] == np.arange(len(ia_t)))
        ib[ia_t[ok]] = ib_t[ja[ok]]; hit[ib_t[ja[ok]]] = True
    out = {}
    for k, v in gb.items():
        if isinstance(v, np.ndarray) and len(v) == len(gb['NUMBER']):
            fill = np.nan if v.dtype.kind == 'f' else (0 if v.dtype.kind == 'b' else -1)
            o = np.full(n, fill, dtype=v.dtype if v.dtype.kind != 'f' else float); o[ib >= 0] = v[ib[ib >= 0]]; out[k] = o
        else:
            out[k] = v
    out['FLAGS'] = np.where(ib >= 0, out['FLAGS'], 999); out['tile'] = ga['tile']; out['NUMBER'] = ga['NUMBER']
    return out, hit


# a branch with another tile detection has another object list: pair it to the reference by position, and keep its own
# catalogue for numbers on its own full selection (OWN), since objects only it detects drop out of the paired view
OWN = {}
for b in BR:
    if G[b]['tiles'] == g0['tiles'] and len(G[b]['NUMBER']) == len(g0['NUMBER']) and np.array_equal(G[b]['NUMBER'], g0['NUMBER']) \
            and np.array_equal(G[b]['tile'], g0['tile']):
        continue
    assert detection(b) != detection(REF), (b, 'object lists differ without a detection change')
    OWN[b] = G[b]; G[b], OWN_HIT = align(G[b], g0); OWN[b]['_paired'] = OWN_HIT


def selected(g, sel, t='NOSHEAR'):
    """the cuts, with S/N and size measured on sheared type t (t != NOSHEAR gives the metacal selection response)"""
    c = dict(S.STAGES)['selection'][sel]
    with np.errstate(all='ignore'):
        m = (g['FLAGS'] == 0) & (g['MASK'] == 0) & (g['NGMIX_IMAFLAGS_ISO'] == 0) & (g['NGMIX_MCAL_FLAGS'] == 0)
        m &= g[f'NGMIX_FLUX_{t}'] / g[f'NGMIX_FLUX_ERR_{t}'] > c['snr']
        m &= g[f'NGMIX_T_{t}'] / g['NGMIX_T_PSF_ORIG_NOSHEAR'] > c['size']
        m &= (g['MAG_AUTO'] > 17.5) & (g['MAG_AUTO'] < 24.7)
        m &= np.isfinite(g['NGMIX_T_PSF_ORIG_NOSHEAR']) & (g['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0)
        for s in SH:
            m &= g['NGMIX_FLAGS_' + s] == 0
            for cc in (1, 2):
                x = g[f'NGMIX_G{cc}_{s}']; m &= np.isfinite(x) & (np.abs(x) < 1)
    return m


SEL = {b: selected(G[b], S.BRANCHES[b]['selection']) for b in BR}
# paired comparisons use galaxies fitted on the same number of epochs in both branches: a branch whose star sample lets
# PSFEx pass on CCDs the reference rejected (stamp+A: 21 exposure-CCDs) adds epochs, so those galaxies' PSFs differ by
# construction, not by modelling. Their count is reported.
SAME = {b: G[b]['NGMIX_N_EPOCH'] == G[REF]['NGMIX_N_EPOCH'] for b in BR}
anysel = np.zeros_like(SEL[REF])
for b in BR: anysel |= SEL[b]
ra, dec = g0['XWIN_WORLD'], g0['YWIN_WORLD']
kc = treecorr.Catalog(ra=ra[anysel], dec=dec[anysel], ra_units='deg', dec_units='deg', npatch=NJK, rng=np.random.default_rng(1))
CEN = kc.patch_centers
cell = np.full(len(ra), -1); cell[anysel] = kc.patch


def jk(fn, idx):
    """fn(index array) -> vector, with its delete-one-cell jackknife error."""
    c = cell[idx]; full = np.atleast_1d(fn(idx)).astype(float)
    reps = np.array([np.atleast_1d(fn(idx[c != k])) for k in range(NJK)], float)
    return full, np.sqrt((NJK - 1) / NJK * np.sum((reps - reps.mean(0)) ** 2, 0))


def G_of(b):
    g = G[b]
    return dict(g1=g['NGMIX_G1_NOSHEAR'], g2=g['NGMIX_G2_NOSHEAR'], r1=(g['NGMIX_G1_1P'] - g['NGMIX_G1_1M']) / 0.02,
                r2=(g['NGMIX_G2_2P'] - g['NGMIX_G2_2M']) / 0.02, p1=g['NGMIX_G1_PSF_ORIG_NOSHEAR'], p2=g['NGMIX_G2_PSF_ORIG_NOSHEAR'],
                Tp=g['NGMIX_T_PSF_ORIG_NOSHEAR'].astype(float), T=g['NGMIX_T_NOSHEAR'].astype(float),
                sg=g['NGMIX_G1_ERR_NOSHEAR'].astype(float))


V = {b: G_of(b) for b in BR}
area_deg2 = 0.25 * len(g0['tiles'])          # nominal tile area; the unmasked fraction is NOT applied (ratios are exact)

MAG_EDGES = [17.5, 21., 22., 22.75, 23.5, 24.7]
GAL_NAMES = ['alpha', 'alpha_refpsf', 'mean_e1', 'mean_e2', 'R11', 'R22', 'sigma_e', 'med_Tpsf', 'mean_Tpsf']


def gal_stats(b):
    s = V[b]; r = V[REF]
    def fn(i):
        R1, R2 = s['r1'][i].mean(), s['r2'][i].mean(); e1, e2 = s['g1'][i] / R1, s['g2'][i] / R2
        def al(x1, x2):
            x1 = x1[i] - x1[i].mean(); x2 = x2[i] - x2[i].mean()
            return (np.sum(e1 * x1) + np.sum(e2 * x2)) / (np.sum(x1 ** 2) + np.sum(x2 ** 2))
        return [al(s['p1'], s['p2']), al(r['p1'], r['p2']), e1.mean(), e2.mean(), R1, R2,
                np.sqrt(0.5 * (e1.var() + e2.var())), np.median(s['Tp'][i]), s['Tp'][i].mean()]
    return fn


def paired_psf(b):
    s, r = V[b], V[REF]
    def fn(i):
        d = s['Tp'][i] / r['Tp'][i] - 1
        return [d.mean(), np.mean(d * r['Tp'][i] / r['T'][i])]
    return fn


def sel_parent(b):
    """The branch in BR with b's campaign and the v2 selection, if b differs from it only in the cuts."""
    if S.BRANCHES[b]['selection'] == 'v2': return None
    for p in BR:
        if PROD[p][0] == PROD[b][0] and S.BRANCHES[p]['selection'] == 'v2': return p
    raise SystemExit(f'{b}: list its v2-selection parent branch too, so its cuts can be judged against it')


out = dict(region=REGION, region_what=S.REGIONS[REGION]['what'], reference=REF, njk=NJK,
           branches={b: dict(choices=S.BRANCHES[b], manifest=PROD[b][1]) for b in BR},
           labels=dict(stars='real, measured (validation stars of each branch)', galaxies='real, measured (re-measured shapes)',
                       delta_m_PSF='real, projected (PSF-size term only)', delta_xip='real, projected from fitted tau',
                       twin='missing: no simulated twin of this region yet'),
           galaxies={}, stars={})
fw_ref = 2.3548 * np.sqrt(V[REF]['Tp'] / 2)
for b in BR:
    m = SEL[b]; idx = np.flatnonzero(m); s = V[b]; par = sel_parent(b)
    w = 1 / (SIG_E ** 2 + s['sg'] ** 2)
    o = dict(n=int(m.sum()), n_per_arcmin2_nominal=float(m.sum() / (area_deg2 * 3600)),
             n_eff_ivar_per_arcmin2_nominal=float(w[m].sum() ** 2 / (w[m] ** 2).sum() / (area_deg2 * 3600)))
    x, e = jk(gal_stats(b), idx); o.update({k: [float(x[j]), float(e[j])] for j, k in enumerate(GAL_NAMES)})
    # selection response on the whole selection; alpha scales as 1/R, so alpha_with_RS rescales the R_gamma-only alpha
    # (by-bin alphas below stay R_gamma-only: R_S is 8% overall, ~16% at r 24-24.5 on g2c25)
    gb = G[b]; sel_b = S.BRANCHES[b]['selection']
    RS = [float((gb[f'NGMIX_G{c}_NOSHEAR'][selected(gb, sel_b, f'{c}P')].mean() - gb[f'NGMIX_G{c}_NOSHEAR'][selected(gb, sel_b, f'{c}M')].mean()) / 0.02)
          for c in (1, 2)]
    Rg = 0.5 * (o['R11'][0] + o['R22'][0]); o['R_S'] = RS
    o['alpha_with_RS'] = [o['alpha'][0] * Rg / (Rg + 0.5 * sum(RS)), o['alpha'][1] * Rg / (Rg + 0.5 * sum(RS))]
    # by seeing third (the reference's PSF FWHM, so bins hold the same galaxies) and by galaxy size half
    qs = np.quantile(fw_ref[m], [1 / 3, 2 / 3]); o['by_seeing'] = {}
    for j, (lo, hi) in enumerate([(0, qs[0]), (qs[0], qs[1]), (qs[1], 9)]):
        ii = np.flatnonzero(m & (fw_ref >= lo) & (fw_ref < hi)); x, e = jk(gal_stats(b), ii)
        o['by_seeing'][f'fwhm_{lo:.2f}-{min(hi, 9):.2f}'] = dict(n=len(ii), alpha=[float(x[0]), float(e[0])])
    with np.errstate(all='ignore'): rs = s['T'] / s['Tp']
    med = np.median(rs[m]); o['by_size'] = {}
    for nm, mm in (('small', rs < med), ('large', rs >= med)):
        ii = np.flatnonzero(m & mm); x, e = jk(gal_stats(b), ii)
        o['by_size'][nm] = dict(n=len(ii), alpha=[float(x[0]), float(e[0])], med_T_over_Tpsf=float(np.median(rs[ii])))
    # by galaxy magnitude (fixed edges, so branches compare): if faint objects carry a size excess that the faintest
    # stars only begin to show, it appears here as leakage or as a PSF-size lever growing with magnitude.
    # Tp_over_T is the lever: delta_m_PSF = +(dTp/Tp) * <Tp/T> (a smaller PSF model makes galaxies look larger: m < 0).
    mg = G[b]['MAG_AUTO']; o['by_mag'] = {}
    for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:]):
        ii = np.flatnonzero(m & (mg >= lo) & (mg < hi))
        if len(ii) < 200: continue
        x, e = jk(gal_stats(b), ii)
        with np.errstate(all='ignore'): lev = float(np.mean(s['Tp'][ii] / s['T'][ii]))
        c = dict(n=len(ii), alpha=[float(x[0]), float(e[0])], mean_Tpsf=[float(x[8]), float(e[8])], Tp_over_T=lev)
        if b != REF and par is None:
            jj = np.flatnonzero(SEL[b] & SEL[REF] & SAME[b] & (mg >= lo) & (mg < hi)); xp, ep = jk(paired_psf(b), jj)
            c['vs_ref'] = dict(n=len(jj), dTp_over_Tp=[float(xp[0]), float(ep[0])], delta_m_PSF=[float(xp[1]), float(ep[1])])
        o['by_mag'][f'r{lo:g}-{hi:g}'] = c
    o['by_colour'] = 'missing: no colour file (COLOURS) for this region'
    if par is not None:
        # a selection estuary: same campaign as `par`, only the cuts differ. Same galaxies cannot be paired (the
        # intersection is the parent's own sample), so difference the two selections' statistics on their union,
        # jackknifed together so the shared galaxies cancel.
        un = np.flatnonzero(SEL[b] | SEL[par]); fa, fr = gal_stats(b), gal_stats(par)
        x, e = jk(lambda i: np.array(fa(i[SEL[b][i]])) - np.array(fr(i[SEL[par][i]])), un)
        o['vs_selection_parent'] = dict(parent=par, n_added=int((SEL[b] & ~SEL[par]).sum()), n_dropped=int((SEL[par] & ~SEL[b]).sum()),
                                        **{'d_' + k: [float(x[j]), float(e[j])] for j, k in enumerate(GAL_NAMES)})
    elif b != REF:
        both = np.flatnonzero(SEL[b] & SEL[REF] & SAME[b])
        x, e = jk(paired_psf(b), both)
        o['paired_vs_ref'] = dict(n=len(both), n_selected_epochs_differ=int((SEL[b] & SEL[REF] & ~SAME[b]).sum()), dTp_over_Tp=[float(x[0]), float(e[0])], delta_m_PSF=[float(x[1]), float(e[1])])
        fa, fr = gal_stats(b), gal_stats(REF)
        x, e = jk(lambda i: np.array(fa(i)) - np.array(fr(i)), both)
        o['paired_vs_ref'].update({'d_' + k: [float(x[j]), float(e[j])] for j, k in enumerate(GAL_NAMES)})
    out['galaxies'][b] = o
    print(b, 'galaxies', o['n'], 'alpha %.4f +- %.4f' % tuple(o['alpha']), flush=True)

# ------------------------------------------------------------------ stars, and galaxy x star
KW = dict(min_sep=1., max_sep=120., nbins=8, sep_units='arcmin', bin_slop=0.1, var_method='jackknife', num_threads=NT)


def xi(c1, c2=None):
    gg = treecorr.GGCorrelation(**KW); gg.process(c1, c2); return gg


def pk(gg):
    n = len(gg.xip)
    return dict(theta=gg.meanr.tolist(), xip=gg.xip.tolist(), err=np.sqrt(gg.varxip).tolist()), gg


def scat(st, a1, a2, k):
    return treecorr.Catalog(ra=st['ra'][k], dec=st['dec'][k], g1=a1[k], g2=a2[k], ra_units='deg', dec_units='deg', patch_centers=CEN)


starcache = {}
for b in BR:
    p = PROD[b][0]
    if p not in starcache: starcache[p] = load_star(p)
    st = starcache[p]; so = {}
    # the validation star catalogue holds only reserve stars (ACCEPTED flags the CCD's PSF model, not the star)
    for nm, k in (('reserve', st['acc']),):
        k = k & np.isfinite(st['dT']) & (np.abs(st['dT']) < 0.5)
        e = {}
        cat = {f: scat(st, st[f + '1'] - (st[f + '1'][k].mean() if f == 'p' else 0), st[f + '2'] - (st[f + '2'][k].mean() if f == 'p' else 0), k)
               for f in ('p', 'q', 'w', 'q4')}
        rr = {}
        for nme, (a, c) in dict(rho0=('p', 'p'), rho1=('q', 'q'), rho2=('p', 'q'), rho3=('w', 'w'), rho4=('q', 'w'), rho5=('p', 'w'),
                                rho4q4=('q4', 'q4')).items():
            rr[nme] = pk(xi(cat[a]) if a == c else xi(cat[a], cat[c]))
        # per-exposure offset: coherent part of the exposure-mean q, noise removed, star-weighted
        ex = np.unique(st['exp'][k], return_inverse=True)[1]; n_e = np.bincount(ex).astype(float); num = 0.
        for f in ('q1', 'q2'):
            s1 = np.bincount(ex, st[f][k]); s2 = np.bincount(ex, st[f][k] ** 2); num += ((s1 ** 2 - s2) / np.maximum(n_e - 1, 1)).sum()
        so[nm] = dict(n=int(k.sum()), mean_dT=float(st['dT'][k].mean()), mean_dT_err=float(st['dT'][k].std() / np.sqrt(k.sum())),
                      exp_offset_var=float(num / n_e.sum()), rho={kk: v[0] for kk, v in rr.items()})
        if nm == 'reserve': RR = rr; CATS = cat
    if b == REF: STREF = (st, k)
    else:
        # paired rho1 and rho4q4 against the reference on the reserve stars both catalogues hold (same exposure, within
        # 0.5 arcsec), jackknifed together so the shared star noise cancels
        sr, kr = STREF; ia = np.flatnonzero(k); ib = np.flatnonzero(kr)
        key = lambda d, i: np.char.add(np.asarray(d['exp'][i]).astype(str), np.char.add('_', np.char.add(np.round(d['ra'][i] * 7200).astype(np.int64).astype(str),
                                       np.char.add('_', np.round(d['dec'][i] * 7200).astype(np.int64).astype(str)))))
        _, ja, jb = np.intersect1d(key(st, ia), key(sr, ib), return_indices=True); ia, ib = ia[ja], ib[jb]
        pr = {}
        for nme, f in (('rho1', 'q'), ('rho4q4', 'q4')):
            ca = treecorr.Catalog(ra=st['ra'][ia], dec=st['dec'][ia], g1=st[f + '1'][ia], g2=st[f + '2'][ia], ra_units='deg', dec_units='deg', patch_centers=CEN)
            cb = treecorr.Catalog(ra=sr['ra'][ib], dec=sr['dec'][ib], g1=sr[f + '1'][ib], g2=sr[f + '2'][ib], ra_units='deg', dec_units='deg', patch_centers=CEN)
            ga, gb = xi(ca), xi(cb)
            cvd = treecorr.estimate_multi_cov([ga, gb], 'jackknife', func=lambda c: c[0].xip - c[1].xip)
            pr[nme] = dict(theta=ga.meanr.tolist(), diff=(ga.xip - gb.xip).tolist(), err=np.sqrt(np.diag(cvd)).tolist(), branch=ga.xip.tolist(), ref=gb.xip.tolist())
        so['paired_vs_ref'] = dict(n_common=int(len(ia)), **pr)
        print(b, 'paired rho1 diff (1e-6)', np.round(1e6 * np.array(pr['rho1']['diff'][:4]), 2), '+-', np.round(1e6 * np.array(pr['rho1']['err'][:4]), 2), flush=True)
    out['stars'][b] = so
    # galaxy x star: tau0, tau2, tau5 with the branch's reserve stars; fit (alpha, beta, eta) and project delta xi+
    gs = V[b]; m = SEL[b]; R1, R2 = gs['r1'][m].mean(), gs['r2'][m].mean()
    gc = treecorr.Catalog(ra=ra[m], dec=dec[m], g1=gs['g1'][m] / R1, g2=gs['g2'][m] / R2, ra_units='deg', dec_units='deg', patch_centers=CEN)
    tau = {t: xi(gc, CATS[f]) for t, f in (('tau0', 'p'), ('tau2', 'q'), ('tau5', 'w'))}
    # tau0 = a rho0 + b rho2 + h rho5; tau2 = a rho2 + b rho1 + h rho4; tau5 = a rho5 + b rho4 + h rho3
    r = {k: RR[k][1].xip for k in RR}
    Y = np.concatenate([tau['tau0'].xip, tau['tau2'].xip, tau['tau5'].xip])
    X = np.array([np.concatenate([r['rho0'], r['rho2'], r['rho5']]), np.concatenate([r['rho2'], r['rho1'], r['rho4']]),
                  np.concatenate([r['rho5'], r['rho4'], r['rho3']])]).T
    Cv = treecorr.estimate_multi_cov([tau['tau0'], tau['tau2'], tau['tau5']], 'jackknife', func=lambda c: np.concatenate([x.xip for x in c]))
    Ci = np.linalg.pinv(Cv); F = X.T @ Ci @ X; par = np.linalg.solve(F, X.T @ Ci @ Y); pc = np.linalg.inv(F)
    a_, b_, h_ = par
    dxi = (a_ ** 2 * r['rho0'] + b_ ** 2 * r['rho1'] + h_ ** 2 * r['rho3'] + 2 * a_ * b_ * r['rho2'] + 2 * a_ * h_ * r['rho5'] + 2 * b_ * h_ * r['rho4'])
    # the same fit below 10 arcmin only (where galaxy x (star - model) is detected on v2.0.0), with its covariance, for
    # added xi+ against the expected signal (river/taurho_added.py)
    th8 = RR['rho0'][1].meanr; sm = np.tile(th8 < 10, 3); Cs = np.linalg.pinv(Cv[np.ix_(sm, sm)])
    Fs = X[sm].T @ Cs @ X[sm]; ps_ = np.linalg.solve(Fs, X[sm].T @ Cs @ Y[sm]); pcs = np.linalg.inv(Fs)
    out['galaxies'][b]['tau_fit_small'] = dict(abe=ps_.tolist(), cov=pcs.tolist(), chi2=float((Y[sm] - X[sm] @ ps_) @ Cs @ (Y[sm] - X[sm] @ ps_)),
                                               dof=int(sm.sum()) - 3, theta_max=10.)
    out['galaxies'][b]['tau'] = {t: pk(v)[0] for t, v in tau.items()}
    out['galaxies'][b]['tau_fit'] = dict(alpha=[float(a_), float(np.sqrt(pc[0, 0]))], beta=[float(b_), float(np.sqrt(pc[1, 1]))],
                                         eta=[float(h_), float(np.sqrt(pc[2, 2]))], chi2=float((Y - X @ par) @ Ci @ (Y - X @ par)), dof=len(Y) - 3,
                                         delta_xip=dxi.tolist(), theta=RR['rho0'][1].meanr.tolist())
    print(b, 'stars', so['reserve']['n'], 'tau fit a %.4f b %.3f h %.3f' % (a_, b_, h_), flush=True)

# ------------------------------------------------------------------ stars as the galaxy fit sees them
# The shape catalogue fits every detection with ngmix through the branch's PSF, stars included. A star's fitted pre-PSF
# size should be zero; a PSF model x% too small leaves T ~ x% of T_PSF. So T/T_PSF of the reserve stars (never used
# to train) is the PSF size error in the galaxy measurement's own terms; paired between branches on the same stars,
# with its correlation by scale (KK of T/T_PSF minus its mean) for each branch and for the paired difference.
# Delete-one-cell jackknife over the shared sky cells. Real, measured.
from scipy.spatial import cKDTree as _KD
st0 = starcache[PROD[REF][0]]; k0 = st0['acc']
_sx = np.c_[np.cos(np.radians(st0['dec'][k0])) * np.cos(np.radians(st0['ra'][k0])), np.cos(np.radians(st0['dec'][k0])) * np.sin(np.radians(st0['ra'][k0])), np.sin(np.radians(st0['dec'][k0]))]
_gx = np.c_[np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))]
_dd, _ii = _KD(_gx).query(_sx); _hit = _dd < 2 * np.sin(np.radians(1 / 3600) / 2)
sidx = np.unique(_ii[_hit])                                     # final_cat rows of reserve stars (rows are shared by every branch)
def _sx_of(b):
    g = G[b]
    with np.errstate(all='ignore'):
        x = g['NGMIX_T_NOSHEAR'][sidx] / g['NGMIX_T_PSF_ORIG_NOSHEAR'][sidx]
        ok = (g['NGMIX_FLAGS_NOSHEAR'][sidx] == 0) & np.isfinite(x) & (np.abs(x) < 1) & (g['NGMIX_T_PSF_ORIG_NOSHEAR'][sidx] > 0)
    return x, ok
SX = {b: _sx_of(b) for b in BR}
sok = np.logical_and.reduce([SX[b][1] for b in BR] + [SAME[b][sidx] for b in BR])      # same epochs in every branch
srow = sidx[sok]; smag = g0['MAG_AUTO'][srow]
scell = np.asarray(_KD(_gx[anysel]).query(_gx[srow])[1]); scell = cell[np.flatnonzero(anysel)[scell]]
def _jk1(f, ii):
    full = f(ii); reps = np.array([f(ii[scell[ii] != k]) for k in range(NJK)])
    return [float(full), float(np.sqrt((NJK - 1) / NJK * ((reps - reps.mean()) ** 2).sum()))]
KKW = dict(min_sep=1., max_sep=120., nbins=8, sep_units='arcmin', bin_slop=0.1, var_method='jackknife', num_threads=NT)
def _kk(v):
    c = treecorr.Catalog(ra=ra[srow], dec=dec[srow], k=v - v.mean(), ra_units='deg', dec_units='deg', patch_centers=CEN)
    kk = treecorr.KKCorrelation(**KKW); kk.process(c)
    return dict(theta=kk.meanr.tolist(), xi=kk.xi.tolist(), err=np.sqrt(kk.varxi).tolist())
all_i = np.arange(len(srow)); xr = SX[REF][0][sok]
for b in BR:
    xb = SX[b][0][sok]
    o = dict(n_reserve_rows=int(k0.sum()), n_matched=int(len(sidx)), n_fitted_all_branches=int(sok.sum()),
             mean_T_over_Tpsf=_jk1(lambda i: xb[i].mean(), all_i), median_T_over_Tpsf=float(np.median(xb)), kk=_kk(xb), by_mag={})
    for lo, hi in ((15, 19), (19, 20.5), (20.5, 22), (22, 24)):
        ii = np.flatnonzero((smag >= lo) & (smag < hi))
        if len(ii) >= 100: o['by_mag'][f'r{lo:g}-{hi:g}'] = dict(n=len(ii), mean=_jk1(lambda i: xb[i].mean(), ii))
    if b != REF:
        d = xb - xr; tpr = G[b]['NGMIX_T_PSF_ORIG_NOSHEAR'][srow] / G[REF]['NGMIX_T_PSF_ORIG_NOSHEAR'][srow] - 1
        # a star's T/T_PSF responds to a model size change with slope < 1 (Gaussian fit through the reconvolution PSF,
        # ~0.85 on g2c25): the model's own paired size change on the same stars, and the response, convert it
        o['model_dTp_over_Tp_at_stars'] = _jk1(lambda i: tpr[i].mean(), all_i)
        o['response_star_T_to_model'] = float(-d.mean() / tpr.mean()) if tpr.mean() != 0 else None
        o['paired_vs_ref'] = dict(d_mean=_jk1(lambda i: d[i].mean(), all_i), kk_diff=_kk(d),
                                               by_mag={k: _jk1(lambda i: d[i].mean(), np.flatnonzero((smag >= float(k[1:].split('-')[0])) & (smag < float(k.split('-')[1]))))
                                                       for k in o['by_mag']})
    o['label'] = 'real, measured (ngmix pre-PSF T of reserve stars through the branch PSF; ideal 0)'
    out['stars'][b]['in_galaxy_fit'] = o
    print(b, 'stars in shape fit: n %d <T/Tpsf> %+.5f +- %.5f' % (sok.sum(), *o['mean_T_over_Tpsf']),
          ('paired %+.5f +- %.5f' % tuple(o['paired_vs_ref']['d_mean'])) if b != REF else '', flush=True)

# ------------------------------------------------------------------ galaxy colour against the PSF-star mix
# PSFEx fits one PSF per CCD to stars of all colours, so the model is the PSF of the star mix's SED; a galaxy bluer than
# the mix has a larger true PSF than the model gives it. A colour law from the branch's reserve stars,
# T_star/T_model - 1 = s (x - x_mix) + const, projects for a galaxy of colour x: dTp/Tp = -s (x - x_mix), and
# Delta m = <-s (x - x_mix) Tp/T> (the PSF-size lever, as by_mag). Two laws, since what sets the PSF size is the SED's
# slope inside r, and a galaxy reaches a given g-i partly through the 4000 A break outside r:
#   gi     x = g - i
#   local  x = the mean of (g-r)/(lam_r-lam_g) and (r-i)/(lam_i-lam_r), per 100 nm; lam g 475 (HSC g), r 627 (CFHT r),
#          i 752 (Pan-STARRS i), approximate effective wavelengths. Both straddle r.
# Each law's fit across the stars' colour range is judged by the chi2 of ten colour-quantile bin means about its line.
# Colours: observed GAaP (not dereddened) of v2.0.0's comprehensive catalogue, matched within 1 arcsec.
# x_mix: the stars that trained the model: sample A's for a sampleA branch, else the reserve stars (a random 20% of
# the same selection). Real, projected; error from the slope alone.
from scipy.spatial import cKDTree
COLOURS = os.environ.get('COLOURS', '/scratch/cmurray/psf_improved/sampleA/colours_g2c25_spec.npz')
LAM = dict(g=475., r=627., i=752.)
def _xyz(a, d):
    a, d = np.radians(a), np.radians(d); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
if os.path.exists(COLOURS):
    Cz = np.load(COLOURS); ctree = cKDTree(_xyz(Cz['RA'], Cz['DEC'])); ONE = 2 * np.sin(np.radians(1 / 3600) / 2)
    LAWS = {'gi': Cz['gi'].astype(float)}
    if 'gr' in Cz.files:
        LAWS['local'] = 50. * (Cz['gr'].astype(float) / (LAM['r'] - LAM['g']) + Cz['ri'].astype(float) / (LAM['i'] - LAM['r']))
    SPEC = {k: Cz[k].astype(float) for k in Cz.files if k.startswith('eps_p') or k == 'z_match'}   # chrom/chrom_spec.py
    MIXFIT = {k: Cz[k] for k in ('mix_pb', 'mix_pv', 'mix_gi_ref', 'mix_K_T2_T0')} if 'mix_pb' in Cz.files else None
    def mix_shift(p, gi_mix):
        """eps at the branch's own star mix minus eps at the file's reference mix (g-i 1.544)."""
        if MIXFIT is None: return 0.
        r = float(MIXFIT['mix_gi_ref']); pb, pv = MIXFIT['mix_pb'], MIXFIT['mix_pv']
        return -p * (np.polyval(pb, gi_mix) - np.polyval(pb, r)) - float(MIXFIT['mix_K_T2_T0']) * (np.polyval(pv, gi_mix) - np.polyval(pv, r))
    def colour_of(a, d, src=LAWS):
        dd, ii = ctree.query(_xyz(a, d)); hit = dd < ONE
        return {k: np.where(hit, v[ii], np.nan) for k, v in src.items()}
    gal_x = {k: np.full(len(ra), np.nan) for k in LAWS}
    for k, v in colour_of(ra[anysel], dec[anysel]).items(): gal_x[k][anysel] = v
    gal_s = {k: np.full(len(ra), np.nan) for k in SPEC}
    for k, v in colour_of(ra[anysel], dec[anysel], SPEC).items(): gal_s[k][anysel] = v
    mg_all = g0['MAG_AUTO']
    for b in BR:
        st = starcache[PROD[b][0]]; k = st['acc'] & np.isfinite(st['dT']) & (np.abs(st['dT']) < 0.5)
        sx_all = colour_of(st['ra'][k], st['dec'][k])
        ok = np.logical_and.reduce([np.isfinite(v) for v in sx_all.values()]) & (sx_all['gi'] > -0.5) & (sx_all['gi'] < 4)
        y = st['dT'][k][ok]; sex = np.unique(st['exp'][k][ok], return_inverse=True)[1]; grp = sex % 24
        if S.BRANCHES[b].get('star_selection') == 'sampleA':
            from astropy.io import fits
            A = fits.getdata(S.sample_a(REGION)); tx = colour_of(A['RA'], A['DEC']); mix_from = 'sample A training stars'
        else:
            tx = {kk: v[ok] for kk, v in sx_all.items()}; mix_from = 'reserve stars (random 20% of the training selection)'
        m = SEL[b]; s_ = V[b]; o = dict(x_mix_from=mix_from, n_stars=int(len(y)), laws={},
                                        slope_error='delete-1/24 jackknife over exposure groups',
                                        label='real, projected (chromatic PSF-size term only; error from the slope alone)')
        for law in LAWS:
            x = sx_all[law][ok]; x_mix = float(np.nanmean(tx[law]))
            def slope(i): xx = x[i] - x[i].mean(); return float((xx * (y[i] - y[i].mean())).sum() / (xx * xx).sum())
            sl = slope(np.ones(len(y), bool)); reps = np.array([slope(grp != g) for g in range(24)])
            sl_e = float(np.sqrt(23 / 24 * ((reps - reps.mean()) ** 2).sum()))
            # fit across the colour range: ten quantile bins, chi2 of the bin means about the line
            q = np.quantile(x, np.linspace(0, 1, 11)); bi = np.clip(np.searchsorted(q, x) - 1, 0, 9)
            c0 = y.mean() - sl * x.mean(); bins = []
            for j in range(10):
                yy, xx = y[bi == j], x[bi == j]
                bins.append(dict(x=float(xx.mean()), mean_dT=float(yy.mean()), sem=float(yy.std() / np.sqrt(len(yy))), line=float(c0 + sl * xx.mean())))
            chi2 = float(sum(((bb['mean_dT'] - bb['line']) / bb['sem']) ** 2 for bb in bins))
            def proj(i):
                with np.errstate(all='ignore'): lev = s_['Tp'][i] / s_['T'][i]
                dx = gal_x[law][i] - x_mix; L = float(np.mean(dx * lev))
                return dict(n=int(len(i)), mean_x=float(gal_x[law][i].mean()), mean_x_minus_mix=float(dx.mean()),
                            dTp_over_Tp=[float(-sl * dx.mean()), float(abs(sl_e * dx.mean()))],
                            delta_m_colour=[float(-sl * L), float(abs(sl_e * L))], Tp_over_T=float(np.mean(lev)))
            hc = m & np.isfinite(gal_x[law]); gl = {'all': dict(proj(np.flatnonzero(hc)), coverage=float(hc.sum() / m.sum()))}
            for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:]):
                ii = np.flatnonzero(hc & (mg_all >= lo) & (mg_all < hi))
                if len(ii) >= 200: gl[f'r{lo:g}-{hi:g}'] = dict(proj(ii), coverage=float(len(ii) / (m & (mg_all >= lo) & (mg_all < hi)).sum()))
            o['laws'][law] = dict(x_mix=x_mix, x_mix_coverage=float(np.isfinite(tx[law]).mean()), slope_dT_per_unit=[sl, sl_e],
                                  star_bins=bins, chi2_10bins=chi2, galaxies=gl)
            print(b, 'colour law %s: x_mix %.3f slope %.4f+-%.4f chi2/8 %.1f, galaxies <x> %.3f dm %+.4f (cov %.2f)' % (
                law, x_mix, sl, sl_e, chi2 / 8, gl['all']['mean_x'], gl['all']['delta_m_colour'][0], gl['all']['coverage']), flush=True)
        if SPEC:
            # by spectrum (chrom/chrom_spec.py): eps = T_true/T_model - 1 from the matched CWW template's r-band photons, the
            # quasar-calibrated model; the model too small when eps > 0, so Delta m = -<eps Tp/T>. Colour-only match, no photo-z.
            ps = sorted(k for k in SPEC if k.startswith('eps_p'))
            def sproj(i):
                with np.errstate(all='ignore'): lev = s_['Tp'][i] / s_['T'][i]
                r_ = dict(n=int(len(i)), mean_z_match=float(np.mean(gal_s['z_match'][i])), Tp_over_T=float(np.mean(lev)))
                for k in ps:
                    e_ = gal_s[k][i] + mix_shift(int(k[5:]) / 100., o['laws']['gi']['x_mix'])
                    r_[k] = dict(mean_eps=float(np.mean(e_)), delta_m=float(-np.mean(e_ * lev)))
                return r_
            hs = m & np.isfinite(gal_s[ps[0]]); sp = {'all': dict(sproj(np.flatnonzero(hs)), coverage=float(hs.sum() / m.sum()))}
            for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:]):
                ii = np.flatnonzero(hs & (mg_all >= lo) & (mg_all < hi))
                if len(ii) >= 200: sp[f'r{lo:g}-{hi:g}'] = sproj(ii)
            for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.2), (1.2, 1.65)):
                ii = np.flatnonzero(hs & (gal_s['z_match'] >= lo) & (gal_s['z_match'] < hi))
                if len(ii) >= 200: sp[f'zmatch{lo:g}-{hi:g}'] = sproj(ii)
            o['spectrum'] = dict(galaxies=sp, what='CWW template and z matched on (g-r, r-i), prior-weighted, sigma 0.1; no photo-z; '
                                 'p = 0.56/0.65/0.73, K 1.22, tan^2 z 0.5, T 0.19 (medians); star mix at the branch\'s own g-i (laws.gi.x_mix)',
                                 label='real colours, projected (model-dependent)')
            print(b, 'colour by spectrum: eps(p.65) %+.4f%% dm %+.4f (cov %.2f, <z> %.2f)' % (
                100 * sp['all']['eps_p065']['mean_eps'], sp['all']['eps_p065']['delta_m'], sp['all']['coverage'], sp['all']['mean_z_match']), flush=True)
        out['galaxies'][b]['by_colour'] = o

# own-sample numbers for branches with another detection: n, n_eff, raw one-point alpha (mean response, no R_S) overall,
# by magnitude and by S/N, for all selected objects and for those with no partner in the reference; tile jackknife
def own_numbers(g, m):
    tile = g['tile']; ut = np.unique(tile[m])
    e1, e2 = g['NGMIX_G1_NOSHEAR'], g['NGMIX_G2_NOSHEAR']; r1 = (g['NGMIX_G1_1P'] - g['NGMIX_G1_1M']) / 0.02; r2 = (g['NGMIX_G2_2P'] - g['NGMIX_G2_2M']) / 0.02
    p1, p2 = g['NGMIX_G1_PSF_ORIG_NOSHEAR'], g['NGMIX_G2_PSF_ORIG_NOSHEAR']
    def f(k):
        if k.sum() < 50: return [np.nan] * 2
        R = 0.5 * (r1[k].mean() + r2[k].mean()); x1 = p1[k] - p1[k].mean(); x2 = p2[k] - p2[k].mean()
        return [float((np.sum(e1[k] * x1) + np.sum(e2[k] * x2)) / (np.sum(x1 ** 2) + np.sum(x2 ** 2)) / R), float(R)]
    def jkf(k):
        full = f(k); reps = np.array([f(k & (tile != t)) for t in ut]); n = len(ut)
        return dict(n=int(k.sum()), alpha=[full[0], float(np.sqrt((n - 1) / n * np.nansum((reps[:, 0] - np.nanmean(reps[:, 0])) ** 2)))], R=full[1])
    with np.errstate(all='ignore'): snr = g['NGMIX_FLUX_NOSHEAR'] / g['NGMIX_FLUX_ERR_NOSHEAR']
    o = dict(all=jkf(m), by_mag={}, by_snr={})
    for lo, hi in ((17.5, 22), (22, 23), (23, 24), (24, 24.5), (24.5, 24.7)):
        o['by_mag']['%g-%g' % (lo, hi)] = jkf(m & (g['MAG_AUTO'] >= lo) & (g['MAG_AUTO'] < hi))
    for lo, hi in ((10, 15), (15, 25), (25, 50), (50, 1e9)):
        o['by_snr']['%g-%g' % (lo, hi)] = jkf(m & (snr >= lo) & (snr < hi))
    return o


out['own_detection'] = {}
for b, g in OWN.items():
    m = selected(g, S.BRANCHES[b]['selection'])
    out['own_detection'][b] = dict(detection=detection(b), n_detected=int(len(g['NUMBER'])), n_paired_to_ref=int(g['_paired'].sum()),
                                   selected=own_numbers(g, m), selected_unpaired=own_numbers(g, m & ~g['_paired']))
mr = SEL[REF]
out['own_detection'][REF] = dict(detection=detection(REF), selected=own_numbers(g0, mr))
json.dump(out, open(OUT, 'w'), indent=1, default=float)
print('wrote', OUT)
