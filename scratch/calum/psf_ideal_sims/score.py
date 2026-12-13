"""Score PSF models against the simulation's truth at galaxy points, and compare the simulation with its real twins.

  python score.py SIMDIR OUT.npz

Models (moment space, per exposure; each predicts HSM g1, g2, T at the galaxy points):
  poly_noisy    per-CCD degree-2 polynomial in position fitted to the PSFEx training stars' noisy moments
                (PSFVAR_DEGREES 2 per CCD, as UNIONS runs PSFEx; moment-space proxy, no pixel-level PSFEx error)
  poly_true     the same fitted to the training stars' noiseless moments: removes photon noise
  oracle_noisy  instrument part known exactly; the polynomial fits only star - instrument
  dense         the polynomial fitted to the truth itself at one half of the galaxy points (scored on the other half):
                the floor of the model form with unlimited stars, at galaxy colours
  oracle_dense  instrument exact + polynomial on the atmospheric part at unlimited stars
  instr_mean    instrument exact + the exposure-mean atmospheric offset from the training stars: ignores the
                atmosphere's field pattern
  thin50/25/10  poly_noisy with a random 50/25/10% of the training stars (star density)
  thin25_true   poly_true with 25% of the training stars (star sampling without photon noise)
  poly_col      poly_noisy plus a term linear in the SED slope beta, shared by the focal plane, evaluated at
                each galaxy's own colour (a colour-aware PSF model; removes the chromatic bias)
  poly_true_col the same on noiseless stars
Residuals d = model - truth at galaxy points: rho1 = <dg1 dg1' + dg2 dg2'>, size <dT/T dT/T'>, per angular bin,
pairs within an exposure (single-exposure statistic), summed over exposures; also each exposure's mean residual.
Sim vs real twin (stars): T distribution, rms g across the field, raw-e correlation and the per-CCD-polynomial
residual correlation at held-out stars (sim: noisy moments; real: the twin's measured moments and real PSFEx 'box_pha').
Validation uses Gaia-clean held-out stars only: the non-clean ones include blends and compact galaxies (17-20 mag,
T 50% above the PSF) whose shapes dominated the real residual correlation and scatter before (diag/resid_clean.py).
Errors: delete-one-exposure jackknife, saved as <key>_err.
"""
FIT5 = '/scratch/cmurray/starsel/fit5/fit-%s.npz'
import sys, glob, os, numpy as np

BINS = np.array([0.5, 1, 2, 5, 10, 20, 40, 60, 90]) * 60      # arcsec
WIDE = {'1-5': (60, 300), '10-60': (600, 3600), '>60': (3600, 1e9)}


def design(u, v):
    x, y = u / 1000, v / 1000
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def fit_predict(u, v, ccd, Y, uq, vq, cq, w=None):
    """Per-CCD degree-2 polynomial; CCDs with < 8 stars fall back to a constant from all stars."""
    out = np.full((len(uq), Y.shape[1]), np.nan)
    allmean = np.nanmean(Y, 0)
    for c in np.unique(cq):
        m = (ccd == c) & np.isfinite(Y).all(1); q = cq == c
        if m.sum() >= 8:
            coef = np.linalg.lstsq(design(u[m], v[m]), Y[m], rcond=None)[0]
            out[q] = design(uq[q], vq[q]) @ coef
        elif m.sum() > 0:
            out[q] = Y[m].mean(0)
        else:
            out[q] = allmean
    return out


def fit_predict_col(u, v, ccd, Y, b, uq, vq, cq, bq):
    """fit_predict plus a focal-plane-wide linear term in the SED slope b, fitted by alternating (3 passes)."""
    b0 = b.mean(); coef = np.zeros(Y.shape[1]); m = np.isfinite(Y).all(1)
    for _ in range(3):
        r = Y - fit_predict(u, v, ccd, Y - np.outer(b - b0, coef), u, v, ccd)
        coef = np.linalg.lstsq((b - b0)[m, None], r[m], rcond=None)[0][0]
    return fit_predict(u, v, ccd, Y - np.outer(b - b0, coef), uq, vq, cq) + np.outer(bq - b0, coef)


def pairs(u, v, A, B=None):
    """Binned sum of A_i . B_j over pairs i != j and the pair counts; A, B: (n, k) residual vectors."""
    B = A if B is None else B
    n = len(u); S = np.zeros(len(BINS) - 1); N = np.zeros(len(BINS) - 1)
    W = {k: [0.0, 0.0] for k in WIDE}
    for i0 in range(0, n, 500):
        du = u[i0:i0 + 500, None] - u[None]; dv = v[i0:i0 + 500, None] - v[None]
        r = np.hypot(du, dv); prod = A[i0:i0 + 500] @ B.T
        idx = np.arange(i0, min(i0 + 500, n)); r[np.arange(len(idx)), idx] = -1
        b = np.digitize(r, BINS) - 1; ok = (b >= 0) & (b < len(S)) & np.isfinite(prod)
        S += np.bincount(b[ok], prod[ok], len(S)); N += np.bincount(b[ok], minlength=len(S))
        for k, (lo, hi) in WIDE.items():
            m = (r >= lo) & (r < hi) & np.isfinite(prod)
            W[k][0] += prod[m].sum(); W[k][1] += m.sum()
    return S, N, W


def jack(S, N):
    """Pair-weighted mean over exposures and its delete-one jackknife error; S, N: (nexp, ...)."""
    tot = S.sum(0) / np.maximum(N.sum(0), 1)
    n = len(S)
    if n < 3:
        return tot, np.full_like(tot, np.nan)
    loo = (S.sum(0) - S) / np.maximum(N.sum(0) - N, 1)
    return tot, np.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0))


def main(simdir, out):
    files = sorted(glob.glob(simdir + '/sim-*.npz'))
    models = ('poly_noisy', 'poly_true', 'oracle_noisy', 'dense', 'oracle_dense', 'instr_mean',
              'thin50', 'thin25', 'thin10', 'thin25_true', 'poly_col', 'poly_true_col')
    acc = {(m, q): [] for m in models for q in ('e', 'T')}     # per exposure: (S, N, W)
    per = {m: [] for m in models}; val = []
    keep = ('poly_noisy', 'poly_true', 'oracle_dense', 'poly_true_col')      # galaxy-point residuals saved for the cross-exposure test
    gres = {m: [] for m in keep}; gpos = []
    for f in files:
        z = np.load(f)
        su, sv, sc = z['s_u'], z['s_v'], z['s_ccd']
        gu, gv, gc = z['g_u'], z['g_v'], z['g_ccd']
        tr = z['s_train'] & np.isfinite(z['s_noisy'][:, 2])
        gt = z['g_true'][:, :3].astype(float); gi = z['g_instr'][:, :3].astype(float)
        good = np.isfinite(gt).all(1) & np.isfinite(gi).all(1)
        half = np.arange(len(gu)) % 2 == 0
        st, sn, si = (z[k][:, :3].astype(float) for k in ('s_true', 's_noisy', 's_instr'))
        P = {}
        P['poly_noisy'] = fit_predict(su[tr], sv[tr], sc[tr], sn[tr], gu, gv, gc)
        P['poly_true'] = fit_predict(su[tr], sv[tr], sc[tr], st[tr], gu, gv, gc)
        P['oracle_noisy'] = gi + fit_predict(su[tr], sv[tr], sc[tr], sn[tr] - si[tr], gu, gv, gc)
        h = good & half
        P['dense'] = fit_predict(gu[h], gv[h], gc[h], gt[h], gu, gv, gc)
        P['oracle_dense'] = gi + fit_predict(gu[h], gv[h], gc[h], gt[h] - gi[h], gu, gv, gc)
        P['instr_mean'] = gi + np.nanmean(sn[tr] - si[tr], 0)
        u01 = np.random.default_rng(int(os.path.basename(f)[4:-4])).random(len(su))
        for fr in (50, 25, 10):
            t = tr & (u01 < fr / 100)
            P[f'thin{fr}'] = fit_predict(su[t], sv[t], sc[t], sn[t], gu, gv, gc)
        t = tr & (u01 < 0.25)
        P['thin25_true'] = fit_predict(su[t], sv[t], sc[t], st[t], gu, gv, gc)
        sb, gb = z['s_beta'][tr], z['g_beta']
        P['poly_col'] = fit_predict_col(su[tr], sv[tr], sc[tr], sn[tr], sb, gu, gv, gc, gb)
        P['poly_true_col'] = fit_predict_col(su[tr], sv[tr], sc[tr], st[tr], sb, gu, gv, gc, gb)
        score = good & ~half          # every model scored on the same half
        gpos.append(np.column_stack([gu[score], gv[score], gc[score]]).astype(np.float32))
        for m in keep:
            gres[m].append(((P[m][score] - gt[score]) / np.r_[1, 1, 1] * np.r_[1, 1, 0] +
                            np.column_stack([0 * gu[score], 0 * gu[score], P[m][score, 2] / gt[score, 2] - 1])
                            ).astype(np.float32))
        for m in models:
            d = P[m][score] - gt[score]
            de = d[:, :2]; dT = (d[:, 2] / gt[score, 2])[:, None]
            per[m].append(np.r_[np.nanmean(de, 0), np.nanmean(dT), np.nanstd(de, 0), np.nanstd(dT)])
            for q, A in (('e', de), ('T', dT)):
                acc[(m, q)].append(pairs(gu[score], gv[score], A))
        # sim vs real twin, at stars
        meta = eval(z['meta'].item(), {'nan': np.nan, 'np': np})
        F = np.load(FIT5 % os.path.basename(f)[4:-4])
        okf = np.isfinite(F['star']).all(1) & (F['star'][:, 2] > 0) & (F['c_SNR_WIN'] > 0)
        clean = F['c_g_clean'][okf].astype(bool)
        test = z['s_test'] & clean & np.isfinite(sn).all(1) & np.isfinite(z['s_real']).all(1)
        rp = fit_predict(su[tr], sv[tr], sc[tr], z['s_real'][tr], su[test], sv[test], sc[test])
        sp = fit_predict(su[tr], sv[tr], sc[tr], sn[tr], su[test], sv[test], sc[test])
        real, sim = z['s_real'][test], sn[test]
        px = z['s_psfex'][test] if 's_psfex' in z.files else rp
        rec = dict(expnum=meta['expnum'], T_real=np.median(real[:, 2]), T_sim=np.median(sim[:, 2]),
                   grms_real=np.std(real[:, :2], 0).mean(), grms_sim=np.std(sim[:, :2], 0).mean(),
                   gmean_real=real[:, :2].mean(0), gmean_sim=sim[:, :2].mean(0),
                   res_rms_real=np.std(real[:, :2] - rp[:, :2], 0).mean(),
                   res_rms_sim=np.std(sim[:, :2] - sp[:, :2], 0).mean(),
                   off_real=(real[:, :2] - rp[:, :2]).mean(0), off_sim=(sim[:, :2] - sp[:, :2]).mean(0))
        for tag, A in (('raw_real', real[:, :2] - real[:, :2].mean(0)), ('raw_sim', sim[:, :2] - sim[:, :2].mean(0)),
                       ('res_real', real[:, :2] - rp[:, :2]), ('res_sim', sim[:, :2] - sp[:, :2]),
                       ('psfex_real', real[:, :2] - px[:, :2])):
            S, N, W = pairs(su[test], sv[test], A)
            rec[tag] = (S, N)
        val.append(rec)
        print('%d  T real %.4f sim %.4f | g rms real %.4f sim %.4f | poly-res rms real %.4f sim %.4f' %
              (meta['expnum'], rec['T_real'], rec['T_sim'], rec['grms_real'], rec['grms_sim'], rec['res_rms_real'],
               rec['res_rms_sim']), flush=True)
    res = {}
    for (m, q), L in acc.items():
        S = np.array([a[0] for a in L]); N = np.array([a[1] for a in L])
        WS = np.array([[a[2][k][0] for k in WIDE] for a in L]); WN = np.array([[a[2][k][1] for k in WIDE] for a in L])
        xi, xe = jack(S, N); w, we = jack(WS, WN)
        res[f'{m}_{q}_xi'] = xi; res[f'{m}_{q}_xi_err'] = xe
        for i, k in enumerate(WIDE):
            res[f'{m}_{q}_{k}'] = w[i]; res[f'{m}_{q}_{k}_err'] = we[i]
    for m in models:
        res[f'{m}_per'] = np.array(per[m])
    print('\nrho1-like <de de> and <dT/T dT/T> at galaxy points, single exposures, %d exposures' % len(files))
    print('%-14s' % 'model' + ''.join('%20s' % ('e ' + k) for k in WIDE) + ''.join('%20s' % ('T ' + k) for k in WIDE))
    for m in models:
        print('%-14s' % m + ''.join('%11.2e+-%.1e' % (res[f'{m}_e_{k}'], res[f'{m}_e_{k}_err']) for k in WIDE) +
              ''.join('%11.2e+-%.1e' % (res[f'{m}_T_{k}'], res[f'{m}_T_{k}_err']) for k in WIDE))
    for tag in ('raw_real', 'raw_sim', 'res_real', 'res_sim', 'psfex_real'):
        S = np.array([r[tag][0] for r in val]); N = np.array([r[tag][1] for r in val])
        res['val_' + tag], res['val_' + tag + '_err'] = jack(S, N)
        print('%-9s' % tag, ' '.join('%9.2e' % x for x in res['val_' + tag]))
        print('%-9s' % '  +-', ' '.join('%9.1e' % x for x in res['val_' + tag + '_err']))
    nper = np.array([len(a) for a in gpos])
    res['gal_pos'] = np.concatenate(gpos); res['gal_nper'] = nper
    for m in keep:
        res['gal_res_' + m] = np.concatenate(gres[m])      # (dg1, dg2, dT/T) per scored galaxy point
    np.savez(out, bins=BINS, **res, val=np.array(val, dtype=object))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
