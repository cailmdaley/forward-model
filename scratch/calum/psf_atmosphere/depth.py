"""What a better PSF buys in depth. Reads evenly spaced blocks of the pre-cut v2 comprehensive catalogue (Cail's
build, read only), applies the bound-9 base masks (FLAGS & ~16 <= 2, overlap, MASK_4/8/1024/64, N_EPOCH >= 2,
15 <= mag <= 30, NGMIX_MCAL_TYPES_FAIL = 0, NGMIX_N_EPOCH >= 1, valid PSF ellipticity, no-shear branch flags 0), and
tabulates on a grid of size ratio s = T/T_PSF_RECONV and S/N = flux/flux_err (no-shear branch), below today's cuts
(s > 0.707, S/N > 10) included:
  N          objects
  SR         sum of the shear response (R11 + R22)/2 (per-object R is noise-dominated at low S/N: only its cell
             mean <R> = SR/N is used)
  W          sum of 1/(sig_int^2 + sig_meas^2), sig_int = 0.26 per component; shape information in a cell is <R>^2 W
  LW         sum of W * T_psf/T_gal, T_psf the original PSF. A PSF-model ellipticity error enters the calibrated shear
             as delta g = -(T_psf/T_gal) delta e_psf / <R> (moments algebra), so the leakage coefficient of a sample
             is sum(<R> LW)/sum(<R>^2 W) under information weighting
  SM         sum of sig_meas, to check the error column
  python depth.py [nblock=12] [blocksize=400000] -> out/depth.npz
"""
import sys, time, numpy as np, h5py
t0 = time.time()
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 12; BS = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
f = h5py.File('/project/6001537/cdaley/calibrated-all-tiles/build/shape_catalog_comprehensive_ngmix.hdf5', 'r')['data']
N = f.shape[0]; starts = np.linspace(0, N - BS, NB).astype(np.int64)
SE = np.array([0.3, 0.4, 0.5, 0.6, 0.707, 0.8, 0.9, 1.0, 1.2, 1.5, 2, 3, 9]); NE = np.array([5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50, 100, 500])
G = {k: np.zeros((len(SE) - 1, len(NE) - 1)) for k in ('N', 'SR', 'W', 'LW', 'SM', 'Tratio')}
tot = 0; kept = 0; area_rows = 0
for b, s0 in enumerate(starts):
    d = f[s0:s0 + BS]; tot += len(d)
    ok = ((d['FLAGS'].astype(np.int64) & ~16) <= 2) & d['overlap'].astype(bool) & ~d['MASK_4_Stars'].astype(bool) & ~d['MASK_8_Manual'].astype(bool) \
        & ~d['MASK_1024_Maximask'].astype(bool) & ~d['MASK_64_r'].astype(bool) & (d['N_EPOCH'] >= 2) & (d['mag'] >= 15) & (d['mag'] <= 30) \
        & (d['NGMIX_MCAL_TYPES_FAIL'] == 0) & (d['NGMIX_N_EPOCH'] >= 1) & (d['NGMIX_G1_PSF_ORIG_NOSHEAR'] != -10) & (d['NGMIX_G2_PSF_ORIG_NOSHEAR'] != -10) \
        & (d['NGMIX_FLAGS_NOSHEAR'] == 0)
    area_rows += ok.sum()
    d = d[ok]
    snr = d['NGMIX_FLUX_NOSHEAR']/d['NGMIX_FLUX_ERR_NOSHEAR']; s = d['NGMIX_T_NOSHEAR']/d['NGMIX_T_PSF_RECONV_NOSHEAR']
    R = 0.5*((d['NGMIX_G1_1P'] - d['NGMIX_G1_1M']) + (d['NGMIX_G2_2P'] - d['NGMIX_G2_2M']))/0.02
    sm2 = 0.5*(d['NGMIX_G1_ERR_NOSHEAR']**2 + d['NGMIX_G2_ERR_NOSHEAR']**2)
    Tpsf = 2*(d['fwhm_PSF']/2.3548)**2; Tg = d['NGMIX_T_NOSHEAR']
    g = np.isfinite(snr + s + R + sm2 + Tpsf + Tg) & (Tg > 0) & (Tpsf > 0)
    snr, s, R, sm2, Tpsf, Tg, TR = snr[g], s[g], R[g], sm2[g], Tpsf[g], Tg[g], d['NGMIX_T_PSF_RECONV_NOSHEAR'][g]
    i = np.digitize(s, SE) - 1; j = np.digitize(snr, NE) - 1; m = (i >= 0) & (i < len(SE) - 1) & (j >= 0) & (j < len(NE) - 1)
    W = 1/(0.26**2 + sm2); L = Tpsf/Tg
    for k, w in (('N', np.ones_like(s)), ('SR', R), ('W', W), ('LW', W*L), ('SM', np.sqrt(sm2)), ('Tratio', TR/Tpsf)):
        np.add.at(G[k], (i[m], j[m]), w[m])
    kept += m.sum()
    if b == 0:
        print('fwhm_PSF median %.3f, T_psf_orig median %.3f, T_psf_reconv median %.3f, Tg median %.3f, R median %.3f' % (
            np.median(d['fwhm_PSF']), np.median(Tpsf), np.median(TR), np.median(Tg), np.median(R)), flush=True)
    print('block %d rows %d base-masked %d gridded %d  %.0f s' % (b, len(ok), ok.sum(), m.sum(), time.time() - t0), flush=True)
np.savez('out/depth.npz', SE=SE, NE=NE, rows_read=tot, rows_total=N, base=area_rows, **G)
# today's sample: s > 0.707, 10 < snr < 500
Rc = G['SR']/np.maximum(G['N'], 1); I = Rc**2*G['W']; IL = Rc*G['LW']
print('<R> by S/N (s > 0.707):', ' '.join('%g:%.2f' % (NE[j], G['SR'][4:, j].sum()/G['N'][4:, j].sum()) for j in range(len(NE) - 1)))
print('<R> by s (S/N > 10):', ' '.join('%g:%.2f' % (SE[i], G['SR'][i, 5:].sum()/G['N'][i, 5:].sum()) for i in range(len(SE) - 1)))
print('<sig_meas> by S/N (s > 0.707):', ' '.join('%g:%.2f' % (NE[j], G['SM'][4:, j].sum()/G['N'][4:, j].sum()) for j in range(len(NE) - 1)))
base = (SE[:-1] >= 0.707 - 1e-6)[:, None] & (NE[:-1] >= 10)[None, :]
print('today: objects %.0f, frac of base-masked %.3f' % (G['N'][base].sum(), G['N'][base].sum()/area_rows))
L0 = IL[base].sum()/I[base].sum()
for smin in (0.707, 0.6, 0.5, 0.4, 0.3):
    for nmin in (10, 8, 7, 6, 5):
        sel = (SE[:-1] >= smin - 1e-6)[:, None] & (NE[:-1] >= nmin)[None, :]
        Lc = IL[sel].sum()/I[sel].sum()
        print('s > %.3f, S/N > %2d: N x%.2f  n_eff x%.2f  leakage coefficient <T_psf/(T_gal R)> = %.2f (x%.2f, squared x%.2f)' % (
            smin, nmin, G['N'][sel].sum()/G['N'][base].sum(), I[sel].sum()/I[base].sum(), Lc, Lc/L0, (Lc/L0)**2))
