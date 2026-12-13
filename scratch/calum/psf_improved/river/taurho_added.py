"""Added xi+ from each branch's PSF-model error, against the expected xi+, from the mouth's rho and tau statistics
(the PSF lead's psf_lead/onepoint_maps/taurho_added.py, applied per branch on the river's tiles).

  python taurho_added.py MOUTH.json OUT.json        (psffix env; seconds)

delta xi+ = a^2 rho0 + b^2 rho1 + e^2 rho3 + 2ab rho2 + 2be rho4 + 2ae rho5, (a, b, e) fitted to tau0, tau2, tau5 below
10 arcmin (deliver.py tau_fit_small, with its covariance; 16-84% from 4000 draws, shifted to centre on the debiased value). Expected xi+ from the parent suite's
C^EE (unions_shear_systematics/out/theory_v2.0.0.npz, read only; power-law tail beyond l = 3072), the same integral as
the lead's script. Galaxy x star and star x star pairs only; no shear auto-correlation is measured.
"""
import sys, json, numpy as np
from scipy.special import jv
d = json.load(open(sys.argv[1]))
t = np.load('/project/6001537/cmurray/unions_shear_systematics/out/theory_v2.0.0.npz'); ell = t['ell'].astype(float); cl = t['EE_00']
sl = np.polyfit(np.log(ell[2000:]), np.log(cl[2000:]), 1)[0]; l2 = np.arange(ell[-1] + 1, 2e5); c2 = cl[-1] * (l2 / ell[-1]) ** sl
L = np.r_[ell, l2]; C = np.r_[cl, c2]
out = dict(source=sys.argv[1], what=__doc__, branches={})
rng = np.random.default_rng(3)
for b, g in d['galaxies'].items():
    if 'tau_fit_small' not in g: continue
    R = {k: np.array(v['xip']) for k, v in d['stars'][b]['reserve']['rho'].items()}
    th = np.array(d['stars'][b]['reserve']['rho']['rho0']['theta'])
    xi_th = np.array([np.sum((2 * L + 1) / (4 * np.pi) * C * jv(0, (L + 0.5) * r)) for r in np.radians(th / 60)])
    def added(p):
        a, b_, e = p
        return a * a * R['rho0'] + b_ * b_ * R['rho1'] + e * e * R['rho3'] + 2 * a * b_ * R['rho2'] + 2 * b_ * e * R['rho4'] + 2 * a * e * R['rho5']
    p = np.array(g['tau_fit_small']['abe']); cv = np.array(g['tau_fit_small']['cov'])
    A = np.array([added(x) for x in rng.multivariate_normal(p, cv, 4000)])
    # added = p^T M p is quadratic in noisy (a, b, e): E[p^T M p] = p_true^T M p_true + tr(M Sigma). On a few deg^2 the
    # trace term dominates (eta is poorly fitted), so quote the debiased value; its sd from the draws
    M = np.array([[R['rho0'], R['rho2'], R['rho5']], [R['rho2'], R['rho1'], R['rho4']], [R['rho5'], R['rho4'], R['rho3']]])   # 3x3xNtheta
    bias = np.einsum('ijk,ij->k', M, cv); deb = added(p) - bias; sd = A.std(0)
    # the draws scatter about p_hat, so their mean carries the bias twice over the debiased value: shift them by 2 tr(M Sigma)
    # (review, 11 Dec). Sigma is a fitted covariance from a 48-patch jackknife on 12 data points with no Hartlap factor
    # ((48-12-2)/47 = 0.72), so bias and sd are probably ~1.4x and ~1.2x low.
    lo, hi = 100 * np.percentile(A - 2 * bias, [16, 84], axis=0) / xi_th
    o = dict(theta=th.tolist(), xi_expected=xi_th.tolist(), abe=p.tolist(), abe_err=np.sqrt(np.diag(cv)).tolist(),
             chi2=g['tau_fit_small']['chi2'], dof=g['tau_fit_small']['dof'],
             added_pct_raw=(100 * added(p) / xi_th).tolist(), added_pct_16=lo.tolist(), added_pct_84=hi.tolist(),
             noise_bias_pct=(100 * bias / xi_th).tolist(), added_pct_debiased=(100 * deb / xi_th).tolist(), added_pct_sd=(100 * sd / xi_th).tolist(),
             beta_term_pct=(100 * p[1] ** 2 * R['rho1'] / xi_th).tolist(), rho1=R['rho1'].tolist(),
             rho1_err=d['stars'][b]['reserve']['rho']['rho1']['err'], tau2=g['tau']['tau2']['xip'], tau2_err=g['tau']['tau2']['err'])
    out['branches'][b] = o
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print(f'{b:18s} a {p[0]:+.4f}+-{cv[0,0]**.5:.4f} b {p[1]:+.2f}+-{cv[1,1]**.5:.2f} e {p[2]:+.2f}+-{cv[2,2]**.5:.2f}  chi2 {o["chi2"]:.1f}/{o["dof"]}')
    print('   theta', th[th < 30]); print('   added % raw', np.array(o['added_pct_raw'])[th < 30], ' noise bias', np.array(o['noise_bias_pct'])[th < 30])
    print('   debiased   ', np.array(o['added_pct_debiased'])[th < 30], ' sd', np.array(o['added_pct_sd'])[th < 30])
    print('   beta^2 rho1', np.array(o['beta_term_pct'])[th < 30], ' rho1/xi %', (100 * R['rho1'] / xi_th)[th < 30])
json.dump(out, open(sys.argv[2], 'w'), indent=1)
