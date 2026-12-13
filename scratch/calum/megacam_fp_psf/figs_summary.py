"""Summary figures for the tapestry: rho1(theta) by model (unbiased B1 x B2 scoring), and the per-exposure offset vs seeing.
  python figs_summary.py figs/"""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
od = sys.argv[1]
R = np.load('out/rho_P2_K6_x.npz'); r = R['r']; A = np.load('out/ablate2.npz')
C = dict(psfex='#6B604E', h_corr='#C4933A', h_full='#2F7268', h_poly='#3D5BA0', p_modes='#A93B2F')
L = dict(psfex='PSFEx (v2.0.0 as released)', h_corr='PSFEx + learned recurring pattern (static + telescope state)',
         h_full='PSFEx + per-exposure global terms (offset + 6 modes)', h_poly='… + 2nd-order polynomial per exposure',
         p_modes='pure focal-plane model (instrument + modes + atmosphere poly)')
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
for ax, key, title in ((axs[0], 'rho1', 'all 16,872 exposures'), (axs[1], 'rho1_sharp', 'sharp seeing (FWHM < 0.6″, 2,800 exposures)')):
    for v in ['psfex', 'h_corr', 'p_modes', 'h_full', 'h_poly']:
        y = R[f'{v}_{key}']; e = R[f'{v}_{key}_err']
        pos = y > 0
        ax.errorbar(r[pos], y[pos], e[pos], color=C[v], marker='o', ms=4, lw=1.6, label=L[v], capsize=0)
        ax.scatter(r[~pos], -y[~pos], facecolors='none', edgecolors=C[v], s=26)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-10, 5e-5); ax.set_xlabel('θ [arcmin]'); ax.set_ylabel('ρ₁(θ)   (open: negative, |ρ₁|)')
    ax.axvspan(10, 60, color='#999', alpha=.08); ax.set_title(title, fontsize=11)
axs[0].legend(fontsize=8.5, loc='lower left', frameon=False)
fig.tight_layout(); fig.savefig(f'{od}/rho1_models.png', dpi=120); plt.close(fig)
# offset vs seeing and vs PSF ellipticity
E = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/exp_stats.npz'); st = np.load('out/exp_state.npz')
A1, B1, A2, B2 = E['mA_q1'], E['mB_q1'], E['mA_q2'], E['mB_q2']; fw = st['fwhm']; p1, p2 = E['p1'], E['p2']
ok = np.isfinite(A1 + B1 + A2 + B2 + fw + p1 + p2)
fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.2)); axs = [None, ax]
s = ok & (fw < 0.6); m1 = (A1 + B1)/2
axs[1].scatter(p1[s], m1[s], s=4, alpha=.35, color='#A93B2F', label='e₁, FWHM < 0.6″')
b = np.polyfit(p1[s], m1[s], 1); xx = np.linspace(np.percentile(p1[s], 1), np.percentile(p1[s], 99), 10); axs[1].plot(xx, np.polyval(b, xx), 'k-', lw=1.2, label='slope %.3f' % b[0])
axs[1].set_xlim(np.percentile(p1[s], [0.5, 99.5])); axs[1].set_ylim(np.percentile(m1[s], [0.5, 99.5]))
axs[1].set_xlabel('exposure mean PSF e₁ (PSFEx)'); axs[1].set_ylabel('exposure mean e₁ offset (star − PSFEx)'); axs[1].legend(frameon=False, fontsize=9)
axs[1].set_title('in sharp seeing it follows the PSF: a multiplicative model error', fontsize=11)
fig.tight_layout(); fig.savefig(f'{od}/offset_seeing.png', dpi=120); plt.close(fig)
print('ok')
