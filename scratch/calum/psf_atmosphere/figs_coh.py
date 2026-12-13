"""Figures for the coherence findings -> figs/*.png"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = np.load('out/coh.npz'); A = np.load('out/ana_coh.npz'); X = np.load('out/ana_cross.npz'); M = np.load('out/expmeta.npz')
RC = A['RC']; plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
col = dict(st='#888888', L0='#1f6fb4', LK='#2a9d8f', px='#d1495b')
lab = dict(st='star field − static map', L0='… − exposure mean', LK='… − 3 tilt/focus modes', px='PSFEx residual')

# 1. within-exposure correlation functions
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for L in ('st', 'L0', 'LK', 'px'):
    ax[0].plot(RC, A['xip_' + L], color=col[L], label=lab[L]); ax[1].plot(RC, A['xtt_' + L], color=col[L], label=lab[L])
for a, t in zip(ax, (r'$\xi_+ = \langle e\cdot e^\prime\rangle$', r'$\xi_{tt} = \langle t\,t^\prime\rangle$,  $t = T/T_{\rm exp} - 1$')):
    a.set_xscale('log'); a.set_yscale('symlog', linthresh=1e-6); a.axhline(0, color='k', lw=0.5)
    a.set_xlabel('separation in the focal plane [arcmin]'); a.set_title(t); a.axvspan(6.4, 14.4, color='0.93', zorder=0)
ax[0].legend(frameon=False, fontsize=8); ax[0].text(7, 3e-6, 'CCD size', fontsize=8, color='0.5')
fig.suptitle('PSF coherence within one exposure: 16,871 UNIONS exposures, 11.2M reserve stars', fontsize=10); fig.tight_layout()
fig.savefig('figs/within_xi.png', dpi=130); plt.close(fig)

# 2. persistence across exposures
fig, ax = plt.subplots(figsize=(6, 3.8)); tb = X['tb']; tc = np.sqrt(np.maximum(tb[:-1], 1)*tb[1:])
for L, c in (('L0', col['L0']), ('LK', col['LK'])):
    for comp, ls in (('e', '-'), ('t', '--')):
        p = X['pers_t_%s_%s' % (L, comp)]
        ax.errorbar(tc[:-1], p[:-1, 0], p[:-1, 1], color=c, ls=ls, marker='o', ms=4, capsize=2, label='%s, %s' % ({'L0': 'static map + exposure mean removed', 'LK': '… and 3 tilt/focus modes'}[L], 'ellipticity' if comp == 'e' else 'size'))
    pn = C['a_night_' + L];
ax.axhline(0, color='k', lw=0.5); ax.set_xscale('log'); ax.set_ylim(-0.1, 1)
ax.set_xlabel('time between the two exposures [min]'); ax.set_ylabel('fraction of the field that persists\n(cross / auto, 0.5–15′)')
ax.text(150, 0.03, 'other nights: 0.00 ± 0.01', fontsize=8, ha='right')
ax.legend(frameon=False, fontsize=7.5, loc='upper right'); ax.set_title('The field beyond the static map drifts over the night', fontsize=10)
fig.tight_layout(); fig.savefig('figs/persistence.png', dpi=130); plt.close(fig)

# 3. variance budget of the star field (ellipticity, summed over components)
fig, ax = plt.subplots(figsize=(7, 2.8))
noise = 1.99e-4
b = A['budget_st']; tot = b[0]
parts = [('exposure mean (whole field)', A['meansq_st'][0], '#444444'),
         ('> 30′', b[4] - A['meansq_st'][0], '#7a7a7a'), ('5–30′', b[3], '#1f6fb4'), ('0.3–5′', b[2], '#2a9d8f'),
         ('star noise', noise, '#e9c46a'), ('< 0.3′ / star-to-star', b[1] - noise, '#f4a261')]
left = 0
for i, (nm, v, c) in enumerate(parts):
    ax.barh(0, v/tot, left=left, color=c)
    if i == 0: ax.text(v/tot/2, 0, '%s  %.0f%%' % (nm, 100*v/tot), color='w', ha='center', va='center', fontsize=9)
    elif v > 0: ax.annotate('%s  %.0f%%' % (nm, 100*v/tot), (left + v/tot/2, 0.4), (0.5, 0.5 + 0.17*(i - 1)), fontsize=7.5,
                          arrowprops=dict(arrowstyle='-', color='0.6', lw=0.6))
    left += v/tot
ax.set_ylim(-0.5, 1.35); ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_xlabel('fraction of the star-field ellipticity variance after the static map (%.1e)' % tot)
fig.tight_layout(); fig.savefig('figs/budget.png', dpi=130); plt.close(fig)

# 4. amplitude against seeing, and exposure-mean e against airmass
amp = A['amp1']; use = A['use']; T = M['T_med']; am = M['AIRMASS']; em = A['emean']; emag = np.hypot(*em.T)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
fw = 2.355*np.sqrt(T/2)            # Gaussian FWHM from T = 2 sigma^2 [arcsec^2 -> arcsec]
bins = np.percentile(fw[use], np.linspace(0, 100, 11)); k = np.digitize(fw, bins[1:-1])
for qq, c in ((amp, col['LK']),):
    med = [np.median(qq[use & (k == i)]) for i in range(10)]; x = [np.median(fw[use & (k == i)]) for i in range(10)]
    ax[0].plot(x, np.array(med)*1e5, 'o-', color=c)
ax[0].set_xlabel('PSF FWHM of the exposure [arcsec]'); ax[0].set_ylabel(r'median $\xi_+$(0.5–2′) after modes [$10^{-5}$]'); ax[0].set_title('Sharper seeing, larger ellipticity field', fontsize=10)
bins = np.percentile(am[use], np.linspace(0, 100, 11)); k = np.digitize(am, bins[1:-1])
x = [np.median(am[use & (k == i)]) for i in range(10)]
pz = M['phi_zen']; ez = em[:, 0]*np.cos(2*pz) + em[:, 1]*np.sin(2*pz); ex = -em[:, 0]*np.sin(2*pz) + em[:, 1]*np.cos(2*pz)
ax[1].plot(x, [np.median(ez[use & (k == i)]) for i in range(10)], 'o-', color='#d1495b', label='along the zenith direction')
ax[1].plot(x, [np.median(ex[use & (k == i)]) for i in range(10)], 'o-', color='0.5', label='at 45° to it')
ax[1].axhline(0, color='k', lw=0.5); ax[1].set_xlabel('airmass'); ax[1].set_ylabel('exposure-mean PSF ellipticity (median)')
ax[1].legend(frameon=False, fontsize=8); ax[1].set_title('Whole-field PSF stretched toward the zenith', fontsize=10)
fig.tight_layout(); fig.savefig('figs/seeing_airmass.png', dpi=130); plt.close(fig)
print('figs written')
