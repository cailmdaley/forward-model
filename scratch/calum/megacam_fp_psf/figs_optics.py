"""Figures for the focal-plane optics explainer (page/optics_explainer.html). Light: runs on a login node from out/optfit.npz.
  fig_schematic: what defocus, tilt, field curvature, chip heights and decentre do to size and shape across MegaCam's 40 CCDs
                 (second-order aberration model, argued, arbitrary units)
  fig_modes:     measured leading modes (fold 0) beside their projection on the low-order optical model
  fig_explained: fraction of the noise-free exposure-to-exposure pattern variance each basis holds (PSF, and PSFEx residual)
  python figs_optics.py -> page/optics/*.png"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection, LineCollection
fp = np.load('out/fp.npz'); coef = fp['coef']; O = np.load('out/optfit.npz')
import os; os.makedirs('page/optics', exist_ok=True)
C0 = 0.; R = 36.
def corners(c, ix, iy):   # coarse cell (x half ix, y quarter iy) of CCD c, in u, v arcmin
    xs = np.array([ix, ix + 1, ix + 1, ix])*1.024; ys = np.array([iy, iy, iy + 1, iy + 1])*1.153
    A = np.stack([np.ones(4), xs, ys], 1); return np.stack([A @ coef[c, 0], A @ coef[c, 1]], 1)
cells = [corners(c, ix, iy) for c in range(40) for ix in range(2) for iy in range(4)]   # order = coarse index c*8 + ix*4 + iy
cen = np.array([p.mean(0) for p in cells]); w = ((cen[:, 0] - C0) + 1j*(cen[:, 1] - C0))/R; cc = np.arange(320)//8
chips = [corners(c, 0, 0)[[0]] for c in range(40)]
def draw(ax, T, M, title, vmax=None, scale=None, cmap='PuOr_r'):
    vmax = vmax or np.percentile(abs(T), 98) or 1
    pc = PatchCollection([Polygon(p) for p in cells], array=T, cmap=cmap, clim=(-vmax, vmax), edgecolor='none'); ax.add_collection(pc)
    for c in range(40):
        A = np.array([[1, 0, 0], [1, 2.048, 0], [1, 2.048, 4.612], [1, 0, 4.612]]); q = np.stack([A @ coef[c, 0], A @ coef[c, 1]], 1)
        ax.add_patch(Polygon(q, fill=False, lw=0.4, ec='0.35'))
    mag = abs(M[:, 0] + 1j*M[:, 1]); scale = scale or 2.2/np.percentile(mag, 95); ph = 0.5*np.angle(M[:, 0] + 1j*M[:, 1])
    L = mag*scale; seg = np.stack([cen - 0.5*L[:, None]*np.c_[np.cos(ph), np.sin(ph)], cen + 0.5*L[:, None]*np.c_[np.cos(ph), np.sin(ph)]], 1)
    ax.add_collection(LineCollection(seg, colors='k', lw=1.0))
    ax.set_xlim(42, -46); ax.set_ylim(-38, 40); ax.annotate('', (-38, 30), (-38, 38), arrowprops=dict(arrowstyle='<-', lw=0.6)); ax.annotate('', (-38, 30), (-30, 30), arrowprops=dict(arrowstyle='<-', lw=0.6)); ax.text(-38, 39, 'N', ha='center', fontsize=6); ax.text(-29, 30, 'E', va='center', ha='right', fontsize=6); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    for s in ax.spines.values(): s.set_visible(False)
    return pc
# --- schematic: second-order model T = |d|^2 + |a|^2, M1 + i M2 = 2 d a (Jarvis, Schechter & Jain 2008), d defocus, a astigmatism
rng = np.random.default_rng(3); h = rng.normal(0, 0.25, 40)[cc]
gam = 0.5*w**2                                 # field astigmatism of the corrector, radial pattern (static)
cases = [('Best focus, flat plane:\nstatic field astigmatism only\n(round at focus)', 0*w.real, gam),
         ('Focal plane tilted E–W:\nsize gradient; sticks turn 90°\nacross the line of best focus', 0.45 + 0.9*w.real, gam),
         ('Focus shifted on a curved field:\na bowl; sticks radial inside,\ntangential outside', 0.55 - 0.9*abs(w)**2, gam),
         ('Chips at different heights\n(+ slight defocus):\nper-chip steps', 0.3 + h, gam),
         ('Decentred / tilted optics:\nbinodal astigmatism\n(astig ∝ w̄ + const)', 0.4 + 0*w.real, 0.35*np.conj(w) + 0.15)]
fig, axs = plt.subplots(1, 5, figsize=(17, 4.0))
for ax, (t, d, a) in zip(axs, cases):
    T = abs(d)**2 + abs(a)**2; Mc = 2*d*a; pc = draw(ax, T - T.mean(), np.c_[Mc.real, Mc.imag], t, vmax=0.5, scale=2.2)
cb = fig.colorbar(pc, ax=axs, fraction=0.012, pad=0.01); cb.set_label('size − field mean (arb.)')
fig.suptitle('Argued (model, arbitrary units): size (colour) and PSF ellipticity (sticks) across MegaCam\'s 40 CCDs, from T = |defocus|² + |astig|², e·T = 2·defocus·astig', fontsize=10)
fig.savefig('page/optics/fig_schematic.png', dpi=110, bbox_inches='tight'); plt.close(fig)
# --- measured modes beside their optical projection
fig, axs = plt.subplots(2, 3, figsize=(12, 8.4))
for k in range(3):
    md = O['psf|modes'][:, k].reshape(320, 3); pr = O['psf|mode%d_proj' % (k + 1)].reshape(320, 3); fr = O['psf|mode%d' % (k + 1)]
    vm = np.percentile(abs(md[:, 0]), 98); sc = 2.4/np.percentile(np.hypot(md[:, 1], md[:, 2]), 95)
    draw(axs[0, k], md[:, 0], md[:, 1:], 'Measured mode %d (%s of pattern variance)' % (k + 1, ['45%', '13%', '7%'][k]), vmax=vm, scale=sc)
    draw(axs[1, k], pr[:, 0], pr[:, 1:], 'Low-order optical fit: holds %.0f%% of the mode' % (100*fr[0]), vmax=vm, scale=sc)
fig.suptitle('Measured (fold-0 eigenmodes of 8,400 exposures) and fitted: colour = size, sticks = e·T; same scales in each column', fontsize=10)
fig.savefig('page/optics/fig_modes.png', dpi=100, bbox_inches='tight'); plt.close(fig)
# --- explained variance
names = ['PCA 1', 'PCA 3', 'PCA 8', 'tilt', 'tilt+focus', 'size 2nd order', 'shape 2nd order', '2nd order', '2nd order+heights', 'ccd free', '2nd order+ccd free']
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, tag, tt in zip(axs, ('psf', 'psfex_resid'), ('the PSF itself', "PSFEx's residual (star − model)")):
    f = np.array([O['%s|%s' % (tag, n)] for n in names]); yy = np.arange(len(names))
    for j, (lab, col) in enumerate((('all', '#333'), ('size T', '#c06000'), ('e1·T', '#3060c0'), ('e2·T', '#60a0e0'))):
        ax.barh(yy + (j - 1.5)*0.2, f[:, j], 0.2, color=col, label=lab)
    ax.set_yticks(yy); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.axvline(1, c='0.6', lw=0.5)
    ax.set_xlabel('fraction of noise-free exposure-to-exposure pattern variance'); ax.set_title('Pattern of %s, %d fold-1 exposures' % (tt, O[tag + '|nexp']), fontsize=10)
axs[0].legend(fontsize=8, loc='lower right')
fig.savefig('page/optics/fig_explained.png', dpi=100, bbox_inches='tight'); plt.close(fig)
print('ok')
