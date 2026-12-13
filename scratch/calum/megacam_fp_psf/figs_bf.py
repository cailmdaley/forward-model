"""Within-exposure star-minus-PSFEx residual against magnitude, by seeing.  python figs_bf.py -> figs/bf_mag.png"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
o = np.load('out/bf.npz'); mc = o['mag_c']
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for c, col, lab in (('sharp', '#2a6fb0', 'FWHM < 0.6″'), ('mid', '#d08a1e', '0.6–0.75″'), ('broad', '#7a3d8f', '> 0.75″')):
    k = o['n_' + c] > 2000
    ax[0].errorbar(mc[k], 1e3*o['dTd_' + c][k], 1e3*o['dTd_' + c + '_err'][k], color=col, marker='o', ms=3, label=lab)
    ax[1].errorbar(mc[k], 1e3*o['q1d_' + c][k], 1e3*o['q1d_' + c + '_err'][k], color=col, marker='o', ms=3, label=lab)
for a, t in zip(ax, ('size  (T★ − T_PSFEx)/T★', 'ellipticity  q1★ − q1_PSFEx')):
    a.axhline(0, color='0.6', lw=.8); a.set_xlabel('r magnitude'); a.set_ylabel(t + '  ×10⁻³'); a.set_title('exposure mean removed', fontsize=9)
ax[0].set_ylim(-20, 11); ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig('figs/bf_mag.png', dpi=130)
