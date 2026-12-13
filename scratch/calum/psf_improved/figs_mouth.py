"""Galaxy-mouth figure for the tapestry: leakage per branch, and the stamp's PSF-size effect by galaxy magnitude (g2c25)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = '/project/6001537/cmurray/psf_improved/out/'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
G = json.load(open(D + 'mouth/g2c25.json'))['galaxies']
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
br = ['released', 'stamp', 'released+size0.4', 'stamp+size0.4', 'released+size0.3', 'stamp+size0.3']
for k, b in enumerate(br):
    c = '#efb118' if 'stamp' in b else '#4269d0'
    axs[0].errorbar(k, G[b]['alpha'][0], G[b]['alpha'][1], fmt='o', color=c, capsize=3)
    axs[0].annotate('n_eff %.1f' % G[b]['n_eff_ivar_per_arcmin2_nominal'], (k, G[b]['alpha'][0] + G[b]['alpha'][1] + .006), ha='center', fontsize=7.5, color='0.35')
axs[0].axhline(0, color='0.5', lw=.8); axs[0].set_xticks(range(len(br)), [b.replace('+', '\n+') for b in br], fontsize=8)
axs[0].set_ylabel('PSF leakage alpha'); axs[0].set_title('g2c25, 25 tiles: leakage per branch (jackknife)', fontsize=9.5)
mags = list(G['stamp']['by_mag']); x = np.arange(len(mags))
dm = np.array([G['stamp']['by_mag'][m]['vs_ref']['delta_m_PSF'] for m in mags]); dt = [G['stamp']['by_mag'][m]['vs_ref']['dTp_over_Tp'][0] for m in mags]
axs[1].bar(x - .2, 100 * np.array(dt), .38, color='#efb118', label='PSF size change at galaxies (%)')
axs[1].bar(x + .2, 100 * dm[:, 0], .38, color='#d62728', label='implied Delta m_PSF (%)')
axs[1].axhline(0, color='0.5', lw=.8); axs[1].set_xticks(x, [m.replace('r', 'r ') for m in mags], fontsize=8)
axs[1].set_title('stamp minus released, by galaxy magnitude', fontsize=9.5); axs[1].set_ylim(-0.72, 0.02); axs[1].legend(frameon=False, fontsize=8, loc='lower center', ncol=2); axs[1].set_ylabel('%')
fig.tight_layout(); fig.savefig(D + 'fig/mouth_g2c25.png', dpi=160); print('ok')
