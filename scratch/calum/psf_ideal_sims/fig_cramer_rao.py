"""Figure: fraction of a galaxy's shear information kept, against size, ground vs space (out/cramer_rao.npz)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z = np.load('out/cramer_rao.npz'); r = z['hlr']; R = lambda k: z[k][:, 0] / z['ideal'][:, 0]
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'ink': '#1f2328', 'mute': '#6b7280'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#c8ccd2', 'axes.labelcolor': C['ink'],
                     'xtick.color': C['mute'], 'ytick.color': C['mute']})
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
ax.fill_between(r, R('unions_bad'), R('unions_good'), color=C['blue'], alpha=0.15, lw=0)
ax.plot(r, R('unions_med'), color=C['blue'], lw=2)
ax.plot(r, R('unions_fine'), color=C['blue'], lw=1.2, ls=(0, (3, 2)))
ax.plot(r, R('euclid_vis'), color=C['orange'], lw=2)
ax.plot(r, R('roman_h_dith'), color=C['aqua'], lw=2)
cut = 0.32   # hlr of an exponential at T/T_PSF = 0.707 for the median PSF
ax.axvline(cut, color=C['mute'], lw=1, ls=':')
ax.text(cut * 1.03, 0.93, 'UNIONS v2 cut\nT/T$_{PSF}$ = 0.707', color=C['mute'], fontsize=8, va='top')
for k, lab, c, dy in (('unions_med', 'UNIONS r, median seeing 0.58″\n(band: 0.53–0.68″)', C['blue'], -0.02),
                      ('euclid_vis', 'Euclid VIS', C['orange'], 0.025), ('roman_h_dith', 'Roman H, dithered', C['aqua'], -0.03)):
    ax.text(r[-1] * 1.04, R(k)[-1] + dy, lab, color=C['ink'], fontsize=8, va='center')
ax.text(0.62, 0.21, '0.05″ pixels (dashed):\nalmost identical', color=C['mute'], fontsize=8)
ax.set_xscale('log'); ax.set_xlim(0.05, 1.3); ax.set_ylim(0, 1)
ax.set_xticks([0.05, 0.1, 0.2, 0.3, 0.5, 1.0]); ax.set_xticklabels(['0.05', '0.1', '0.2', '0.3', '0.5', '1'])
ax.set_xlabel('galaxy half-light radius (arcsec, exponential)')
ax.set_ylabel('fraction of shear information kept')
ax.grid(axis='y', color='#eceef1', lw=0.8); ax.spines[['top', 'right']].set_visible(False)
ax.set_title('Seeing, not pixels, is what ground loses: Cramér–Rao, equal depth', loc='left', fontsize=10, color=C['ink'])
fig.subplots_adjust(right=0.74)
fig.savefig('figs/cramer_rao.png')
