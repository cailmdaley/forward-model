"""Figure for the z_C / z_L test: where small and large CANDELS truths are read against the exp disc, per
truth set and LSx bin, and the location model's chi-squared with each set's per-bin kernels.

    python candels_zc_zl_fig.py <zc_zl.json> <out.png> name=<analysis dir> ...
"""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analyse as A

LAB = dict(sf='first set: z$_C$ 0.44–1.29, by bin', s125='matched stretch: z$_C$ 0.45 / 0.63 / 0.83',
           zc08='same galaxies, z$_C$ 0.8, in every bin')
COL = dict(sf='#9aa3ad', s125='#257de0', zc08='#f47230')

if __name__ == '__main__':
    d = json.load(open(sys.argv[1]))
    A.style()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, Y, title in ((axs[0], 'dln_small', 'small galaxies (res ≤ 1)'), (axs[1], 'tilt', 'large (res ≥ 2) minus small')):
        for j, s in enumerate(('sf', 's125', 'zc08')):
            b = d[Y]['by_set_bin']
            x = np.array([0.132, 0.263, 0.417]) + 0.012 * (j - 1)
            m = [100 * b[f'{s}/z{k}']['mean'] for k in range(3)]
            e = [100 * b[f'{s}/z{k}']['sem'] for k in range(3)]
            ax.errorbar(x, m, yerr=e, color=COL[s], marker='o', ms=6, lw=2, capsize=3, label=LAB[s])
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks([0.132, 0.263, 0.417], ['z0\n0.13', 'z1\n0.26', 'z2\n0.42'])
        ax.set_xlabel('LSx bin, z$_L$')
        ax.set_title(title, fontsize=11)
    axs[0].set_ylabel('Δ ln a$_K$ against the exp disc (%)')
    axs[1].set_ylabel('Δ ln a$_K$(large) − Δ ln a$_K$(small) (%)')
    axs[0].legend(fontsize=8, loc='lower left')
    # chi-squared: size and location, per-bin kernels, each set
    rows = []
    for arg in sys.argv[3:]:
        name, path = arg.split('=', 1)
        cs = json.load(open(f'{path}/candels_summary.json'))['consequence']
        c = cs['multi_perz']
        rows.append((name, c['size'], c['location']))
    c = cs['exp_q50_subgrid']
    rows.append(('exp', c['size'], c['location']))
    y = np.arange(len(rows))[::-1]
    for yy, (name, sz, lo) in zip(y, rows):
        axs[2].plot([sz, lo], [yy, yy], color='#c9c9c9', lw=3, zorder=1)
        axs[2].scatter([sz], [yy], color='#1b4f8f', s=60, zorder=2, label='physical size' if yy == y[0] else None)
        axs[2].scatter([lo], [yy], color=COL.get(name, '#6aabf1'), s=60, marker='s', zorder=2,
                       label='radius within the galaxy' if yy == y[0] else None)
        axs[2].text(lo + 1.5, yy, f'Δχ² {lo - sz:.1f}', va='center', fontsize=9)
    axs[2].set_yticks(y, [dict(sf='first set', s125='matched stretch', zc08='same galaxies', exp='exp disc q 0.5').get(r[0], r[0]) for r in rows])
    axs[2].set_xlabel('χ² (16 dof), kernel per z bin')
    axs[2].set_xlim(40, 100)
    axs[2].legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=150)
    print(sys.argv[2])
