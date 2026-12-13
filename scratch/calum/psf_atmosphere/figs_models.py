"""Model comparison on held-out stars -> figs/models.png (reads out/score_gp.npz)"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Z = np.load('out/score_gp.npz'); names = list(Z['names'])
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
def get(sub, key, nm): v = Z['%s|%s' % (sub, key)]; j = names.index(nm); return v[0][j], v[1][j]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
models = [('PX', 'PSFEx (production)', '#444444'), ('C2', 'per-CCD quadratic', '#bbbbbb'), ('IN+GP', 'whole-field GP', '#e9c46a'),
          ('NB3', 'GP + per-CCD terms + 6 neighbours', '#1f6fb4'), ('NB4', '… + survey within-CCD modes', '#2a9d8f'),
          ('FP', 'PSFEx + MegaCam fp6 correction', '#d1495b'), ('MIX4', 'mean of PSFEx and the GP', '#7b2cbf')]
bands = ['xi+ 0.4-1', 'xi+ 1-5', 'xtt 0.4-1']
for ib, b in enumerate(bands):
    for im, (k, lab, c) in enumerate(models):
        key = k if k in ('PX', 'FP') else k + '_1'
        try: v, e = get('all', key, b)
        except KeyError: continue
        ax[ib].bar(im, v, yerr=e, color=c, label=lab)
    ax[ib].set_xticks([]); ax[ib].set_title((r'$\xi_+$ (ellipticity)' if b[:3] == 'xi+' else r'$\xi_{tt}$ (size)') + ' of the residual, %s′' % b[4:].replace('-', '–'), fontsize=10); ax[ib].axhline(0, color='k', lw=0.5)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8.5, loc='lower center', ncol=4)
ax[2].set_ylim(0, 2.3e-4); ax[2].text(1, 2.2e-4, 'off scale: 6.2e-4', ha='center', va='top', fontsize=7.5, rotation=90)
fig.suptitle('Held-out stars, 140 exposures, all training stars (errors: bootstrap over exposures)', fontsize=10)
fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig('figs/models.png', dpi=130); plt.close(fig)
# thinning
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, lab, c in [m for m in models if m[0] in ('C2', 'IN+GP', 'NB3', 'NB4')]:
    for ia, b in enumerate(('xi+ 1-5', 'mse e1')):
        ys, es = [], []
        for fr in ('1', '0.25', '0.1'):
            try: v, e = get('all', '%s_%s' % (k, fr), b)
            except KeyError: v, e = np.nan, np.nan
            ys.append(v); es.append(e)
        ax[ia].errorbar([1, 0.25, 0.1], ys, es, marker='o', color=c, label=lab, capsize=2)
for ia, b in enumerate(('xi+ 1-5', 'mse e1')):
    v, e = get('all', 'PX', b); ax[ia].axhline(v, color='#444444', ls='--', lw=1, label='PSFEx, all stars')
    ax[ia].set_xscale('log'); ax[ia].set_yscale('log'); ax[ia].set_xlabel('fraction of training stars kept')
ax[0].set_ylabel(r'$\xi_+$ of the residual, 1–5′'); ax[1].set_ylabel(r'mean squared $e_1$ residual (incl. star noise)')
ax[0].legend(frameon=False, fontsize=7.5); ax[0].invert_xaxis(); ax[1].invert_xaxis()
fig.suptitle('With fewer stars: a physical model degrades slowly, per-CCD polynomials collapse', fontsize=10)
fig.tight_layout(); fig.savefig('figs/thinning.png', dpi=130); print('ok')
