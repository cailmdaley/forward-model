"""Depth figure: n_eff gained against the PSF-model improvement a looser size cut needs -> figs/depth.png"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = np.load('out/depth.npz'); SE, NE = D['SE'], D['NE']
Rc = D['SR']/np.maximum(D['N'], 1); I = Rc**2*D['W']; IL = Rc*D['LW']
base = (SE[:-1] >= 0.707 - 1e-6)[:, None] & (NE[:-1] >= 10)[None, :]; L0 = IL[base].sum()/I[base].sum()
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for nmin, c in ((10, '#1f6fb4'), (7, '#e76f51')):
    xs, ys, lab = [], [], []
    for smin in (0.707, 0.6, 0.5, 0.4, 0.3):
        sel = (SE[:-1] >= smin - 1e-6)[:, None] & (NE[:-1] >= nmin)[None, :]
        xs.append((IL[sel].sum()/I[sel].sum()/L0)**2); ys.append(I[sel].sum()/I[base].sum()); lab.append(smin)
    ax[0].plot(xs, ys, 'o-', color=c, label='S/N > %d' % nmin)
    for x_, y_, l in zip(xs, ys, lab): ax[0].annotate('s > %g' % l, (x_, y_), (4, -10), textcoords='offset points', fontsize=7.5, color=c)
ax[0].set_xlabel(r'PSF-model $\rho_1$ must fall by this factor' + '\n(leakage coefficient$^2$ relative to today)')
ax[0].set_ylabel(r'$n_{\rm eff}$ relative to today'); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title('What a looser size cut buys, and what it costs', fontsize=10)
j = np.arange(len(NE) - 1); r_snr = [D['SR'][4:, k].sum()/D['N'][4:, k].sum() for k in j]
ax[1].plot(np.sqrt(NE[:-1]*NE[1:]), r_snr, 'o-', color='0.3'); ax[1].set_xscale('log'); ax[1].axvline(10, color='#1f6fb4', ls=':')
ax[1].set_xlabel('S/N'); ax[1].set_ylabel('mean metacal response R'); ax[1].set_title('Below S/N 10 the response collapses', fontsize=10)
fig.tight_layout(); fig.savefig('figs/depth.png', dpi=130); print('ok')
