"""Star-stage figures for the tapestry: the waterfall verdicts and where each model sits by magnitude."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = '/project/6001537/cmurray/psf_improved/out/'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
S = json.load(open(D + 'stack_score2.json'))['sets']['R_hi']
V = ['S', 'X', 'XC', 'G', 'SXCG', 'SXCN']
lab = {'S': 'static chip\ntemplate', 'X': 'exposure\noffset', 'XC': '+ per-CCD\noffsets', 'G': 'GP alone', 'SXCG': 'template+offsets\n+GP', 'SXCN': 'template+offsets\n+night GP'}
fig, ax = plt.subplots(figsize=(8, 3.6))
for k, (B, c) in enumerate([('r1', '#4269d0'), ('p07Ap', '#efb118')]):
    y = [S[B + '+' + v]['vs'][B]['V_ratio'] for v in V]; e = [S[B + '+' + v]['vs'][B]['V_ratio_sd'] for v in V]
    ax.errorbar(np.arange(len(V)) + (k - .5) * .18, y, e, fmt='o', color=c, capsize=3, label={'r1': 'on the released model (r1)', 'p07Ap': 'on the 0.7 px refit (p07Ap)'}[B])
ax.axhline(1, color='0.5', lw=.8); ax.set_xticks(range(len(V)), [lab[v] for v in V], fontsize=8.5)
ax.set_ylabel('V / V(base)  (lower is better)'); ax.legend(frameon=False, fontsize=8.5, loc='upper left')
ax.set_title('Same-CCD residual variance of held-out bright stars, 140 exposures', fontsize=10)
fig.tight_layout(); fig.savefig(D + 'fig/waterfall.png', dpi=160)

M = json.load(open(D + 'size_by_mag2.json'))['models']; mb = [18, 19, 20, 21]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
for mo, c, ls in [('r1_cen', '#ff725c', '--'), ('r1', '#4269d0', '-'), ('p07Ap', '#efb118', '-')]:
    for ax, sp, t in [(axs[0], 'all', 'all stars'), (axs[1], None, 'by seeing third (r1 at position)'), (axs[2], None, 'by colour half')]:
        if sp:
            a = np.array([x if x else [np.nan] * 3 for x in M[mo][sp]['pct']]); ax.errorbar(mb, a[:, 0], a[:, 1], color=c, ls=ls, marker='o', capsize=2, label={'r1_cen': 'released, centred (as galaxies)', 'r1': 'released, at position', 'p07Ap': '0.7 px refit, at position'}[mo])
        ax.set_title(t, fontsize=9.5)
for sp, c in [('see0', '#9ecae1'), ('see1', '#4292c6'), ('see2', '#08306b')]:
    a = np.array(M['r1'][sp]['pct']); axs[1].errorbar(mb, a[:, 0], a[:, 1], color=c, marker='o', capsize=2, label={'see0': 'best seeing', 'see1': 'middle', 'see2': 'worst'}[sp])
for sp, c in [('col_blue', '#4269d0'), ('col_red', '#d62728')]:
    for mo, ls in [('r1', '-'), ('r1_cen', '--')]:
        a = np.array(M[mo][sp]['pct']); axs[2].errorbar(mb, a[:, 0], a[:, 1], color=c, ls=ls, marker='o', capsize=2, label=('blue' if 'blue' in sp else 'red') + (' (g-i<1.76)' if 'blue' in sp else ' (g-i>1.76)') + (', centred' if mo == 'r1_cen' else ', at position'))
for ax in axs:
    ax.axhline(0, color='0.5', lw=.8); ax.set_xlabel('r magnitude'); ax.set_xticks(mb); ax.legend(frameon=False, fontsize=7.5)
axs[0].set_ylabel('star minus model size  (% of T)')
fig.tight_layout(); fig.savefig(D + 'fig/size_by_mag.png', dpi=160)
print('ok')
