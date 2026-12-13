"""Figures from a score.py output: validation (sim vs real), error budget, and the size-cut translation.

  python fig_score.py SCORE.npz [NEXP] [CHROM.npz]

CHROM: score.py output for a run with correct colours (v3c_dcr). Its poly_true minus poly_true_col is the chromatic
term, drawn as its own row; SCORE's models without a colour term are then replaced by their colour-term versions,
since a run with inverted colours (v2) has the wrong chromatic term.
"""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z = np.load(sys.argv[1], allow_pickle=True); NEXP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
CH = np.load(sys.argv[3], allow_pickle=True) if len(sys.argv) > 3 else None


def chrom(q, k):
    """Chromatic term at scale k: the noiseless fit without minus with a colour term, correct colours."""
    a, b = f'poly_true_{q}_{k}', f'poly_true_col_{q}_{k}'
    return CH[a] - CH[b], np.hypot(CH[a + '_err'], CH[b + '_err'])
B = z['bins'] / 60; th = np.sqrt(B[1:] * B[:-1])
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600', magenta='#ee7fac', green='#008a17',
         violet='#6a4ce2', ink='#1f2328', mute='#6b7280', grid='#eceef1')
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#c8ccd2', 'axes.labelcolor': C['ink'],
                     'xtick.color': C['mute'], 'ytick.color': C['mute']})
nexp = len(z['val'])


def style(ax):
    ax.grid(color=C['grid'], lw=0.8); ax.spines[['top', 'right']].set_visible(False); ax.set_xscale('log')


# 1. validation: raw and residual star-e correlation, real vs sim
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150)
for ax, (a, b, title) in zip(axs, (('raw_real', 'raw_sim', 'star ellipticity correlation, raw'),
                                   ('res_real', 'res_sim', 'after a per-CCD quadratic (held-out stars)'))):
    for k, c, lab, dx in ((a, C['ink'], 'real UNIONS stars', 0.97), (b, C['blue'], 'simulated twin', 1.03)):
        ax.errorbar(th * dx, z['val_' + k], z['val_' + k + '_err'], color=c, marker='o', ms=4, lw=1.5, capsize=0,
                    label=lab)
    if a == 'res_real':
        ax.errorbar(th, z['val_psfex_real'], z['val_psfex_real_err'], color=C['orange'], marker='s', ms=3.5, lw=1,
                    capsize=0, label='real, PSFEx residual')
        ax.set_yscale('symlog', linthresh=1e-6)
    ax.axhline(0, color=C['mute'], lw=0.8); style(ax)
    ax.set_xlabel('separation (arcmin)'); ax.set_title(title, loc='left', fontsize=9.5, color=C['ink'])
axs[0].set_ylabel(r'$\langle \delta g\,\delta g\rangle$ (summed over components)')
axs[1].legend(frameon=False, fontsize=8)
fig.suptitle('The twins reproduce the real star pattern (%d exposures, jackknife errors)' % nexp, x=0.01, ha='left',
             fontsize=10.5, color=C['ink'])
fig.tight_layout(); fig.savefig('figs/validation.png')

# 2. error budget: <dg dg> at galaxy points per model and scale
models = [('instr_mean', 'ignore the atmosphere\'s field pattern'), ('thin25', 'per-CCD quadratic, 25% of stars'),
          ('thin50', 'per-CCD quadratic, 50% of stars'), ('poly_noisy', 'per-CCD quadratic, all stars (as UNIONS)'),
          ('oracle_noisy', 'instrument known exactly + noisy stars'), ('poly_true', 'per-CCD quadratic, noiseless stars'),
          ('dense', 'quadratic on unlimited stars'), ('oracle_dense', 'instrument exact + unlimited stars')]
if CH is not None:
    cm = {'poly_noisy': 'poly_col', 'poly_true': 'poly_true_col'}
    models = [(cm[m], l.replace('quadratic,', 'quadratic + colour term,')) if m in cm else (m, l) for m, l in models] + [('chrom', 'chromatic term alone (no colour term)')]
val = lambda m, q, k: chrom(q, k) if m == 'chrom' else (z[f'{m}_{q}_{k}'], z[f'{m}_{q}_{k}_err'])
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
for ax, q, lab in zip(axs, ('e', 'T'), (r'$\langle\delta g\,\delta g\rangle$', r'$\langle\delta T/T\;\delta T/T\rangle$')):
    y = np.arange(len(models))
    for j, (k, c) in enumerate((('1-5', C['blue']), ('10-60', C['orange']))):
        v, e = np.array([val(m, q, k) for m, _ in models]).T
        det = v >= 2 * e
        yy = y + (j - 0.5) * 0.25
        ax.errorbar(v[det], yy[det], xerr=e[det], fmt='o', color=c, ms=5, capsize=0, label=k + "'")
        ul = np.maximum(v, 0) + 2 * e
        ax.plot(ul[~det], yy[~det], ls='none', marker='<', color=c, ms=6, alpha=0.75)
    ax.set_xscale('log'); ax.grid(axis='x', color=C['grid']); ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(lab + ' at galaxy points, one exposure')
axs[0].set_yticks(y); axs[0].set_yticklabels([l for _, l in models], fontsize=8.5); axs[0].set_ylim(len(models) - 0.5, -0.95)
axs[0].axvline(2.6e-8, color=C['mute'], ls=':', lw=1)
axs[0].text(2.9e-8, -0.55, 'Euclid PSF-ellipticity allocation', fontsize=7, color=C['mute'], va='bottom')
axs[1].axvline(4.8e-4 ** 2, color=C['mute'], ls=':', lw=1)
axs[1].text(4.8e-4 ** 2 * 1.12, -0.55, 'Euclid size allocation', fontsize=7, color=C['mute'], va='bottom')
axs[1].legend(frameon=False, fontsize=8, title='scale', title_fontsize=8, loc='lower right')
fig.suptitle('Where the PSF-model error comes from (%d simulated exposures; triangles = 2σ upper limits)' % nexp,
             x=0.01, ha='left', fontsize=10.5, color=C['ink'])
fig.tight_layout(); fig.savefig('figs/budget.png')

# 3. size cut: rms additive shear per component, sqrt(xi_add/2), vs T_gal/T_PSF, at 10-60'
X = np.geomspace(0.1, 4, 60)
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
lines = (('poly_noisy', C['blue'], 'per-CCD quadratic, as UNIONS'), ('poly_true', C['aqua'], 'noiseless stars'),
         ('oracle_dense', C['violet'], 'instrument exact, unlimited stars'))
if CH is not None:     # as UNIONS = colour-term model plus the chromatic term it leaves out
    lines = (('poly_col+chrom', C['blue'], 'per-CCD quadratic, as UNIONS'), ('poly_col', C['orange'], '… with a colour term'),
             ('poly_true_col', C['aqua'], '… and noiseless stars (= the instrument-exact floor)'))


def total(m, k):
    if m.endswith('+chrom'):
        (a, ae), (b, be) = val(m[:-6], 'e', k), chrom('e', k)
        return a + b, np.hypot(ae, be)
    return val(m, 'e', k)


for m, c, lab in lines:
    for k, ls in (('1-5', '-'), ('10-60', (0, (4, 2)) if m.startswith('poly_') else (0, (1.5, 1.5)))):
        t, te = total(m, k); v = max(t, 2 * te)
        ax.plot(X, np.sqrt(v / 2 / NEXP) / X, color=c, ls=ls, lw=2 if k == '1-5' else 1.4,
                label=lab if k == '1-5' else None)
ax.axhspan(7e-5, 1.9e-4, color=C['orange'], alpha=0.12, lw=0)
ax.text(3.9, 1.2e-4, 'Roman additive\nrequirement band', fontsize=7.5, color=C['ink'], ha='right', va='center')
ax.axvline(0.77, color=C['mute'], ls=':', lw=1); ax.text(0.79, 1.4e-2, 'v2 cut', fontsize=8, color=C['mute'], va='top')
ax.axvline(0.33, color=C['mute'], ls=':', lw=1)
ax.text(0.34, 1.4e-2, 'reconv. T/T$_{PSF}$\n= 0.3', fontsize=8, color=C['mute'], va='top')
ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(color=C['grid']); ax.spines[['top', 'right']].set_visible(False)
ax.set_xlabel(r'galaxy size $T_{gal}/T_{PSF,orig}$'); ax.set_ylabel('rms additive shear per component')
ax.set_ylim(5e-6, 2e-2)
ax.legend(frameon=False, fontsize=8, loc='lower left', title="solid 1-5', dashed 10-60' (upper limits where unresolved)",
          title_fontsize=7.5)
ax.set_title('PSF-model error turned into shear by metacal: one epoch (independent parts fall as 1/√N$_{exp}$)', loc='left', fontsize=10,
             color=C['ink'])
fig.tight_layout(); fig.savefig('figs/sizecut.png')
print('wrote figs/validation.png figs/budget.png figs/sizecut.png')
