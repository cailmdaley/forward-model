"""r, the pairing ratio of the true-PSF arm, from twin/m_grid.py's three-arm scoring.

r = σ(stamp − true PSF) / σ(stamp − released), both tile-jackknife errors of the component-mean m, on the same 25
tiles, the same deletions and the same per-cut table (stamp + true PSF, fixed before scoring). Given at the control
cut (0.707, S/N 10) and as the ratio of the RMS errors over the plan's eight-cut grid.

Errors on r: each jackknife variance is (n−1)/n Σ u_i², u_i the deviation of deletion i's value from their mean, i.e.
tile i's influence. Resampling the 25 tiles with replacement (jointly for both differences and all cuts, 20,000 draws)
gives r's spread; a delete-one-tile jackknife of r over the same influences is reported beside it as a check.

usage: python r_analysis.py M_GRID_3ARM.json DELETIONS.npz M_GRID_TWIN.json OUTDIR
"""
import json, sys
import numpy as np

mg, dl, twin, OUT = sys.argv[1:5]
d = json.load(open(mg)); D = np.load(dl); tw = json.load(open(twin))
arms = list(D['arms']); K = list(D['keys']).index('mean')
iS, iT, iR = arms.index('stamp'), arms.index('true'), arms.index('released')
GRID8 = ['s0.707 n10', 's0.5 n10', 's0.4 n10', 's0.3 n10', 's0.707 n7', 's0.5 n7', 's0.4 n7', 's0.3 n7']
CTRL = 's0.707 n10'
N0, G6_TARGET, N_STAGED = 25, 1e-3, 126


def infl(c, x, y, k=K):
    a = D[c.replace(' ', '_')][:, x, k] - D[c.replace(' ', '_')][:, y, k]
    return a - a.mean()


n = len(infl(CTRL, iS, iT))
U = np.array([infl(c, iS, iT) for c in GRID8])    # stamp − true, [cut, tile]
V = np.array([infl(c, iS, iR) for c in GRID8])    # stamp − released
var = lambda u: (n - 1) / n * (u ** 2).sum(-1)


def ratios(U, V):
    su, sv = var(U), var(V)
    return np.sqrt(su[..., 0] / sv[..., 0]), np.sqrt(su.mean(-1) / sv.mean(-1))


r_ctrl, r_rms = ratios(U, V)
rng = np.random.default_rng(12)
idx = rng.integers(0, n, (20000, n))
Ub = U[:, idx].transpose(1, 0, 2); Vb = V[:, idx].transpose(1, 0, 2)
Ub = Ub - Ub.mean(-1, keepdims=True); Vb = Vb - Vb.mean(-1, keepdims=True)
bc, br = ratios(Ub, Vb)
jk_r = np.array([ratios(np.delete(U, i, -1), np.delete(V, i, -1)) for i in range(n)])
jkerr = lambda x: np.sqrt((n - 1) / n * ((x - x.mean()) ** 2).sum())

res = {'definition': 'r = jk sigma(stamp - true) / jk sigma(stamp - released), component mean, same table '
                     f'({d["table"]}), same {n} deletions',
       'r_control': dict(value=float(r_ctrl), boot_std=float(bc.std()), boot_16_84=np.percentile(bc, [16, 84]).tolist(),
                         jackknife_err=float(jkerr(jk_r[:, 0]))),
       'r_rms_8cuts': dict(value=float(r_rms), boot_std=float(br.std()), boot_16_84=np.percentile(br, [16, 84]).tolist(),
                           jackknife_err=float(jkerr(jk_r[:, 1])))}
# the step-3 gate, in the plan's terms
sig = float(max(res['r_control']['boot_std'], res['r_control']['jackknife_err']))
res['gate'] = dict(r_plus_1sigma=float(r_ctrl + sig), sigma_used=sig,
                   verdict=('step 3 justified (r + 1σ ≤ 0.6)' if r_ctrl + sig <= 0.6 else
                            'back to the orchestrator (0.6 < r + 1σ ≤ 0.8)' if r_ctrl + sig <= 0.8 else
                            'G6 at 1e-3 out of reach on staged fields (r + 1σ > 0.8)'))
# direct projections, needing no r: σ(stamp − true) at 25 tiles scaled to the 126 staged tiles
s_ctrl = d['cuts'][CTRL]['stamp-true']['mean'][1]
s_rms = np.sqrt(np.mean([d['cuts'][c]['stamp-true']['mean'][1] ** 2 for c in GRID8]))
f = np.sqrt(N0 / N_STAGED)
res['sigma_G6'] = dict(control_25=s_ctrl, rms8_25=float(s_rms), control_126=s_ctrl * f, rms8_126=float(s_rms * f))
# r against the plan's reference (the twin's both-arms table: 3.72e-3 at the control, 2.83e-3 RMS)
tw_ctrl = tw['cuts'][CTRL]['stamp-released']['mean'][1]
tw_rms = np.sqrt(np.mean([tw['cuts'][c]['stamp-released']['mean'][1] ** 2 for c in GRID8]))
res['r_vs_plan_reference'] = dict(control=s_ctrl / tw_ctrl, rms8=float(s_rms / tw_rms),
                                  plan_sigma_control=tw_ctrl, plan_sigma_rms8=float(tw_rms))
# per cut: m(true) and the paired differences, and r per cut
res['per_cut'] = {}
for j, c in enumerate(GRID8):
    o = d['cuts'][c]
    res['per_cut'][c] = {k: o[k] for k in ('true', 'stamp', 'released', 'stamp-true', 'released-true', 'stamp-released')}
    res['per_cut'][c]['r'] = float(np.sqrt(var(U[j]) / var(V[j])))
    res['per_cut'][c]['corr_stamp_true'] = float(np.corrcoef(D[c.replace(' ', '_')][:, iS, K],
                                                             D[c.replace(' ', '_')][:, iT, K])[0, 1])
# C1 rescoring check: the stamp arm's per-component errors on the eight-cut grid under the new table, beside the
# twin's (both-arms table for m(cut); each arm's own table for the within-arm change), as the plan computed them
rms = lambda a: float(np.sqrt((np.asarray(a) ** 2).mean()))


def c1(o, within):
    single = [o['cuts'][c]['stamp'][k][1] for c in GRID8 for k in ('m1', 'm2')]
    paired = [o['vs_ref_within_arm'][c][within][k][1] for c in GRID8 if c not in (CTRL, 's0.707 n7') for k in ('m1', 'm2')]
    paired7 = [o['vs_ref_within_arm'][c][within][k][1] for c in GRID8 if c != CTRL for k in ('m1', 'm2')]
    return dict(single_rms=rms(single), single_worst=max(single), paired_rms_6=rms(paired), paired_worst_7=max(paired7))


res['c1_rescore'] = {'new_table': c1(d, 'stamp'), 'twin_table': c1(tw, 'stamp'), 'within_table_new': d['within_table']}
json.dump(res, open(f'{OUT}/r_analysis.json', 'w'), indent=1)
print('C1 rescoring (stamp, per component, 1e-3, 25 tiles):')
for k, v in res['c1_rescore'].items():
    if isinstance(v, dict):
        print(f'   {k:10s}', '  '.join(f'{a} {1e3 * b:.2f}' for a, b in v.items()))

print(res['definition'])
for k in ('r_control', 'r_rms_8cuts'):
    v = res[k]; print(f"{k:12s} {v['value']:.3f}  boot ±{v['boot_std']:.3f} (16–84 {v['boot_16_84'][0]:.3f}–{v['boot_16_84'][1]:.3f})"
                      f"  jackknife ±{v['jackknife_err']:.3f}")
print('gate:', res['gate'])
print('sigma_G6 (1e-3): control %.2f -> %.2f at 126 tiles; RMS8 %.2f -> %.2f' %
      tuple(1e3 * res['sigma_G6'][k] for k in ('control_25', 'control_126', 'rms8_25', 'rms8_126')))
print('r vs the plan reference: control %.3f, RMS8 %.3f' % (res['r_vs_plan_reference']['control'], res['r_vs_plan_reference']['rms8']))
print(f"{'cut':11s} {'m(true)':>14s} {'stamp-true':>14s} {'released-true':>14s} {'stamp-released':>14s}   r    corr")
for c, o in res['per_cut'].items():
    f2 = lambda k: '%+6.1f ± %4.1f' % (1e3 * o[k]['mean'][0], 1e3 * o[k]['mean'][1])
    print(f"{c:11s} {f2('true')} {f2('stamp-true')} {f2('released-true')} {f2('stamp-released')}  {o['r']:.2f}  {o['corr_stamp_true']:+.2f}")

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
x = np.arange(len(GRID8))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for k, (arm, col) in enumerate([('released', '#c0504d'), ('stamp', '#4f81bd'), ('true', '#222222')]):
    m = np.array([[res['per_cut'][c][arm]['mean'][0], res['per_cut'][c][arm]['mean'][1]] for c in GRID8]) * 1e3
    ax[0].errorbar(x + (k - 1) * 0.15, m[:, 0], m[:, 1], fmt='o', color=col, label=arm, capsize=2)
ax[0].set_ylabel('m, component mean (×10⁻³)'); ax[0].set_title('m per cut, three arms, one table (stamp + true)')
for k, (pair, col) in enumerate([('stamp-true', '#4f81bd'), ('released-true', '#c0504d')]):
    m = np.array([[res['per_cut'][c][pair]['mean'][0], res['per_cut'][c][pair]['mean'][1]] for c in GRID8]) * 1e3
    ax[1].errorbar(x + (k - 0.5) * 0.2, m[:, 0], m[:, 1], fmt='o', color=col, label=pair, capsize=2)
ax[1].axhspan(-2, 2, color='#dddddd', zorder=0, label='G6 |m| < 2×10⁻³')
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_ylabel('paired Δm (×10⁻³)'); ax[1].set_title('Paired against the true PSF')
st = np.array([res['per_cut'][c]['stamp-true']['mean'][1] for c in GRID8]) * 1e3
sr = np.array([res['per_cut'][c]['stamp-released']['mean'][1] for c in GRID8]) * 1e3
ax[2].bar(x - 0.2, sr, 0.4, color='#c0504d', label='σ(stamp − released)')
ax[2].bar(x + 0.2, st, 0.4, color='#4f81bd', label='σ(stamp − true)')
for j, c in enumerate(GRID8):
    ax[2].text(x[j], max(st[j], sr[j]) + 0.1, f"r {res['per_cut'][c]['r']:.2f}", ha='center', fontsize=8)
ax[2].set_ylabel('paired jackknife error (×10⁻³)')
ax[2].set_title(f"r(control) {r_ctrl:.2f} ± {sig:.2f},  r(RMS) {r_rms:.2f}")
for a in ax:
    a.set_xticks(x); a.set_xticklabels([c.replace('s', 'T/Tpsf>').replace(' n', '\nS/N>') for c in GRID8], fontsize=7)
    a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/r_analysis.png', dpi=110)
print('wrote', OUT)
