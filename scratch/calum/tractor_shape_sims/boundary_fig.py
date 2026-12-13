"""Figure for the EXP/SER boundary finding: census pulls, the jump term, the REX selection response.

    python boundary_fig.py census.parquet boundary_summary.json OUT.png rex_catalogue.json
"""
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
import analyse as A

A.style()
ZC = ['#257de0', '#f47230', '#00b894']
C = pd.read_parquet(sys.argv[1])
C = C[C.join_ok & (C.structure == 'disc') & C.s.between(1, 4)].copy()
d = C.m_ser + 25
C['pull'] = (d - 25) / np.sqrt(2 * (1 + 2 * np.clip(d, 0, None)))
S = json.load(open(sys.argv[2]))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))

a = ax[0]
bins = np.linspace(-5, 10, 61)
a.axvspan(-2, 2, color='#e7e7e7', lw=0, zorder=0)
for z in (0, 1, 2):
    p = C.pull[C.z_bin == z].clip(-5, 10)
    a.hist(p[(p > -5) & (p < 10)], bins, histtype='step', weights=np.full(((p > -5) & (p < 10)).sum(), 1 / len(p) / (bins[1] - bins[0])),
           color=ZC[z], lw=1.8, label=f'z{z}: {100 * (p.abs() < 2).mean():.0f}% within 2σ; {100 * (p >= 10).mean():.0f}% beyond 10σ')
a.axvline(0, color=A.INK, lw=0.8)
a.set_xlabel('(d − 25) / σ_d,   d = χ²_SER − χ²_EXP|DEV')
a.set_ylabel('fraction per unit pull')
a.set_title('LSx blue discs, 4–8.5 kpc: distance from the SER switch')
a.legend(loc='upper right', fontsize=7.5)
a.text(0.2, 0.004, 'SER →', color=A.INK2, fontsize=8)
a.text(-0.2, 0.004, '← EXP', color=A.INK2, fontsize=8, ha='right')
a.set_ylim(0, a.get_ylim()[1] * 1.25)

a = ax[1]
mb = S['ser_by_noiseless_margin']
order = ['(-inf, -20.0]', '(-20.0, -10.0]', '(-10.0, -3.0]', '(-3.0, 3.0]', '(3.0, 10.0]', '(10.0, 30.0]', '(30.0, 100.0]', '(100.0, inf]']
xs = np.arange(len(order))
v = np.array([mb[o]['diff'] for o in order]) * 100
pr = np.array([mb[o]['pred'] for o in order]) * 100
a.axhline(0, color=A.INK, lw=0.8)
a.errorbar(xs, v[:, 0], v[:, 1], fmt='o', color=ZC[0], ms=6, capsize=0, label='R(chosen type) − R(type frozen)')
a.plot(xs + 0.18, pr[:, 0], 'o', mfc='none', color=A.INK2, ms=6, label='predicted: dP_SER/dγ × (e_SER − e_EXP)')
for k, (t, c) in enumerate((('bd10', '#6a4ce2'), ('twist30', '#191919'))):
    q = S['by_truth'][t]['diff']
    a.errorbar(len(order) + 0.6 + k * 0.6, 100 * q[0], 100 * q[1], fmt='s', color=c, ms=6, capsize=0)
    a.text(len(order) + 0.6 + k * 0.6, -0.12 - 0.08 * k, t, ha='center', fontsize=7.5, color=A.INK2)
a.set_xticks(list(xs) + [len(order) + 0.6, len(order) + 1.2])
a.set_xticklabels(['<−20', '−20…−10', '−10…−3', '±3', '3…10', '10…30', '30…100', '>100', '', ''], rotation=35, fontsize=7.5)
a.set_xlabel('noiseless margin − 25 (Sérsic truths)')
a.set_ylabel('response change (%)')
a.set_ylim(-0.6, 0.6)
a.set_title('EXP↔SER flips: scatter, no bias')
a.legend(loc='lower left', fontsize=7.5)

a = ax[2]
RC = json.load(open(sys.argv[4]))['cells']
lab = []
for z in (0, 1, 2):
    for s in range(0, 6):
        x = len(lab) + z
        lab.append((x, f'{A.R_EDGES[s - 1]:g}–{A.R_EDGES[s]:g}' if s > 0 else '<4'))
        c = RC[f'z{z}_s{s}']
        a.errorbar(x + 0.15, c['R_S_0.2'], c['err_0p2'], fmt='o', mfc='white', color=ZC[z], ms=6, capsize=0)
        k = f'z{z}_s{s}'
        if k in S['ser_rand_by_cell']:
            v = S['ser_rand_by_cell'][k]['S_rex']
            a.errorbar(x - 0.15, v[0], v[1], fmt='o', color=ZC[z], ms=6, capsize=0)
    a.text(len(lab) + z - 3.5, -0.1, f'z{z}', color=ZC[z], ha='center', fontweight='bold')
a.plot([], [], 'o', color=A.INK2, label='image sims (catalogue response − frozen)')
a.plot([], [], 'o', mfc='white', color=A.INK2, label='catalogue DCHISQ density at the edge')
a.set_xticks([x for x, _ in lab])
a.set_xticklabels([t for _, t in lab], rotation=60, fontsize=7)
a.axhline(0, color=A.INK, lw=0.8)
a.set_ylim(-0.15, None)
a.set_xlabel('size cell (kpc)')
a.set_ylabel('selection response from the REX edge')
a.set_title('REX edge: lensing-like stretches pull discs in')
a.legend(loc='upper left', fontsize=7.5)
fig.tight_layout()
fig.savefig(sys.argv[3])
print('wrote', sys.argv[3])
