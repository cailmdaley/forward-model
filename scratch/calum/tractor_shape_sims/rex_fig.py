"""Figure for the two-sided REX edge: rex_analyse.py's summary and jobs, beside boundary_consequence.py's factors.

    python rex_fig.py rex/an boundary/cons/boundary_consequence.json OUT.png
"""
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from analyse import INK, INK2, GRID

an = sys.argv[1]
S = json.load(open(f'{an}/rex_summary.json'))
J = pd.read_csv(f'{an}/jobs.csv')
old = json.load(open(sys.argv[2]))['f_catalogue']
RMID = [3.0, 4.5, 5.5, 6.5, 7.75, 9.5]
ZC = {0: '#3b6ea8', 1: '#c98a1b', 2: '#b23a48'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))

a = ax[0]
for z in (0, 1, 2):
    ks = [f'z{z}_s{s}' for s in range(6)]
    f = np.array([S['cells'][k]['f'][0] for k in ks]) - 1
    e = np.array([S['cells'][k]['f'][1] for k in ks])
    a.errorbar(np.array(RMID) * (1 + 0.02 * (z - 1)), f, e, fmt='o', color=ZC[z], ms=4, capsize=2, label=f'z{z}: HST, both sides')
    a.plot(RMID, [old[k] - 1 for k in ks], '--', color=ZC[z], lw=1, alpha=0.8)
a.plot([], [], '--', color=INK2, lw=1, label='earlier: one-sided catalogue')
a.set_yscale('log'); a.set_ylim(0.02, 4)
a.set_xlabel('R (kpc, SHAPE_R)'); a.set_ylabel('f − 1  (catalogue response / no selection − 1)')
a.set_title('Selection factor on the disc-class response', color=INK, fontsize=9.5)
a.legend(fontsize=7, frameon=False); a.grid(color=GRID, lw=0.6)

a = ax[1]
for z in (0, 1, 2):
    ks = [f'z{z}_s{s}' for s in range(6)]
    sin = [S['cells'][k]['S_in'][0] for k in ks]
    sie = [S['cells'][k]['S_in'][1] for k in ks]
    cat = [S['catalogue'][k]['R_S_two_sided'] for k in ks]
    a.errorbar(cat, sin, sie, fmt='o', color=ZC[z], ms=4, capsize=2, label=f'z{z}')
lim = [0.01, 3]
a.plot(lim, lim, color=INK2, lw=0.8)
a.plot(lim, np.array(lim) / 2, ':', color=INK2, lw=0.8)
a.text(0.6, 0.22, 'half', color=INK2, fontsize=7)
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel('catalogue edge density R_S (two-sided)'); a.set_ylabel('S_in: REX galaxies sheared into the class')
a.set_title('Inflow from REX, sims against the catalogue', color=INK, fontsize=9.5)
a.legend(fontsize=7, frameon=False); a.grid(color=GRID, lw=0.6)

a = ax[2]
X = J[J.accepted.astype(bool) & (J.cls == 'rex')].copy()
for c in ('inp0', 'inm0'):
    X[c] = X[c].astype(str) == 'True'
ent = np.concatenate([X.cp0[X.inp0].to_numpy(), -X.cm0[X.inm0].to_numpy()])
a.hist(ent, bins=np.linspace(-0.4, 0.4, 41), color='#3b6ea8', alpha=0.85)
a.axvline(0, color=INK2, lw=0.8)
a.set_xlabel('e along the shear of a REX entrant (signed by g)')
a.set_ylabel('entries (dir 0, g = ±0.02)')
a.set_title(f"Entrants: median {np.median(ent):+.3f}, {np.mean(ent > 0):.0%} aligned with the shear", color=INK, fontsize=9.5)
a.grid(color=GRID, lw=0.6)
fig.tight_layout()
fig.savefig(sys.argv[3], dpi=150)
print('wrote', sys.argv[3])
