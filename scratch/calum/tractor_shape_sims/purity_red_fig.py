"""Figure for the red class make-up: what DR10 calls quiescent galaxies by GALFIT n and q, the disc and S0-like share
of the red spheroid class per |e| tercile and size group, and the elongated third's deficit against the share needed.

    python purity_red_fig.py OUTDIR(purity_red_analyse) out.png census_red.parquet
"""
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLS = [('rex', 'REX', '#9aa0a6'), ('disc', 'disc', '#3b78c2'), ('intermediate', 'intermediate', '#e0a43a'),
       ('spheroid', 'spheroid', '#b8433b')]
ZC = ['#4c9be8', '#3a7d44', '#b5562b']
TN = {0: 'round', 1: 'mid', 2: 'elongated'}


def main(d, out, census):
    C = pd.read_csv(f'{d}/confusion.csv')
    C = C[C.fit.astype(str) == '0']
    M = pd.read_csv(f'{d}/makeup.csv')
    E = pd.read_csv(f'{d}/elongated_deficit.csv')
    K = pd.read_csv(f'{d}/consequence_pieces.csv')
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
    a = ax[0]
    x, labels, pos = 0, [], []
    for h in ('D', 'I', 'B'):
        for q in ('q<0.45', '0.45-0.7', 'q>0.7'):
            r = C[(C.hcls == h) & (C.qbin == q)]
            if len(r):
                r = r.iloc[0]
                b = 0
                for k, lab, col in CLS:
                    a.bar(x, r[k], bottom=b, color=col, width=0.8, label=lab if not labels else None)
                    b += r[k]
                a.text(x, 1.01, f'{int(r.n_truth)}', ha='center', fontsize=6.5, color='#555')
            labels.append(q.replace('0.45-0.7', '.45–.7').replace('q', ''))
            pos.append(x)
            x += 1
        x += 0.6
    a.set_xticks(pos, labels, fontsize=7)
    for p, t in zip((1, 4.6, 8.2), ('HST disc (n<1.5)', 'n 1.5–2.5', 'n ≥ 2.5')):
        a.text(p, 1.07, t, ha='center', fontsize=8.5)
    a.set_ylim(0, 1.13)
    a.set_ylabel('share of DR10 fits')
    a.set_title('(a) red HST truths: DR10 class by GALFIT n and true q', fontsize=9.5, loc='left', pad=18)
    a.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
    # (b) validation: spheroid share against res, real census against the sims and ideal n = 4 profiles
    a = ax[1]
    sys.path.insert(0, '.')
    RB = [0, 0.7, 1.0, 1.4, 2.8, 9]
    xc = np.sqrt(np.array(RB[1:]) * np.array([0.35] + RB[1:-1]))
    Cn = pd.read_parquet(census)
    Cn['cls'] = np.where(Cn.TYPE == 'REX', 'rex', Cn.structure)
    Jb = pd.read_csv(f'{d}/jobs.csv')
    for z in (0, 1, 2):
        c = Cn[Cn.z_bin == z]
        a.plot(xc, c.groupby(pd.cut(c.res, RB), observed=False).cls.apply(lambda x: (x == 'spheroid').mean()), 'o-', color=ZC[z], label=f'z{z} LSx red census')
        j = Jb[Jb.z == z].assign(sph=lambda t: (t.cls_0 == 'spheroid') * t.wj)
        g = j.groupby(pd.cut(j.res, RB), observed=False)
        a.plot(xc, (g.sph.sum() / g.wj.sum()).where(g.size() >= 20), 's--', mfc='none', color=ZC[z], label=f'z{z} HST truths (weighted)')
    a.set_xscale('log')
    a.set_xticks([0.5, 1, 2, 4], ['0.5', '1', '2', '4'])
    a.minorticks_off()
    a.set_xlabel('res (r_half / PSF FWHM)')
    a.set_ylabel('spheroid share of all fits')
    a.set_ylim(0, 1)
    a.set_title('(b) validation: sims under-produce spheroids', fontsize=9.5, loc='left')
    a.legend(fontsize=6.3, ncol=1, loc='upper left')
    a = ax[2]
    for z in (0, 1, 2):
        for g, mk in (('S', 's'), ('M', 'o'), ('L', '^')):
            p = M[(M.cls == 'spheroid') & (M.z == z) & (M.grp == g) & (M.t != 'all')].copy()
            p['t'] = p.t.astype(int)
            p = p[p.n_truth >= 4].sort_values('t')
            xx = p.t + 0.08 * (z - 1) + 0.02 * 'SML'.index(g)
            a.errorbar(xx, p.f_DS0, p.f_DS0_err, fmt=mk + '-', ms=4, lw=0.8, capsize=2, color=ZC[z],
                       alpha=0.5 + 0.25 * 'SML'.index(g), label=f'z{z}' if g == 'L' else None)
            a.plot(xx, p.f_D, 'x', color=ZC[z], ms=6)
    a.set_xticks([0, 1, 2], ['round', 'mid', 'elongated'])
    a.set_xlabel('fitted |e| tercile (■ small, ● mid, ▲ large R_circ)')
    a.set_ylabel('share of the red spheroid class')
    a.set_ylim(-0.03, 1.05)
    a.set_title('(c) disc or S0-like (lines); HST disc n < 1.5 (×)', fontsize=9.5, loc='left')
    a.legend(fontsize=8, loc='center left')
    a = ax[3]
    for z in (0, 1, 2):
        e = E[E.z == z]
        a.errorbar(e.R_circ * (1 + 0.02 * (z - 1)), e.f_req, e.f_req_err, fmt='o-', ms=4, lw=1, capsize=2, color=ZC[z],
                   label=f'z{z}: needed')
        a.plot(e.R_circ * (1 + 0.02 * (z - 1)), e.f_DS0, 'v--', ms=5, color=ZC[z], mfc='none', label=f'z{z}: disc or S0-like')
        a.plot(e.R_circ * (1 + 0.02 * (z - 1)), e.f_D, 'x:', ms=5, color=ZC[z])
    a.set_xscale('log')
    a.set_ylim(-0.2, 1.15)
    a.set_xticks([2, 3, 5, 10], ['2', '3', '5', '10'])
    a.minorticks_off()
    a.axhline(0, color='k', lw=0.5)
    a.set_xlabel('R_circ of the piece (kpc)')
    a.set_ylabel('share of the elongated third')
    a.set_title('(d) elongated third: share needed (●) vs measured (▽, ×)', fontsize=9.5, loc='left')
    a.legend(fontsize=6.3, ncol=2, loc='lower right')
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == '__main__':
    main(*sys.argv[1:4])
