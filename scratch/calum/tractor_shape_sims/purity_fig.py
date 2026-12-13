"""Figure for the class-purity finding: confusion against true q, bulgy share of the disc class per |e| bin,
and the fine-|e| disc A_u before and after unmixing.

    python purity_fig.py confusion.csv purity.csv consequence_f_n2.json out.png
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


def main(conf, pur, cons, out):
    C = pd.read_csv(conf)
    C = C[(C.fit == '0') & C.resbin.isna() & C.snrbin.isna()]
    P = pd.read_csv(pur)
    K = json.load(open(cons))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
    a = ax[0]
    x, labels = 0, []
    for h, name in (('D', 'HST disc\nn<1.5'), ('I', 'n 1.5–2.5'), ('B', 'HST bulgy\nn≥2.5')):
        for q in ('q<0.45', '0.45-0.7', 'q>0.7'):
            r = C[(C.hcls == h) & (C.qbin == q)].iloc[0]
            b = 0
            for k, lab, col in CLS:
                a.bar(x, r[k], bottom=b, color=col, width=0.8, label=lab if x == 0 else None)
                b += r[k]
            labels.append(q.replace('q', '').replace('<', '<').replace('>', '>'))
            x += 1
        x += 0.6
    pos = [0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2]
    a.set_xticks(pos, labels, fontsize=7.5, rotation=0)
    for p, t in zip((1, 4.6, 8.2), ('HST disc (n<1.5)', 'n 1.5–2.5', 'HST bulgy (n≥2.5)')):
        a.text(p, 1.03, t, ha='center', fontsize=8.5)
    a.set_ylim(0, 1.1)
    a.set_ylabel('share of DR10 fits')
    a.set_title('(a) DR10 class against the truth\'s GALFIT q', fontsize=10, loc='left', pad=16)
    a.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
    for i, rg, ttl in ((1, 'S', 'small'), (2, 'L', 'large')):
        a = ax[i]
        for z in (0, 1, 2):
            p = P[(P.rng == rg) & (P.z == z) & (P.n >= 20)]
            a.errorbar(p.mean_e + 0.006 * (z - 1), p.f_n2, p.f_n2_err, fmt='o-', ms=4, lw=1, capsize=2, color=ZC[z], label=f'z{z}')
        a.set_ylim(-0.03, 0.8)
        a.set_xlabel('fitted |e| (fine bins)')
        a.set_ylabel('HST n ≥ 2 share of the disc class')
        a.set_title(f'({"bc"[i - 1]}) disc-class contamination, {ttl}', fontsize=10, loc='left')
        a.legend(fontsize=8)
    a = ax[3]
    for z in (0, 1, 2):
        k = K[f'L_z{z}']
        e = np.array(k['mean_e'])
        a.errorbar(e + 0.006 * (z - 1), k['A_obs'], 0, fmt='o', ms=4, mfc='none', color=ZC[z])
        a.plot(e + 0.006 * (z - 1), k['ABe']['A_D'], '-', marker='.', color=ZC[z],
               label=f'z{z}: slope {k["obs"]["slope"]:+.1f} → {k["ABe"]["slope"]:+.1f}')
    a.axhline(0, color='k', lw=0.5)
    a.set_xlabel('|e| of the piece')
    a.set_ylabel('A_u (unit shapes)')
    a.set_title('(d) large discs: observed (open) and unmixed', fontsize=10, loc='left')
    a.legend(fontsize=7.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == '__main__':
    main(*sys.argv[1:5])
