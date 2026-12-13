"""Figure for the DEV gap: (a) PSF fidelity from stars, (b) spheroid share against fitted res, census against
truth profiles and perturbations, (c) the DEV-over-REX margin at fitted res 0.3-0.4 against DR10's 1 % gate.

    python devgap_fig.py DEVGAP_DIR CENSUS_RED.parquet OUT.png
"""
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from purity_analyse import fclass

C1, C2, C3, C4, C5, INK = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#191919'


def load(fn, variants):
    rows = []
    for l in open(fn):
        d = json.loads(l)
        if 'error' in d:
            continue
        for v in variants:
            f = d[v]['0']
            dch = f.get('dch') or [np.nan] * 5
            rows.append(dict(truth=d['truth'], var=v, snr=d['snr'], t=f.get('type'), cls=fclass(f),
                             rf=f.get('re', np.nan) / d['fwhm_r'] if f.get('type') not in ('PSF', None) else 0.0,
                             x=(dch[2] - max(dch[1], dch[0])) / dch[0]))
    return pd.DataFrame(rows)


def main(d, census, out):
    A = load(f'{d}/sims.jsonl', ('base', 'blur05', 'blur10', 'blur20', 'ped10'))
    P = load(f'{d}/profiles/sims.jsonl', ('base',))
    St = pd.read_parquet(f'{d}/stars.parquet')
    C = pd.read_parquet(census)
    C = C[C.join_ok]
    C['cls'] = np.where(C.TYPE == 'REX', 'rex', C.structure)
    C['x'] = (C.d_dev - np.maximum(C.d_rex, C.d_psf)) / C.d_psf
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[0.8, 1.2, 1]))

    a = ax[0]
    SB = [20, 60, 120, 300, 1000, 1e4]
    xc = np.sqrt(np.array(SB[:-1]) * np.array(SB[1:]))
    g = St.groupby(pd.cut(St.snr_r, SB), observed=False)
    a.plot(xc, g.type.apply(lambda t: (t == 'PSF').mean()), 'o-', color=INK, lw=2, ms=8, label=f'real Gaia stars, G 18–21 ({len(St):,})')
    for v, c, lab in (('base', C1, 'sim point, PSF = model'), ('blur05', C3, 'true PSF 5 % wider'), ('blur10', C2, 'true PSF 10 % wider')):
        s = A[(A.truth == 'psf') & (A['var'] == v)]
        g = s.groupby(pd.cut(s.snr, SB), observed=False)
        a.plot(xc, g.t.apply(lambda t: (t == 'PSF').mean()).where(g.size() >= 10), 's--', color=c, ms=8, lw=2, label=lab)
    a.set_xscale('log'); a.set_ylim(-0.03, 1.08)
    a.set_xlabel('r-band S/N'); a.set_ylabel('share typed PSF')
    a.set_title('(a) stars: the PSF model is right to < 10 %', loc='left', fontsize=10)
    a.legend(fontsize=7.5, loc='center left', frameon=False)

    a = ax[1]
    RB = [0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4]
    xc = np.sqrt(np.array(RB[:-1]) * np.array(RB[1:]))
    g = C[C.res < 1.4].groupby(pd.cut(C.res, RB), observed=False)
    a.plot(xc, g.cls.apply(lambda c: (c == 'spheroid').mean()), 'o-', color=INK, lw=2.5, ms=8, label='LSx red census', zorder=5)
    for S, t, v, c, lab in ((A, 'rserq0.70n4.00', 'base', C1, 'n = 4'), (A, 'rserq0.70n4.00', 'ped10', C2, 'n = 4, sky +0.1σ'),
                            (A, 'rserq0.70n4.00', 'blur05', C5, 'n = 4, PSF 5 % wider'), (P, 'rserq0.70n6.00', 'base', C3, 'n = 6'),
                            (P, 'pcdev30', 'base', C4, '30 % core + n = 4 envelope'), (P, 'pcexp30', 'base', '#6a4ce2', '30 % core + disc')):
        s = S[(S.truth == t) & (S['var'] == v)]
        g = s.groupby(pd.cut(s.rf, RB), observed=False)
        a.plot(xc, g.cls.apply(lambda c: (c == 'spheroid').mean()).where(g.size() >= 10), 's--', color=c, ms=8, lw=2, label=lab)
    s = A[(A.truth == 'rserq0.70n1.00') & (A['var'] == 'base')]
    g = s.groupby(pd.cut(s.rf, RB), observed=False)
    a.plot(xc, g.cls.apply(lambda c: (c == 'spheroid').mean()).where(g.size() >= 10), 'x:', color='#9c9c9c', ms=8, lw=1.5, label='n = 1 (every variant: 0)')
    a.set_xscale('log'); a.set_xticks([0.25, 0.5, 1], ['0.25', '0.5', '1']); a.minorticks_off()
    a.set_ylim(-0.03, 1.08)
    a.set_xlabel('fitted res (SHAPE_R / PSF FWHM)'); a.set_ylabel('spheroid share (DEV or SER n ≥ 2.5)')
    a.set_title('(b) only a concentrated core makes small DEV fits', loc='left', fontsize=10)
    a.legend(fontsize=7, loc='lower right', frameon=False)

    a = ax[2]
    bins = np.linspace(-0.005, 0.035, 41)
    c = C[(C.res > 0.3) & (C.res < 0.4)]
    a.hist(c.x.clip(bins[0], bins[-1]), bins, density=True, color='#c8c8c8', label=f'LSx red census ({len(c):,})')
    for S, t, col, lab in ((A, 'rserq0.70n4.00', C1, 'n = 4'), (P, 'rserq0.70n6.00', C3, 'n = 6'), (P, 'pcdev30', C4, '30 % core + n = 4')):
        s = S[(S.truth == t) & (S['var'] == 'base') & (S.rf > 0.3) & (S.rf < 0.4)]
        a.hist(s.x.clip(bins[0], bins[-1]), bins, density=True, histtype='step', lw=2, color=col, label=f'{lab} ({len(s)})')
    a.axvline(0.01, color=INK, lw=1.2, ls='--')
    a.text(0.0105, a.get_ylim()[1] * 0.92, 'DEV gate:\n1 % of d_psf', fontsize=7.5)
    a.set_xlabel('(d_dev − max(d_rex, d_psf)) / d_psf'); a.set_ylabel('density')
    a.set_title('(c) fitted res 0.3–0.4: margin over REX', loc='left', fontsize=10)
    a.legend(fontsize=7.5, loc='upper right', frameon=False)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor='white')


if __name__ == '__main__':
    main(*sys.argv[1:4])
