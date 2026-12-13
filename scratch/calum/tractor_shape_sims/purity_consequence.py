"""Could bulgy galaxies misclassified as discs make the growth of disc A_u with |e|?

Per range (S, L) and z bin, the disc pieces j (round to elongated) of the ellipticity thread (orient_fit_fine.json,
disc_<rng>_z<z>, unit shapes) are a mixture: A_obs_j = (1 - c_j) A_D_j + c_j A_B_j, with c_j the HST-bulgy share of
the disc class in that fitted-|e| bin (purity.csv). A_B_j, the alignment of a truly bulgy blue galaxy fitted at the
piece's |e|, is the thread's bulge-class A_u (DEV or SER n >= 1.5) interpolated in |e| at the piece's mean |e| (held
at the end values outside the bulge pieces' range): 'ABe', the main variant. Brackets: 'AB', one inverse-variance
mean over the bulge pieces; 'zero'. Corrected A_D_j = (A_obs_j - c_j A_B_j) / (1 - c_j).

Reported: the weighted slope of A against <|e|> before and after, and the change in slope from unmixing, with a Monte
Carlo over c (truth-bootstrap errors) and A_B (its errors); the measurement error of A_obs is the slope's own
error, carried separately. No 'share removed': it is unstable when the observed slope is within its error.

    python purity_consequence.py purity.csv orient_fit_fine.json OUT.json [c-column: f_n2 | f_B]
"""
import json, sys
import numpy as np
import pandas as pd


def ivm(a, s):
    w = 1 / np.asarray(s) ** 2
    return float((w * a).sum() / w.sum()), float(w.sum() ** -0.5)


def slope(x, a, s):
    w = 1 / np.asarray(s) ** 2
    X = np.vstack([np.ones_like(x), x]).T
    C = np.linalg.inv(X.T @ (w[:, None] * X))
    b = C @ X.T @ (w * a)
    return float(b[1]), float(np.sqrt(C[1, 1]))


def main(pur, fine, out, col='f_n2'):
    P = pd.read_csv(pur)
    F = json.load(open(fine))['sel']
    res = {}
    g = np.random.default_rng(7)
    for rg in ('S', 'L'):
        for z in (0, 1, 2):
            pcs = F[f'disc_{rg}_z{z}']['pieces']
            A = np.array([p['A_u'] for p in pcs]); sA = np.array([p['A_u_err'] for p in pcs])
            e = np.array([p['mean_abs_e'] for p in pcs]); j = np.array([p['j'] for p in pcs])
            pp = P[(P.rng == rg) & (P.z == z)].set_index('j')
            c = np.array([pp.loc[k, col] if k in pp.index else np.nan for k in j])
            sc = np.array([pp.loc[k, col + '_err'] if k in pp.index else np.nan for k in j])
            if np.isnan(c).all() or np.isnan(sc).all():
                print(f'{rg} z{z}: no disc-class fits, skipped')
                continue
            c = np.clip(np.nan_to_num(c, nan=np.nanmean(c)), 0, 0.95); sc = np.nan_to_num(sc, nan=np.nanmax(sc))
            bp = F[f'bulge_{rg}_z{z}']['pieces']
            eB = np.array([p['mean_abs_e'] for p in bp]); AB_ = np.array([p['A_u'] for p in bp])
            sAB_ = np.array([p['A_u_err'] for p in bp])
            o = np.argsort(eB)
            ABm, sABm = ivm(AB_, sAB_)
            variants = {'ABe': lambda ab: np.interp(e, eB[o], ab[o]), 'AB': lambda ab: np.full_like(e, ivm(ab, sAB_)[0]),
                        'zero': lambda ab: np.zeros_like(e)}
            s_obs, ss_obs = slope(e, A, sA)
            r = dict(c=c.tolist(), c_err=sc.tolist(), A_obs=A.tolist(), A_obs_err=sA.tolist(), mean_e=e.tolist(),
                     A_B_mean=ABm, A_B_mean_err=sABm, A_B_e=np.interp(e, eB[o], AB_[o]).tolist(), e_bulge=eB.tolist(),
                     obs=dict(slope=s_obs, slope_err=ss_obs))
            line = f"{rg} z{z}: c round {c[j <= 3].mean():.2f} elong {c[j >= 4].mean():.2f} | obs slope {s_obs:+.1f}±{ss_obs:.1f}"
            for tag, fn in variants.items():
                AD = (A - c * fn(AB_)) / (1 - c)
                s0 = slope(e, AD, sA / (1 - c))
                d = []
                for _ in range(2000):
                    cc = np.clip(c + sc * g.standard_normal(len(c)), 0, 0.95)
                    ab = AB_ + sAB_ * g.standard_normal(len(AB_))
                    d.append(slope(e, (A - cc * fn(ab)) / (1 - cc), sA / (1 - cc))[0] - s_obs)
                r[tag] = dict(A_D=AD.tolist(), slope=s0[0], slope_err=s0[1], d_slope=float(np.mean(d)),
                              d_slope_err=float(np.std(d)))
                line += f" | {tag}: {s0[0]:+.1f} (Δ {np.mean(d):+.1f}±{np.std(d):.1f})"
            res[f'{rg}_z{z}'] = r
            print(line)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
