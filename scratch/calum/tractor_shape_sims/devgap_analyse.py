"""Class shares of devgap.py fits per truth, variant and res bin, against the red census (and stars for points).

    python devgap_analyse.py SIMS.jsonl CENSUS.parquet OUT.csv
"""
import json, sys
import numpy as np
import pandas as pd
from purity_analyse import fclass
from devgap import VARIANTS, RES_BINS


def main(sims, census, out):
    rows = []
    for l in open(sims):
        d = json.loads(l)
        if 'error' in d:
            continue
        for v in VARIANTS:
            for tag in ('0', 'noiseless'):
                f = d[v][tag]
                rows.append(dict(truth=d['truth'], z=d['z'], res_obs=d['res_obs'], snr=d['snr'], var=v, tag=tag,
                                 type=f.get('type'), cls=fclass(f), res_fit=f.get('re', np.nan) / d['fwhm_r']))
    S = pd.DataFrame(rows)
    S['rb'] = pd.cut(S.res_obs, RES_BINS)
    C = pd.read_parquet(census)
    C['cls'] = np.where(C.TYPE == 'REX', 'rex', C.structure)
    C = C[C.res < RES_BINS[-1]]
    C['rb'] = pd.cut(C.res, RES_BINS)
    tab = S[S.tag == '0'].groupby(['truth', 'var', 'rb'], observed=True).cls.value_counts(normalize=True).unstack(fill_value=0)
    cen = C.groupby('rb', observed=True).cls.value_counts(normalize=True).unstack(fill_value=0)
    pt = S[(S.truth == 'psf') & (S.tag == '0')].groupby('var').type.value_counts(normalize=True).unstack(fill_value=0)
    pd.set_option('display.width', 200)
    print('point truths, all S/N:\n', pt.round(3))
    print('\ncensus (red, res < 1.4):\n', cen.round(2))
    for t in ('rserq0.70n4.00', 'rserq0.70n1.00'):
        print(f'\n{t}, with noise:\n', tab.loc[t].round(2))
    tab.to_csv(out)
    S.to_csv(out.replace('.csv', '_fits.csv'), index=False)


if __name__ == '__main__':
    main(*sys.argv[1:4])
