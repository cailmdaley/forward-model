"""Paired m and c between two twin arms: the same sheared images, so the tile jackknife is taken on the difference
(each tile deleted from every simulation of both arms at once). Run in the sp_validation image, as im_mbias.py is.

usage: python paired_m.py OUT.json ARM_A ARM_B   (arms are mbias output_dir suffixes, e.g. released-mbias stamp-mbias;
       each with -s0p707-self, -s0p4-self, -s0p3-self variants beside it)
       python paired_m.py OUT.json DIR_A DIR_B dirs   (e.g. released-mbias-s0p4-self released-mbias-s0p707-self)
"""
import json, sys
import numpy as np
import yaml
from sp_validation import data_roots, response

ROOT = '/scratch/cmurray/psf_improved/twin/g2c25'
OUT, A, B = sys.argv[1:4]
# with a 4th argument 'dirs', A and B are whole mbias directories (e.g. two size cuts of one arm), self tables
VARIANTS = {'as given': ('', 'self')} if sys.argv[4:] == ['dirs'] else {'0.707 release table': ('', 'release'), '0.707 self table': ('-s0p707-self', 'self'),
            '0.4 self table': ('-s0p4-self', 'self'), '0.3 self table': ('-s0p3-self', 'self')}


def pairs(d):
    man = yaml.safe_load(open(f'{d}/manifest.yaml'))
    load = lambda sim: response.Sums.load(f"{d}/{sim}_{man['layout']}_{man['num']}/response_sums_ngmix.npz")
    return {p['component']: (load(p['plus']), load(p['minus'])) for p in man['pairs']}, man['shear_amplitude']


out = {}
for name, (suf, tab) in VARIANTS.items():
    res = {}
    for arm in (A, B):
        P, g = pairs(f'{ROOT}/{arm}{suf}')
        table = response.read_table(data_roots.local(yaml.safe_load(open(f'{ROOT}/{arm}{suf}/results/m_bias_results.yaml'))['weight_table'])) \
            if tab == 'release' else response.refit(3)
        full = response.shear_bias(P, g, table)
        labels, deleted, _ = response.shear_bias_jackknife(P, g, table)
        res[arm] = (full, labels, deleted)
    (fa, la, da), (fb, lb, db) = res[A], res[B]
    assert np.array_equal(la, lb)
    n = len(la); o = {}
    for k in fa:
        d = da[k] - db[k]
        o[k] = dict(A=float(fa[k]), B=float(fb[k]), diff=float(fa[k] - fb[k]),
                    diff_err=float(np.sqrt((n - 1) / n * ((d - d.mean()) ** 2).sum())),
                    A_err=float(np.sqrt((n - 1) / n * ((da[k] - da[k].mean()) ** 2).sum())),
                    B_err=float(np.sqrt((n - 1) / n * ((db[k] - db[k].mean()) ** 2).sum())))
    out[name] = o
    print(name, ' '.join('%s %s-%s = %+.2f +- %.2f e-3 (A %+.2f +- %.2f, B %+.2f +- %.2f)' % (k, A, B, 1e3 * v['diff'], 1e3 * v['diff_err'],
          1e3 * v['A'], 1e3 * v['A_err'], 1e3 * v['B'], 1e3 * v['B_err']) for k, v in o.items() if k in ('m1', 'm2')), flush=True)
json.dump(dict(arms=[A, B], n_tiles=n, variants=out), open(OUT, 'w'), indent=1)
