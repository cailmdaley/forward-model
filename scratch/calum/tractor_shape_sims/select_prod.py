"""Cells for the production-fit kernel (run_prod.py): every configuration whose converged-refit kernel
was dropped, plus controls whose refit kernel was kept, to check the two kernels agree where both apply.

    python select_prod.py --out runs/prod_jobs.json
"""
import argparse, json
import numpy as np
import analyse as A
from analyse_real import load_real

R = '/scratch/cmurray/tractor_sims/runs'
TR = '/project/6001537/cmurray/tractor_sims/cosmos'

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    jobs = []
    v2, _ = A.load([f'{R}/grid_v2_decals.jsonl', f'{R}/grid_v2_des.jsonl'])
    for r in v2.itertuples():
        drop = bool(r.kernel_off_catalogue)
        control = (not drop and r.k is not None and r.brick == '0267p062' and r.snr in (120, 480)
                   and r.struct in ('exp_q50', 'bd10', 'bd30', 'dev_q70'))
        if drop or control:
            jobs.append(dict(kind='param', brick=r.brick, struct=r.struct, res=r.res, snr=r.snr,
                             role='dropped' if drop else 'control'))
    n_param = len(jobs)
    for name in ('discs', 'bulgy'):
        df, _, _ = load_real(f'{R}/real_{name}.jsonl')
        for r in df.itertuples():
            drop = bool(r.kernel_dropped)
            control = not drop and r.k is not None and r.snr == 120 and r.ident % 4 == 0
            if drop or control:
                jobs.append(dict(kind='real', set=name, truth=f'{TR}/truth_{name}', ident=int(r.ident), brick='0267p062',
                                 res=r.res, snr=r.snr, role='dropped' if drop else 'control'))
    for i, j in enumerate(jobs):
        j['seed'] = 50000 + i
    json.dump(jobs, open(a.out, 'w'))
    import collections
    print(n_param, 'parametric;', len(jobs) - n_param, 'real')
    print(collections.Counter((j['kind'], j.get('set', j.get('struct')), j['role']) for j in jobs))
