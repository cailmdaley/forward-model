"""Production-fit kernel jobs (run_prod.py) for the CANDELS grid: every configuration whose converged-refit
kernel was dropped, plus controls whose refit kernel was kept (S/N 120, every third galaxy), for the four-band
truths and the one-image control.

    python select_candels_prod.py --grid <prefix> --truth <dir> --out <prefix>   (writes <prefix>_{multi,mono}.json)
"""
import argparse, collections, json
from analyse_real import load_real

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--grid', required=True)
    p.add_argument('--truth', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--sets', nargs='+', default=['multi', 'mono'])
    p.add_argument('--only-frozen', action='store_true', help='only dropped kernels not in an existing <out>_{m}.json')
    a = p.parse_args()
    for m in a.sets:
        df, _, _ = load_real(f'{a.grid}_{m}.jsonl')
        # the grid's own seeds (run_real.py: 1000 n + 7 over idents x res x snr in order), so a production kernel
        # is taken on the grid's dither offsets and multi/mono pairs share them
        meta = json.load(open(f'{a.truth}/meta.json'))
        order = [(mm['ident'], r, sn) for mm in meta for r in sorted(df.res.unique()) for sn in sorted(df.snr.unique())]
        seed = {c: 1000 * n + 7 for n, c in enumerate(order)}
        jobs = []
        for r in df.itertuples():
            drop = bool(r.kernel_dropped)
            control = not drop and r.k is not None and r.snr == 120 and r.ident % 3 == 0
            if drop or control:
                jobs.append(dict(kind='real', set=m, mono=(m == 'mono'), truth=a.truth, ident=int(r.ident), brick='0267p062',
                                 res=r.res, snr=r.snr, role='dropped' if drop else 'control'))
        if a.only_frozen:
            old = {(j['ident'], j['res'], j['snr']) for j in json.load(open(f'{a.out}_{m}.json'))}
            jobs = [j for j in jobs if j['role'] == 'dropped' and (j['ident'], j['res'], j['snr']) not in old]
            for j in jobs:
                j['seed'] = seed[(j['ident'], j['res'], j['snr'])]
            json.dump(jobs, open(f'{a.out}_{m}_frozen.json', 'w'))
            print(m, 'frozen', len(jobs))
            continue
        for j in jobs:
            j['seed'] = seed[(j['ident'], j['res'], j['snr'])]
        json.dump(jobs, open(f'{a.out}_{m}.json', 'w'))
        print(m, collections.Counter(j['role'] for j in jobs))
