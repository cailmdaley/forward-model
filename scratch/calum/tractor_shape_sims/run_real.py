"""Real-galaxy grid: galaxies x res x S/N on one brick; one JSON line per configuration (resumable).

    python run_real.py --truth <dir with meta.json> --out real.jsonl --brick 0267p062 --res 0.5 1 2 --snr 60 240 --procs 94
"""
import argparse, json, os, sys, traceback
from multiprocessing import Pool
import numpy  # noqa: F401  (imported in the parent: see run.py)
import scipy.ndimage  # noqa: F401
import tsims.experiment, tsims.fit, tsims.realgal  # noqa: E401,F401
import tractor, tractor.galaxy, tractor.sersic, tractor.dense_optimizer  # noqa: E401,F401
import legacypipe.oneblob, legacypipe.detection, legacypipe.survey, legacypipe.image  # noqa: E401,F401
from run import exps_for

TRUTH = None
MONO = False


def work(job):
    ident, brick, res, snr, seed, n_noise = job
    try:
        import numpy as np
        from tsims.experiment import Config, to_json
        from tsims.realgal import RealTruth, run_real
        meta = {m['ident']: m for m in json.load(open(f'{TRUTH}/meta.json'))}[ident]
        rt = RealTruth(f'{TRUTH}/{ident}.npz', meta, mono=MONO)
        cfg = Config(brick, exps_for(brick), 'real', res, snr, seed)
        theta = np.random.default_rng(ident % 2 ** 32).uniform(0, np.pi)  # one orientation per galaxy
        return to_json(run_real(cfg, rt, theta, n_noise=n_noise))
    except Exception:
        return json.dumps(dict(ident=ident, brick=brick, res=res, snr_target=snr, error=traceback.format_exc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--truth', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--brick', default='0267p062')
    p.add_argument('--res', nargs='+', type=float, required=True)
    p.add_argument('--snr', nargs='+', type=float, required=True)
    p.add_argument('--noise', type=int, default=6)
    p.add_argument('--procs', type=int, default=os.cpu_count())
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--mono', action='store_true', help='four-band truth: its r image in every band, same colours')
    a = p.parse_args()
    TRUTH = a.truth
    MONO = a.mono
    idents = [m['ident'] for m in json.load(open(f'{a.truth}/meta.json'))]
    if a.limit:
        idents = idents[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {(d['ident'], d['res'], d['snr_target']) for d in map(json.loads, open(a.out)) if 'error' not in d}
    jobs = [(i, a.brick, r, s, 1000 * n + 7, a.noise) for n, (i, r, s) in
            enumerate((i, r, s) for i in idents for r in a.res for s in a.snr) if (i, r, s) not in done]
    jobs.sort(key=lambda j: -j[2])
    print(len(jobs), 'configurations', file=sys.stderr, flush=True)
    with open(a.out, 'a') as f:
        if a.procs == 1:
            for j in jobs:
                f.write(work(j) + '\n'); f.flush()
        else:
            with Pool(a.procs, maxtasksperchild=20) as pool:
                for i, line in enumerate(pool.imap_unordered(work, jobs)):
                    f.write(line + '\n'); f.flush()
                    if i % 20 == 0:
                        print(i, 'done', file=sys.stderr, flush=True)
