"""Run a grid of configurations in parallel; one JSON line per configuration.

    python run.py --out grid.jsonl --bricks 0267p062 --structs exp_q50 --res 1.0 --snr 120 --noise 4 --procs 1
"""
import argparse
import itertools
import json
import os
import sys
import traceback
from multiprocessing import Pool

# Import in the parent so forked workers inherit the modules: a worker restarted by
# maxtasksperchild once failed to import numpy from the container under load (28 Nov).
import numpy  # noqa: F401
import tsims.experiment  # noqa: F401
import tsims.fit  # noqa: F401
import scipy.ndimage, scipy.special  # noqa: E401,F401
import tractor, tractor.galaxy, tractor.sersic, tractor.dense_optimizer  # noqa: E401,F401
import legacypipe.oneblob, legacypipe.detection, legacypipe.survey, legacypipe.image  # noqa: E401,F401

BRICKS_JSON = '/project/6001537/cmurray/tractor_sims/bricks/brick_ccds.json'
_EXPS = {}


def exps_for(brick):
    from tsims.fit import load_exposures
    if brick not in _EXPS:
        rows = json.load(open(BRICKS_JSON))[brick]
        _EXPS[brick] = load_exposures(rows)
    return _EXPS[brick]


def work(job):
    brick, struct, res, snr, seed, n_noise = job
    try:
        from tsims.experiment import Config, run_config, to_json
        cfg = Config(brick, exps_for(brick), struct, res, snr, seed)
        return to_json(run_config(cfg, n_noise=n_noise))
    except Exception:
        return json.dumps(dict(brick=brick, struct=struct, res=res, snr_target=snr, error=traceback.format_exc()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--bricks', nargs='+', required=True)
    p.add_argument('--structs', nargs='+', required=True)
    p.add_argument('--res', nargs='+', type=float, required=True)
    p.add_argument('--snr', nargs='+', type=float, required=True)
    p.add_argument('--noise', type=int, default=12)
    p.add_argument('--procs', type=int, default=os.cpu_count())
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            d = json.loads(line)
            if 'error' not in d:
                done.add((d['brick'], d['struct'], d['res'], d['snr_target']))
    jobs = [(b, s, r, n, a.seed + i, a.noise) for i, (b, s, r, n) in
            enumerate(itertools.product(a.bricks, a.structs, a.res, a.snr)) if (b, s, r, n) not in done]
    # big stamps first, so the long ones do not trail at the end
    jobs.sort(key=lambda j: -j[2])
    print(len(jobs), 'configurations', file=sys.stderr, flush=True)
    with open(a.out, 'a') as f, Pool(a.procs, maxtasksperchild=20) as pool:
        for i, line in enumerate(pool.imap_unordered(work, jobs)):
            f.write(line + '\n')
            f.flush()
            if i % 20 == 0:
                print(i, 'done', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
