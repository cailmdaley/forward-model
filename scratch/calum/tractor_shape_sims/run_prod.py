"""Production-fit kernels for the cells of select_prod.py; one JSON line per cell (resumable).

    python run_prod.py --jobs runs/prod_jobs.json --out runs/prod.jsonl [--only 0 5 9] [--procs 94]
"""
import argparse, json, os, sys, traceback
from multiprocessing import Pool
import numpy  # noqa: F401  (imported in the parent: see run.py)
import scipy.ndimage, scipy.special  # noqa: E401,F401
import tsims.experiment, tsims.fit, tsims.realgal, tsims.prodkernel  # noqa: E401,F401
import tractor, tractor.galaxy, tractor.sersic, tractor.dense_optimizer  # noqa: E401,F401
import legacypipe.oneblob, legacypipe.detection, legacypipe.survey, legacypipe.image  # noqa: E401,F401
from run import exps_for

EPS = (0.02, 0.05)


def work(job):
    import numpy as np
    from tsims.experiment import Config, build_galaxy, comp_blocks, images_from_blocks, snr_r, to_json
    from tsims import prodkernel as P
    try:
        if job['kind'] == 'param':
            cfg = Config(job['brick'], exps_for(job['brick']), job['struct'], job['res'], job['snr'], job['seed'])
            pa = 0.3
            gal = build_galaxy(cfg.struct, cfg.r_half, pa, 1.0)
            f = cfg.snr / snr_r(cfg, images_from_blocks(cfg, gal, comp_blocks(cfg, gal)))
            gal.flux = {b: v * f for b, v in gal.flux.items()}
            out = P.production_kernel(cfg, P.parametric_images(cfg, gal), pa, EPS)
        else:
            from tsims.realgal import RealTruth, blocks_real, images_real
            meta = {m['ident']: m for m in json.load(open(f"{job['truth']}/meta.json"))}[job['ident']]
            rt = RealTruth(f"{job['truth']}/{job['ident']}.npz", meta, mono=job.get('mono', False))
            cfg = Config(job['brick'], exps_for(job['brick']), 'real', job['res'], job['snr'], job['seed'])
            theta = np.random.default_rng(job['ident'] % 2 ** 32).uniform(0, np.pi)  # as run_real
            rt.setup(cfg.r_half, theta)
            f = cfg.snr / snr_r(cfg, images_real(cfg, blocks_real(cfg, rt), 1.0, rt.col))
            out = P.production_kernel(cfg, P.real_images(cfg, rt, f), rt.pa_sky, EPS,
                                      ideal=(1 - rt.eps0 ** 2, 1 + rt.eps0 ** 2))
        out.update(job=job, fwhm_r=cfg.fwhm_r, r_half=cfg.r_half)
        return to_json(out)
    except Exception:
        return json.dumps(dict(job=job, error=traceback.format_exc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--only', nargs='+', type=int)
    p.add_argument('--procs', type=int, default=os.cpu_count())
    a = p.parse_args()
    jobs = json.load(open(a.jobs))
    if a.only:
        jobs = [jobs[i] for i in a.only]
    done = set()
    if os.path.exists(a.out):
        done = {d['job']['seed'] for d in map(json.loads, open(a.out)) if 'error' not in d}
    jobs = [j for j in jobs if j['seed'] not in done]
    jobs.sort(key=lambda j: -j['res'])  # big stamps first
    print(len(jobs), 'cells', file=sys.stderr, flush=True)
    with open(a.out, 'a') as f:
        if a.procs == 1:
            for j in jobs:
                f.write(work(j) + '\n'); f.flush()
        else:
            with Pool(a.procs, maxtasksperchild=10) as pool:
                for i, line in enumerate(pool.imap_unordered(work, jobs)):
                    f.write(line + '\n'); f.flush()
                    print(i, 'done', file=sys.stderr, flush=True)
