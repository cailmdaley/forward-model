"""DR10 class of real (CANDELS four-band) star-forming truths of every morphology, at LSx res, S/N and seeing.

Each job (purity_sample.py) is one truth at one census galaxy's res, S/N and nearest DECaLS brick, at a random
orientation: one fit with noise and one without, through legacypipe DR10.0.1's detection and one_blob (as
rex_edge.py). Kept per fit: type, Sersic n, e in the truth's frame, r_e, and DCHISQ. The class confusion
P(REX / disc / intermediate / spheroid | GALFIT n, q, res, S/N) and the purity of the disc class per measured |e|
follow in purity_analyse.py.

    python purity.py --truth DIR --jobs jobs.json --out out.jsonl [--procs 94]
"""
import argparse, json, os, sys, time, traceback
import numpy as np  # imported in the parent: pool workers failed to import it from the SIF on restart
import scipy.ndimage  # noqa: F401
sys.path.insert(0, '.')
import tsims.experiment, tsims.fit, tsims.realgal  # noqa: E401,F401
import tractor, tractor.galaxy, tractor.sersic, tractor.dense_optimizer  # noqa: E401,F401
import legacypipe.oneblob, legacypipe.detection, legacypipe.survey, legacypipe.image  # noqa: E401,F401
from run import exps_for
from boundary import compact

TRUTH, META = None, None


def one(job):
    try:
        from tsims.experiment import Config, to_json, snr_r
        from tsims.fit import make_tims, detect_and_fit, source_summary
        from tsims.realgal import RealTruth, blocks_real, images_real
        t0 = time.time()
        m = META[job['ident']]
        cfg = Config(job['brick'], exps_for(job['brick']), 'real', job['res'], job['snr'], job['seed'])
        rng = np.random.default_rng(job['seed'] + 1)

        def fit(im, pa):
            try:
                s, _, inf = detect_and_fit(make_tims(cfg.exps, im, cfg.offsets, cfg.N), cfg.bands, cfg.N, all_models=True)
                return compact(source_summary(s), inf, pa)
            except Exception as ex:
                return dict(type='ERROR', err=repr(ex))

        theta = float(rng.uniform(0, np.pi))
        rt = RealTruth(f"{TRUTH}/{m['ident']}.npz", m)
        rt.setup(cfg.r_half, theta)
        im0 = images_real(cfg, blocks_real(cfg, rt), 1.0, rt.col)
        flux_r = cfg.snr / snr_r(cfg, im0)
        out = dict(job, theta=theta, pa_sky=rt.pa_sky, eps0=rt.eps0, q0=rt.q0, fwhm_r=cfg.fwhm_r, r_half=cfg.r_half,
                   gf_n=m['gf_n'], gf_q=m['gf_q'], gf_re_kpc=m['gf_re_kpc'], logM=m['logM'], z_C=m['z_C'])
        out['0'] = fit([a * flux_r + n for a, n in zip(im0, cfg.noise())], rt.pa_sky)
        out['noiseless'] = fit([a * flux_r for a in im0], rt.pa_sky)
        out['t'] = time.time() - t0
        return to_json(out)
    except Exception:
        return json.dumps(dict(job, error=traceback.format_exc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--truth', required=True)
    p.add_argument('--jobs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--procs', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    TRUTH = a.truth
    META = {m['ident']: m for m in json.load(open(f'{a.truth}/meta_galfit.json'))}
    jobs = json.load(open(a.jobs))
    if a.limit:
        jobs = jobs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {d['jid'] for d in map(json.loads, open(a.out)) if 'error' not in d}
    todo = [j for j in jobs if j['jid'] not in done]
    print(len(todo), 'to run,', len(done), 'done', flush=True)
    with open(a.out, 'a') as f:
        if a.procs == 1:
            for t in todo:
                f.write(one(t) + '\n'); f.flush()
        else:
            from multiprocessing import Pool
            with Pool(a.procs, maxtasksperchild=20) as pool:
                for i, line in enumerate(pool.imap_unordered(one, todo, chunksize=4)):
                    f.write(line + '\n'); f.flush()
                    if i % 500 == 0:
                        print(i, 'done', flush=True)
