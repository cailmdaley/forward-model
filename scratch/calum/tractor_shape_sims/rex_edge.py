"""Paired-noise shear sims on both sides of DR10's REX edge, with real (CANDELS four-band) truths.

Each job is one LSx blue galaxy from the REX census (rex_sample.py): its res, r-band S/N, seeing (nearest DECaLS
brick) and its catalogue class, REX or disc (EXP, or SER n < 1.5). The truth is drawn so that DR10 gives that class:
a random star-forming CANDELS galaxy of the job's z bin (prep_candels.py, small: 1.5-5 kpc), at a random
orientation, scaled to the job's res, at its S/N, with fresh noise, is fitted through legacypipe DR10.0.1's
detection and one_blob; the draw is kept when the fit's class matches the catalogue's (up to MAX_TRY draws).
This samples (truth, noise) given the observed class, which is what a metacal response of the observed catalogue
averages over. The kept draw's noise is then fitted again with reduced shear +g and -g along the truth's
major axis (dir 0) and at 45 deg (dir 1). Also kept: the truth's noiseless fit (is it REX without noise?) and
N_EXTRA fits with independent noise (how often noise alone moves it across the edge).

    python rex_edge.py --truth DIR --jobs jobs.json --out out.jsonl [--g 0.02] [--procs 94]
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

MAX_TRY, N_EXTRA = 24, 2
TRUTH = None


def in_class(t, n):
    return t == 'EXP' or (t == 'SER' and n < 1.5)


def matches(cls, f):
    return f['type'] == 'REX' if cls == 'rex' else in_class(f['type'], f.get('n', 9))


def one(args):
    job, g = args
    try:
        from tsims.experiment import Config, to_json, snr_r
        from tsims.fit import make_tims, detect_and_fit, source_summary
        from tsims.realgal import RealTruth, blocks_real, images_real
        t0 = time.time()
        meta = [m for m in json.load(open(f'{TRUTH}/meta.json')) if m['zbin'] == job['z']]
        cfg = Config(job['brick'], exps_for(job['brick']), 'real', job['res'], job['snr'], job['seed'])
        rng = np.random.default_rng(job['seed'] + 1)

        def fit(im, pa):
            try:
                s, _, inf = detect_and_fit(make_tims(cfg.exps, im, cfg.offsets, cfg.N), cfg.bands, cfg.N, all_models=True)
                return compact(source_summary(s), inf, pa)
            except Exception as ex:
                return dict(type='ERROR', err=repr(ex))

        tries = []
        for _ in range(MAX_TRY):
            m = meta[rng.integers(len(meta))]
            theta = float(rng.uniform(0, np.pi))
            rt = RealTruth(f"{TRUTH}/{m['ident']}.npz", m)
            rt.setup(cfg.r_half, theta)
            im0 = images_real(cfg, blocks_real(cfg, rt), 1.0, rt.col)
            flux_r = cfg.snr / snr_r(cfg, im0)
            noise = cfg.noise()
            f0 = fit([a * flux_r + n for a, n in zip(im0, noise)], rt.pa_sky)
            tries.append(dict(ident=m['ident'], type=f0['type'], n=f0.get('n', np.nan)))
            if matches(job['cls'], f0):
                break
        out = dict(job, g=g, tries=tries, accepted=matches(job['cls'], f0))
        if not out['accepted']:
            out['t'] = time.time() - t0
            return to_json(out)
        out.update(ident=m['ident'], theta=theta, pa_sky=rt.pa_sky, eps0=rt.eps0, q0=rt.q0, fwhm_r=cfg.fwhm_r,
                   r_half=cfg.r_half, z_C=m['z_C'], r_kpc_f160w=m['r_kpc_f160w'], logM=m['logM'],
                   rhalf_over_taper_scaled=m['rhalf_over_taper'], taper_over_fwhm=m['taper_arcsec'] * cfg.r_half / (m['r_half_px'] * m['pix_arcsec']) / cfg.fwhm_r)
        out['0'] = f0
        out['noiseless'] = fit([a * flux_r for a in im0], rt.pa_sky)
        out['extra'] = [fit([a * flux_r + n for a, n in zip(im0, cfg.noise())], rt.pa_sky) for _ in range(N_EXTRA)]
        for d, unit in enumerate((1.0, 1j)):
            for tag, sg in (('p', g), ('m', -g)):
                pert = (None, sg * unit * np.exp(2j * rt.pa_sky))
                im = images_real(cfg, blocks_real(cfg, rt, pert), flux_r, rt.col)
                out[f'{d}_{tag}'] = fit([a + n for a, n in zip(im, noise)], rt.pa_sky)
        out['t'] = time.time() - t0
        return to_json(out)
    except Exception:
        return json.dumps(dict(job, error=traceback.format_exc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--truth', required=True)
    p.add_argument('--jobs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--g', type=float, default=0.02)
    p.add_argument('--procs', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    TRUTH = a.truth
    jobs = json.load(open(a.jobs))
    if a.limit:
        jobs = jobs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {d['jid'] for d in map(json.loads, open(a.out)) if 'error' not in d}
    todo = [(j, a.g) for j in jobs if j['jid'] not in done]
    print(len(todo), 'to run,', len(done), 'done', flush=True)
    with open(a.out, 'a') as f:
        if a.procs == 1:
            for t in todo:
                f.write(one(t) + '\n'); f.flush()
        else:
            from multiprocessing import Pool
            with Pool(a.procs, maxtasksperchild=20) as pool:
                for i, line in enumerate(pool.imap_unordered(one, todo)):
                    f.write(line + '\n'); f.flush()
                    if i % 200 == 0:
                        print(i, 'done', flush=True)
