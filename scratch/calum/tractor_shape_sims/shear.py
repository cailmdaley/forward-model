"""Lensing-shear response of the DR10 Tractor outputs (SHAPE_R, SHAPE_E, type) for LSx-like blue discs.

For each sampled galaxy (shear_sample.py): an exponential disc of the galaxy's own axis ratio, res, S/N and
seeing, at a random PA. For each noise realisation and each shear direction (along the galaxy's major axis,
dir 0, and at 45 deg, dir 1) the same noise is fitted unsheared and with reduced shear +g and -g applied to
the truth before the PSF, through legacypipe DR10.0.1's own detection and model selection.

    python shear.py --jobs jobs.json --out shear.jsonl [--g 0.01] [--noise 4] [--procs 94]
"""
import argparse, json, os, sys, time, traceback
import numpy as np  # imported in the parent: pool workers failed to import it from the SIF on restart
sys.path.insert(0, '.')
from run import exps_for


def one(args):
    job, g, n_noise = args
    try:
        from tsims.experiment import Config, build_galaxy, comp_blocks, images_from_blocks, snr_r, gal_frame, to_json
        from tsims.fit import make_tims, detect_and_fit, source_summary
        t0 = time.time()
        struct = 'expq%.2f' % job['q']
        cfg = Config(job['brick'], exps_for(job['brick']), struct, job['res'], job['snr'], job['seed'])
        gal = build_galaxy(struct, cfg.r_half, 0.0, 1.0)
        flux_r = cfg.snr / snr_r(cfg, images_from_blocks(cfg, gal, comp_blocks(cfg, gal)))
        out = dict(job, struct=struct, fwhm_r=cfg.fwhm_r, r_half=cfg.r_half, g=g, real=[])
        for j in range(n_noise):
            pa = cfg.rng.uniform(0, np.pi)
            noise = cfg.noise()
            row = dict(pa=pa)
            for d, unit in enumerate((1.0, 1j)):
                for tag, sg in (('0', 0.0), ('p', g), ('m', -g)):
                    if d == 1 and tag == '0':
                        row['1_0'] = row['0_0']  # same noise, no shear: one fit serves both directions
                        continue
                    gl = build_galaxy(struct, cfg.r_half, pa, flux_r)
                    gl.shear = sg * unit * np.exp(2j * pa) if sg != 0.0 else None
                    im = [a + n for a, n in zip(images_from_blocks(cfg, gl, comp_blocks(cfg, gl)), noise)]
                    try:
                        s, _, inf = detect_and_fit(make_tims(cfg.exps, im, cfg.offsets, cfg.N), cfg.bands, cfg.N)
                        ss = source_summary(s)
                    except Exception as ex:
                        ss, inf = dict(type='ERROR', re=np.nan, e1=np.nan, e2=np.nan, sersic=np.nan), dict(err=repr(ex))
                    e1g, e2g = gal_frame(ss['e1'], ss['e2'], pa) if np.isfinite(ss.get('e1', np.nan)) else (np.nan, np.nan)
                    row[f'{d}_{tag}'] = dict(type=ss['type'], re=ss['re'], e1g=e1g, e2g=e2g, sersic=ss['sersic'])
            out['real'].append(row)
        out['t'] = time.time() - t0
        return to_json(out)
    except Exception:
        return json.dumps(dict(job, error=traceback.format_exc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--g', type=float, default=0.01)
    p.add_argument('--noise', type=int, default=4)
    p.add_argument('--procs', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    jobs = json.load(open(a.jobs))
    if a.limit:
        jobs = jobs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {(d['targetid'], d['z']) for d in map(json.loads, open(a.out)) if 'error' not in d}
    todo = [(j, a.g, a.noise) for j in jobs if (j['targetid'], j['z']) not in done]
    print(len(todo), 'to run,', len(done), 'done', flush=True)
    with open(a.out, 'a') as f:
        if a.procs == 1:
            for t in todo:
                f.write(one(t) + '\n'); f.flush()
        else:
            from multiprocessing import Pool
            with Pool(a.procs, maxtasksperchild=20) as pool:
                for line in pool.imap_unordered(one, todo):
                    f.write(line + '\n'); f.flush()
