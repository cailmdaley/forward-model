"""Paired-noise shear sims at DR10's EXP/SER model boundary, for LSx blue discs in the 4-8.5 kpc cells.

Each job is one LSx galaxy from the boundary census (boundary_sample.py): its res, r-band S/N, seeing (nearest
DECaLS brick), axis ratio and observed SER margin d_obs = d_ser - max(d_exp, d_dev), with SER kept when d_obs >= 25.
Truth 'ser': a constant-shape Sersic disc whose index is tuned so that its noiseless margin matches the galaxy's
observed one (two noiseless secant steps in sqrt(margin) against |ln n|, on the side of n = 1 given by the catalogue
n for SER fits and drawn for EXP fits). Truth 'twist30' / 'bd10': the fixed structures at the galaxy's res and S/N.

For each noise realisation, at a random PA, the same noise is fitted unsheared and with reduced shear +g, -g along the
galaxy's major axis (dir 0) and at 45 deg (dir 1), through legacypipe DR10.0.1's detection and one_blob, keeping
the chosen model and every model one_blob fitted (so forced-EXP and forced-SER shapes come with each fit).
The same is done once without noise.

    python boundary.py --jobs jobs.json --out out.jsonl [--g 0.02] [--noise 8] [--procs 94]
"""
import argparse, json, os, sys, time, traceback
import numpy as np  # imported in the parent: pool workers failed to import it from the SIF on restart
sys.path.insert(0, '.')
from run import exps_for

SERMARGIN = 25.0


def margin(dch):
    """d_ser - max(d_exp, d_dev): SER is kept at >= 25 (once EXP/DEV beat PSF/REX)."""
    return float(dch[4] - max(dch[2], dch[3]))


def compact(ss, inf, pa):
    from tsims.experiment import gal_frame
    def shp(m):
        if not np.isfinite(m.get('e1', np.nan)):
            return dict(type=m['type'], re=m.get('re', np.nan), e1g=np.nan, e2g=np.nan, n=m.get('sersic', np.nan))
        e1g, e2g = gal_frame(m['e1'], m['e2'], pa)
        return dict(type=m['type'], re=m['re'], e1g=e1g, e2g=e2g, n=m.get('sersic', np.nan))
    out = shp(ss)
    if 'dchisq' in inf:
        out['dch'] = inf['dchisq']
        out['m'] = margin(inf['dchisq'])
        mods = inf.get('models', {})
        for k in ('exp', 'ser', 'dev'):
            if k in mods:
                out[k] = shp(mods[k])
    return out


def one(args):
    job, g, n_noise = args
    try:
        from tsims.experiment import Config, build_galaxy, comp_blocks, images_from_blocks, snr_r, to_json
        from tsims.fit import make_tims, detect_and_fit, source_summary
        t0 = time.time()

        def setup(struct):
            cfg = Config(job['brick'], exps_for(job['brick']), struct, job['res'], job['snr'], job['seed'])
            gal = build_galaxy(struct, cfg.r_half, 0.0, 1.0)
            flux = cfg.snr / snr_r(cfg, images_from_blocks(cfg, gal, comp_blocks(cfg, gal)))
            return cfg, flux

        def fit(cfg, struct, flux, pa, shear, noise=None):
            gl = build_galaxy(struct, cfg.r_half, pa, flux)
            gl.shear = shear
            im = images_from_blocks(cfg, gl, comp_blocks(cfg, gl))
            if noise is not None:
                im = [a + n for a, n in zip(im, noise)]
            try:
                s, _, inf = detect_and_fit(make_tims(cfg.exps, im, cfg.offsets, cfg.N), cfg.bands, cfg.N, all_models=True)
                return compact(source_summary(s), inf, pa)
            except Exception as ex:
                return dict(type='ERROR', err=repr(ex))

        out = dict(job, g=g, real=[], tune=[])
        if job['truth'] == 'ser':
            q = job['q']
            lam = max(job['d_obs'] - 1.0, 0.5)  # E[margin] = signal + 1 for one extra parameter
            ln = job['side'] * np.log(1.25)
            for _ in range(2):
                struct = 'serq%.2fn%.4f' % (q, np.exp(ln))
                cfg, flux = setup(struct)
                r = fit(cfg, struct, flux, 0.0, None)
                m = r.get('m', np.nan)
                out['tune'].append(dict(n=float(np.exp(ln)), m=m, type=r['type']))
                if not np.isfinite(m) or m <= 0:
                    ln = ln * 1.6  # no SER improvement measured: step outward
                else:
                    ln = ln * np.sqrt(lam / m)
                ln = float(np.clip(ln, np.log(0.45), np.log(2.2)))
            struct = 'serq%.2fn%.4f' % (q, np.exp(ln))
        else:
            struct = job['truth']
        cfg, flux = setup(struct)
        out.update(struct=struct, fwhm_r=cfg.fwhm_r, r_half=cfg.r_half)
        pa0 = cfg.rng.uniform(0, np.pi)
        out['noiseless'] = {t: fit(cfg, struct, flux, pa0, (s * np.exp(2j * pa0) if s else None))
                            for t, s in (('0', 0.0), ('p', g), ('m', -g))}
        out['noiseless']['pa'] = pa0
        for j in range(n_noise):
            pa = cfg.rng.uniform(0, np.pi)
            noise = cfg.noise()
            row = dict(pa=pa)
            row['0'] = fit(cfg, struct, flux, pa, None, noise)
            for d, unit in enumerate((1.0, 1j)):
                for tag, sg in (('p', g), ('m', -g)):
                    row[f'{d}_{tag}'] = fit(cfg, struct, flux, pa, sg * unit * np.exp(2j * pa), noise)
            out['real'].append(row)
        out['t'] = time.time() - t0
        return to_json(out)
    except Exception:
        return json.dumps(dict(job, error=traceback.format_exc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--g', type=float, default=0.02)
    p.add_argument('--noise', type=int, default=8)
    p.add_argument('--procs', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    jobs = json.load(open(a.jobs))
    if a.limit:
        jobs = jobs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {d['jid'] for d in map(json.loads, open(a.out)) if 'error' not in d}
    todo = [(j, a.g, a.noise) for j in jobs if j['jid'] not in done]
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
