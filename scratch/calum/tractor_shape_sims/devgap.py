"""Why do real compact red galaxies come out DEV in DR10 when simulated ones do not?

Every sim so far renders the truth with the same PsfEx model DR10 then fits with, on a zero sky with no
neighbours. Here the truth is rendered with a perturbed "true" PSF or background, and DR10.0.1's detection and
one_blob fit with the brick's unperturbed PsfEx model, as before:
    base      the PsfEx model itself (the sims to date)
    blurNN    the model convolved with a Gaussian that widens its FWHM by NN per cent (a core broader than the model)
    wingFF    (1 - f) model + f Moffat(alpha 1.5", beta 2.5), f = FF per cent (extra light at 1-5" the model lacks)
    pedPP     a constant +PP/100 sig1 per pixel on every exposure (an under-subtracted local sky)
Truths: a point source (to compare with free-fit Gaia stars, star_census.py) and constant-shape Sersic n = 1 and
n = 4 profiles at q 0.7 in red-galaxy colours; the second run (TRUTHS, VARIANTS env) adds n = 6 and 8 and a
nearly unresolved core in an exponential or n = 4 envelope ('pcexp30' etc., tsims.experiment.structure). Placements are red-census galaxies' res, S/N and brick (the Q jobs of
purity_red), stratified in res < 1.4. One fit with noise, one without, per (placement, truth, variant), with the
same noise realisation for every variant.

    python devgap.py jobs OUT_DIR jobs_q0.json,... [NPER_BIN]      # write OUT_DIR/jobs.json
    python devgap.py run  JOBS OUT.jsonl [PROCS]
"""
import json, os, sys, time, traceback
import numpy as np
import scipy.ndimage  # noqa: F401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TRUTHS = tuple(os.environ.get('TRUTHS', 'psf,rserq0.70n1.00,rserq0.70n4.00').split(','))
VARIANTS = tuple(os.environ.get('VARIANTS', 'base,blur05,blur10,blur20,wing02,wing05,wing10,ped03,ped10').split(','))
RES_BINS = [0.3, 0.5, 0.7, 1.0, 1.4]


def moffat_img(m, alpha_pix, beta):
    y, x = np.mgrid[:m, :m] - m // 2
    w = (1 + (x ** 2 + y ** 2) / alpha_pix ** 2) ** (-beta)
    return w / w.sum()


def true_psf(img, var, pix, fwhm):
    """The PSF the truth is rendered with: the PsfEx image perturbed as named (unit sum in the stamp)."""
    from scipy.ndimage import gaussian_filter
    if var == 'base' or var.startswith('ped'):
        return img
    if var.startswith('blur'):
        sig = fwhm * np.sqrt((1 + int(var[4:]) / 100) ** 2 - 1) / 2.3548
        out = gaussian_filter(img, sig, mode='constant')
        return out / out.sum()
    if var.startswith('wing'):
        f = int(var[4:]) / 100
        return (1 - f) * img + f * moffat_img(img.shape[0], 1.5 / pix, 2.5)
    raise KeyError(var)


def make_jobs(out, jobs, nper=60):
    os.makedirs(out, exist_ok=True)
    J = [j for f in jobs.split(',') for j in json.load(open(f))]
    rng = np.random.default_rng(1130)
    pick = []
    for z in (0, 1, 2):
        for lo, hi in zip(RES_BINS[:-1], RES_BINS[1:]):
            # res_obs, not the clipped res: the census galaxy's own catalogue value
            c = [j for j in J if j['z'] == z and lo <= j['res_obs'] < hi]
            if c:
                pick += [c[i] for i in rng.choice(len(c), min(nper, len(c)), replace=False)]
    W = []
    for p in pick:
        for t in TRUTHS:
            W.append(dict(p, jid=len(W), truth=t))
    json.dump(W, open(f'{out}/jobs.json', 'w'))
    print(len(pick), 'placements,', len(W), 'jobs', flush=True)


def one(job):
    try:
        from run import exps_for
        from boundary import compact
        from tsims.experiment import Config, build_galaxy, comp_blocks, images_from_blocks, snr_r, to_json, SED_RED
        from tsims.fit import make_tims, detect_and_fit, source_summary
        import tsims.render as R
        t0 = time.time()
        cfg = Config(job['brick'], exps_for(job['brick']), job['truth'], job['res_obs'] if job['truth'] != 'psf' else 0.5,
                     job['snr'], job['seed'])
        rng = np.random.default_rng(job['seed'] + 7)
        pa = float(rng.uniform(0, np.pi))
        noise = cfg.noise()
        if job['truth'] == 'psf':
            blocks = [[np.ones((N, N), complex)] for _, N, _ in cfg.grids]
            sed = [SED_RED[e.band] for e in cfg.exps]
        else:
            gal = build_galaxy(job['truth'], cfg.r_half, pa, 1.0)
            gal_blocks = comp_blocks(cfg, gal)
        out = dict(job, pa=pa, fwhm_r=cfg.fwhm_r, r_half=cfg.r_half if job['truth'] != 'psf' else 0.0)
        for var in VARIANTS:
            cfg.PF = [R.psf_ft(true_psf(e.psf_img, var, e.pix, e.fwhm), n) for e, n in zip(cfg.exps, cfg.Ns)]
            if job['truth'] == 'psf':
                im = [R.image_from_block(blocks[gi][0] * s, PF, dx, dy)
                      for PF, (dx, dy), gi, s in zip(cfg.PF, cfg.offsets, cfg.grid_of, sed)]
            else:
                im = images_from_blocks(cfg, gal, gal_blocks)
            if var == 'base':
                flux_r = cfg.snr / snr_r(cfg, im)  # the same flux for every variant
            im = [a * flux_r for a in im]
            ped = int(var[3:]) / 100 if var.startswith('ped') else 0.0
            im = [a + ped * e.sig1 for a, e in zip(im, cfg.exps)]
            row = {}
            for tag, imgs in (('0', [a + n for a, n in zip(im, noise)]), ('noiseless', im)):
                try:
                    s, _, inf = detect_and_fit(make_tims(cfg.exps, imgs, cfg.offsets, cfg.N), cfg.bands, cfg.N, all_models=True)
                    row[tag] = compact(source_summary(s), inf, pa)
                except Exception as ex:
                    row[tag] = dict(type='ERROR', err=repr(ex))
            out[var] = row
        out['t'] = time.time() - t0
        return to_json(out)
    except Exception:
        return json.dumps(dict(job, error=traceback.format_exc()))


def run(jobs, out, procs=94):
    import tsims.experiment, tsims.fit  # noqa: E401,F401  imported in the parent, as purity.py
    import tractor, legacypipe.oneblob, legacypipe.detection  # noqa: E401,F401
    J = json.load(open(jobs))
    if os.environ.get('LIMIT'):
        J = J[:int(os.environ['LIMIT'])]
    done = set()
    if os.path.exists(out):
        done = {d['jid'] for d in map(json.loads, open(out)) if 'error' not in d}
    todo = [j for j in J if j['jid'] not in done]
    print(len(todo), 'to run,', len(done), 'done', flush=True)
    from multiprocessing import Pool
    with open(out, 'a') as f, Pool(procs, maxtasksperchild=10) as pool:
        for i, line in enumerate(pool.imap_unordered(one, todo, chunksize=2)):
            f.write(line + '\n'); f.flush()
            if i % 200 == 0:
                print(i, 'done', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'jobs':
        make_jobs(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:5]))
    else:
        run(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:5]))
