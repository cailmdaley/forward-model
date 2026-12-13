"""Fit one exposure's PSF with PSFEx under each star-selection variant and measure every model at a fixed
set of stars.

  python fit_sel.py <exposure dir (unpacked package2)> <gaia.npz> <out.npz> [--colours colours.npz] [variant ...]

Runs inside the ShapePipe container (PSFEx 3.21.1, the binary run 1 used).

Objects. Candidates are the packaged superset (FLAGS == 0, IMAFLAGS_ISO == 0, a wide size window), each
with its SExtractor row and stamp. Each is matched to Gaia DR3 (0.7", positions moved to the exposure's
epoch) and, where a table is given, to the star-selection thread's tile colours (g-i and its purity verdict).

Test set. A fixed fifth of the candidates (hash of exposure, CCD, NUMBER) is held out of EVERY fit, so
every variant is scored on the same stars; the scoring scripts use the test stars that Gaia confirms as
single stars (size-blind truth) and, separately, the test stars each selection would have kept.

Variants (VARIANTS below) are selections of training stars; one PSFEx fit per CCD each. For every object
in the measured set (Gaia-matched or selected by any variant, 16.5 < MAG_AUTO < 22.5) the star's HSM moments
are recorded once, and per variant the model's HSM moments drawn centred (ShapePipe's galaxy path) and at
the star's sub-pixel position (PSFEx's fitting convention).
"""
import sys, os, glob, subprocess, shutil, time, re, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from psfmodel import fix_ldac_imhead, ldac_header, detsec, PSFExModel, star_offset, local_jac, hsm

CONF = '/project/6001537/cdaley/sp-products/fir-b0001/code/workflow/config/cfis/default.psfex'
S07 = dict(PSF_SAMPLING='0.7', PSF_SIZE='73,73')
EXPDIR = '/project/def-mjhudson/unions-wl/exposures'

# kind 'box': run 1's rule, FWHM_IMAGE within nsig locus widths of setools' mode, mag window (lo, hi)
# kind 'gaia': Gaia-confirmed single stars only
# kind 'seed': Gaia-seeded locus in `size`, grown to fainter stars by size (see seeded())
# pure: drop Gaia-flagged non-stars / non-single stars; purec: also the tile-colour verdict; thin: keep a
# random fraction; red: drop stars redder than this g-i (tile colours) or the BP-RP equivalent
V = lambda **k: dict(dict(kind='box', lo=18., hi=22., nsig=3., pure=False, purec=False, thin=1., over=S07, size='FWHM_IMAGE',
                          bdes=False, red=None, notest=False, hold=None, noseed=False), **k)
VARIANTS = {
    'box_s1':   V(over={}),                       # run 1's selection at run 1's sampling
    'box':      V(),                              # run 1's selection at 0.7 px (shapepipe edge)
    'box_pure': V(pure=True),
    'box_purec': V(pure=True, purec=True),
    'b17':      V(lo=17.), 'b175': V(lo=17.5), 'b185': V(lo=18.5), 'b19': V(lo=19.), 'b195': V(lo=19.5),
    'f21':      V(hi=21.), 'f215': V(hi=21.5), 'f225': V(hi=22.5), 'f23': V(hi=23.),
    'n2':       V(nsig=2.), 'n4': V(nsig=4.), 'n6': V(nsig=6.),
    'thin50':   V(thin=.5), 'thin25': V(thin=.25),
    'gaia':     V(kind='gaia'), 'gaia17': V(kind='gaia', lo=17.),
    'seed_fwhm': V(kind='seed', pure=True),
    'seed_twin': V(kind='seed', pure=True, size='T_WIN'),
    'seed_twin_f225': V(kind='seed', pure=True, size='T_WIN', hi=22.5),
    'new':      V(kind='seed', pure=True, size='T_WIN', bdes=True),           # DES-like bright limit
    'new_s1':   V(kind='seed', pure=True, size='T_WIN', bdes=True, over={}),
    'new_c':    V(kind='seed', pure=True, purec=True, size='T_WIN', bdes=True),
    'new_blue': V(kind='seed', pure=True, purec=True, size='T_WIN', bdes=True, red=2.0),
    # round 2: which part of purity matters, and the best combination
    'box_nobin': V(pure='bin'), 'box_noext': V(pure='ext'), 'box_pure_f225': V(pure=True, hi=22.5),
    'seed_twin_f23': V(kind='seed', pure=True, size='T_WIN', hi=23.),
    'seed_twin_f225_n4': V(kind='seed', pure=True, size='T_WIN', hi=22.5, nsig=4.),
    'seed_twin_f225_s1': V(kind='seed', pure=True, size='T_WIN', hi=22.5, over={}),
    # round 3: the patch as drafted (non-single stars out, to 22.5); seeded locus fitted without the test stars
    'box_nobin_f225': V(pure='bin', hi=22.5),
    'seedx_f225_n4': V(kind='seed', pure=True, size='T_WIN', hi=22.5, nsig=4., notest=True),
    'seedx_nobin_f225_n4': V(kind='seed', pure='bin', size='T_WIN', hi=22.5, nsig=4., notest=True),
    'seedx_nobin_f225_n5': V(kind='seed', pure='bin', size='T_WIN', hi=22.5, nsig=5., notest=True),
}
# round 4: what the reserve costs, and out-of-fold residuals. Sample A = seedx_nobin_f225_n4; `hold` lists the
# twentieths (hash bin hb, 0..19) kept out of the fit and of the locus. The standard test fifth is hb in {0,5,10,15}.
_A = dict(kind='seed', pure='bin', size='T_WIN', hi=22.5, nsig=4., notest=True)
VARIANTS.update({'A_full': V(hold=[], **_A), 'A_h05': V(hold=[0], **_A), 'A_h10': V(hold=[0, 5], **_A),
                 'A_h40': V(hold=[0, 5, 10, 15, 1, 6, 11, 16], **_A),
                 'A_h60': V(hold=[0, 5, 10, 15, 1, 6, 11, 16, 2, 7, 12, 17], **_A)})
# round 5: the same selection as ShapePipe code would make it: SETools' seed_locus() from our clone, per CCD, fixed constants
VARIANTS.update({'fn_n4': V(kind='fn', pure='bin', hi=22.5, nsig=4., notest=True),
                 'fn_n4_full': V(kind='fn', pure='bin', hi=22.5, nsig=4., notest=True, hold=[]),
                 'fn_n4_noseed': V(kind='fn', pure='bin', hi=22.5, nsig=4., noseed=True),      # locus from the size histogram alone
                 'fn_n4_noseed_all': V(kind='fn', pure=False, hi=22.5, nsig=4., noseed=True),  # ... and no Gaia at all
                 'fn_n3': V(kind='fn', pure='bin', hi=22.5, nsig=3., notest=True), 'fn_n5': V(kind='fn', pure='bin', hi=22.5, nsig=5., notest=True)})
VARIANTS.update({f'A_k{k}': V(hold=[k, k + 5, k + 10, k + 15], **_A) for k in range(1, 5)})   # folds 1-4; fold 0 is seedx_nobin_f225_n4


def held(C, v):
    return C['test'] if v['hold'] is None else np.isin(C['hb'], v['hold'])


def psfex(cat, outdir, over):
    args = ['psfex', cat, '-c', CONF, '-PSF_DIR', outdir, '-OUTCAT_NAME', f'{outdir}/out.cat',
            '-CHECKPLOT_TYPE', 'NONE', '-CHECKIMAGE_TYPE', 'NONE', '-VERBOSE_TYPE', 'QUIET']
    for k, v in over.items():
        args += [f'-{k}', str(v)]
    subprocess.run(args, capture_output=True, text=True)
    psf = glob.glob(f'{outdir}/*.psf')
    return psf[0] if psf else None


def xyz(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def clipped(x, nsig=4., it=10):
    """Iteratively clipped mean and sigma (MAD-scaled first pass, as robust as DES's 4-sigma clipped mean)."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    mu, sd = np.median(x), 1.4826 * np.median(np.abs(x - np.median(x)))
    for _ in range(it):
        k = np.abs(x - mu) <= nsig * max(sd, 1e-6)
        if k.sum() < 3:
            break
        mu2, sd2 = x[k].mean(), x[k].std()
        if abs(mu2 - mu) < 1e-6 and abs(sd2 - sd) < 1e-6:
            break
        mu, sd = mu2, sd2
    return mu, sd


def load(d, E):
    """Candidate table (concatenated over CCDs) with stamps left in the per-CCD HDUs."""
    hd, rows, hdrs, stat = {}, [], {}, {}
    # numeric CCD order: the files are not zero-padded, and the columns below are concatenated in sorted(hd) order
    ccdof = lambda f: int(re.search(r'-(\d+)\.fits$', f).group(1))
    for f in sorted(glob.glob(f'{d}/cand/cand-{E}-*.fits'), key=ccdof):
        c = ccdof(f)
        h = fits.open(f)
        hd[c] = h
        hdrs[c] = ldac_header(h)
        t = h[2].data
        sf = f'{d}/stat/star_stat-{E}-{c}.txt'
        mode = lo = hi = np.nan
        if os.path.exists(sf):
            txt = open(sf).read()
            g = lambda p: (float(re.search(p + r' = (\S+)', txt).group(1)) if re.search(p + r' = (\S+)', txt) else np.nan)
            mode, lo, hi = g(r'Mode fwhm used \(pix\)'), g(r'Min fwhm cut \(pix\)'), g(r'Max fwhm cut \(pix\)')
        stat[c] = (mode, (hi - lo) / 6)
        for k in range(len(t)):
            rows.append((c, k))
    ccd = np.array([r[0] for r in rows]); row = np.array([r[1] for r in rows])
    col = lambda n: np.concatenate([np.asarray(hd[c][2].data[n], float) for c in sorted(hd)])
    C = dict(ccd=ccd, row=row)
    for n in ['NUMBER', 'MAG_AUTO', 'FWHM_IMAGE', 'FLUX_RADIUS', 'SNR_WIN', 'MU_MAX', 'XWIN_IMAGE', 'YWIN_IMAGE',
              'XWIN_WORLD', 'YWIN_WORLD', 'X2WIN_IMAGE', 'Y2WIN_IMAGE', 'XYWIN_IMAGE', 'ELLIPTICITY', 'FLAGS', 'IMAFLAGS_ISO']:
        C[n] = col(n)
    assert all(C['NUMBER'][i] == hd[int(ccd[i])][2].data['NUMBER'][int(row[i])] for i in range(0, len(ccd), 37))
    C['T_WIN'] = C['X2WIN_IMAGE'] + C['Y2WIN_IMAGE']
    C['mode'] = np.array([stat[c][0] for c in ccd]); C['width'] = np.array([stat[c][1] for c in ccd])
    cat = fits.getdata(f'{d}/cat.fits', 1)
    key = {(int(c), int(n)): (bool(a), bool(b)) for c, n, a, b in zip(cat['CCD'], cat['NUMBER'], cat['R1_TRAIN'], cat['R1_RESERVE'])}
    m = np.array([key.get((int(c), int(n)), (False, False)) for c, n in zip(ccd, C['NUMBER'])])
    C['r1_train'], C['r1_reserve'] = m[:, 0], m[:, 1]
    return hd, hdrs, C


def gaia_match(C, G, E):
    """Gaia columns at each candidate (NaN / False without a match within 0.7")."""
    mjd = fits.getheader(f'{EXPDIR}/{E}p.fits.fz', 0)['MJD-OBS']
    dt = (mjd - 57388.5) / 365.25                       # years since Gaia DR3's epoch, 2016.0
    m = G['exp'] == int(E)
    g = {k: G[k][m] for k in G.files if k not in ('exp', 'centres')}
    ra = g['ra'] + np.nan_to_num(g['pmra']) * dt / 3.6e6 / np.cos(np.deg2rad(g['dec']))
    dec = g['dec'] + np.nan_to_num(g['pmdec']) * dt / 3.6e6
    tree = cKDTree(xyz(ra, dec))
    d, i = tree.query(xyz(C['XWIN_WORLD'], C['YWIN_WORLD']), distance_upper_bound=np.radians(0.7 / 3600))
    mt = np.isfinite(d)
    i = np.clip(i, 0, len(ra) - 1)
    col = lambda k: np.where(mt, g[k][i].astype(float), np.nan)
    pm = np.hypot(col('pmra') / col('pmra_error'), col('pmdec') / col('pmdec_error'))
    astro = np.nan_to_num(pm) > 5
    astro |= np.nan_to_num(col('parallax') / col('parallax_error')) > 5
    # another Gaia source within 2" (DES Y6 removes such pairs)
    nn = np.array([len(x) for x in tree.query_ball_point(xyz(ra, dec), np.radians(2. / 3600))]) > 1
    close = mt & nn[i]
    binary = mt & ((col('ruwe') > 1.4) | (col('ipd_frac_multi_peak') > 2) | (col('non_single_star') > 0) | close)
    ext = mt & ~astro & ((col('astrometric_excess_noise_sig') > 2) | (col('in_galaxy_candidates') > 0)
                         | (col('in_qso_candidates') > 0) | (col('classprob_dsc_combmod_star') < 0.5))
    out = dict(g_match=mt, g_astro=mt & astro, g_binary=binary, g_ext=ext, g_bad=binary | ext,
               g_clean=mt & astro & ~binary, G=col('phot_g_mean_mag'), bp_rp=col('bp_rp'), ruwe=col('ruwe'),
               g_multipeak=col('ipd_frac_multi_peak'), g_aen_sig=col('astrometric_excess_noise_sig'), g_close=close)
    return out, dt


def colour_match(C, path):
    """g-i and purity verdict from the star-selection thread's tile table (RA, DEC, gi, REMOVE, NO_VERDICT)."""
    n = len(C['ccd'])
    out = dict(gi=np.full(n, np.nan), c_remove=np.zeros(n, bool), c_has=np.zeros(n, bool))
    if not path or not os.path.exists(path):
        return out
    T = np.load(path)
    box = (np.abs(T['DEC'] - np.median(C['YWIN_WORLD'])) < 1.0)
    ra, dec = T['RA'][box], T['DEC'][box]
    if len(ra) == 0:
        return out
    d, i = cKDTree(xyz(ra, dec)).query(xyz(C['XWIN_WORLD'], C['YWIN_WORLD']), distance_upper_bound=np.radians(0.5 / 3600))
    mt = np.isfinite(d); i = np.clip(i, 0, len(ra) - 1)
    out['gi'] = np.where(mt, T['gi'][box][i], np.nan)
    out['c_remove'] = mt & T['REMOVE'][box][i].astype(bool)
    out['c_has'] = mt & ~T['NO_VERDICT'][box][i].astype(bool)
    return out


def seeded(C, v, lo):
    """DES-like: Gaia-confirmed single stars define each CCD's size locus; every candidate in the magnitude
    window within nsig of it is a star. The locus is mu_ccd (1 + c (mag - 19)), c fitted over the exposure
    (Piff's SizeMag also fits the locus linearly in magnitude); its width is the Gaia stars' own scatter
    with a noise term, sigma_rel^2 = a^2 + (b / SNR)^2, a and b fitted over the exposure."""
    s = C[v['size']]
    gcl = C['g_clean'] & ~held(C, v) if v['notest'] else C['g_clean']      # notest: the locus never sees a held-out star
    seed = gcl & (C['MAG_AUTO'] > lo) & (C['MAG_AUTO'] < 20.5)
    mu = np.full(len(s), np.nan)
    for c in np.unique(C['ccd']):
        k = C['ccd'] == c
        ks = k & seed
        if ks.sum() >= 8:
            mu[k] = clipped(s[ks])[0]
    if not np.isfinite(mu).any():
        return np.zeros(len(s), bool), dict(a=np.nan, b=np.nan, c=np.nan, nfall=40)
    # CCDs with too few Gaia seeds: the exposure's seed size scaled by the CCD's own run-1 mode (FWHM, or its square for T)
    p = 2. if v['size'] == 'T_WIN' else 1.
    good = np.isfinite(mu) & np.isfinite(C['mode'])
    scale = np.median(mu[good] / C['mode'][good] ** p) if good.any() else np.nan
    fall = ~np.isfinite(mu) & np.isfinite(C['mode'])
    mu[fall] = scale * C['mode'][fall] ** p
    nfall = len(np.unique(C['ccd'][fall]))
    ref = gcl & (C['MAG_AUTO'] > lo) & np.isfinite(mu)
    r = s / mu - 1
    ok = ref & (np.abs(r) < 0.5)
    if ok.sum() < 30:
        return np.zeros(len(s), bool), dict(a=np.nan, b=np.nan, c=np.nan, nfall=nfall)
    for _ in range(3):                                   # slope with magnitude, clipped
        cfit = np.polyfit(C['MAG_AUTO'][ok] - 19, r[ok], 1)
        res = r - np.polyval(cfit, C['MAG_AUTO'] - 19)
        sd = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok])))
        ok = ref & (np.abs(res) < 4 * sd)
    res = r - np.polyval(cfit, C['MAG_AUTO'] - 19)
    # noise model from the Gaia stars: robust scatter in bins of SNR
    sn = C['SNR_WIN']
    q = np.quantile(sn[ok], np.linspace(0, 1, 9))
    xs, ys = [], []
    for a_, b_ in zip(q[:-1], q[1:]):
        kb = ok & (sn >= a_) & (sn <= b_)
        if kb.sum() > 10:
            xs.append(np.median(sn[kb])); ys.append((1.4826 * np.median(np.abs(res[kb] - np.median(res[kb])))) ** 2)
    if len(xs) >= 2:
        A = np.c_[np.ones(len(xs)), 1 / np.array(xs) ** 2]
        coef, *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
        a2, b2 = max(coef[0], 1e-8), max(coef[1], 0.)
    else:                                                # too few seeds for a noise model: their overall scatter
        a2, b2 = (1.4826 * np.median(np.abs(res[ok] - np.median(res[ok])))) ** 2, 0.
    sig = np.sqrt(a2 + b2 / np.maximum(sn, 1.) ** 2)
    sel = np.isfinite(mu) & (np.abs(res) < v['nsig'] * sig) & (C['MAG_AUTO'] > lo) & (C['MAG_AUTO'] < v['hi'])
    return sel, dict(a=float(np.sqrt(a2)), b=float(np.sqrt(b2)), c=float(cfit[0]), nfall=int(nfall))


def select(C, v, rng, info):
    lo = v['lo']
    if v['bdes']:           # DES Y6: nothing brighter than 1.2 mag below the brightest unsaturated star
        lo = max(C['m_bright'] + 1.2, 16.)
    if v['kind'] == 'box':
        sel = (np.abs(C['FWHM_IMAGE'] - C['mode']) <= v['nsig'] * C['width']) & (C['MAG_AUTO'] > lo) & (C['MAG_AUTO'] < v['hi'])
    elif v['kind'] == 'gaia':
        sel = C['g_clean'] & (C['MAG_AUTO'] > lo) & (C['MAG_AUTO'] < v['hi'])
    elif v['kind'] == 'fn':
        import importlib.util
        sp = importlib.util.spec_from_file_location('sp_str_handler', '/scratch/cmurray/shapepipe-starsel/src/shapepipe/pipeline/str_handler.py')
        sh = importlib.util.module_from_spec(sp); sp.loader.exec_module(sh)
        seedflag = C['g_clean'] & ~held(C, v) & (not v['noseed'])
        ns = np.full(len(C['ccd']), np.inf)
        for c in np.unique(C['ccd']):
            k = C['ccd'] == c
            ns[k] = sh.locus_nsigma(C['T_WIN'][k], C['MAG_AUTO'][k], C['SNR_WIN'][k], seedflag[k])
        sel = (ns < v['nsig']) & (C['MAG_AUTO'] > lo) & (C['MAG_AUTO'] < v['hi'])
    else:
        sel, fit = seeded(C, v, lo)
        info.update(fit)
    if v['pure']:
        sel &= ~C[{'bin': 'g_binary', 'ext': 'g_ext'}.get(v['pure'], 'g_bad')]
    if v['purec']:
        sel &= ~C['c_remove']
    if v['red'] is not None:       # g-i where the tile has it, else Gaia BP-RP (g-i ~ 1.25 (BP-RP) - 0.1 for dwarfs)
        gi = np.where(np.isfinite(C['gi']), C['gi'], 1.25 * C['bp_rp'] - 0.1)
        sel &= ~(gi > v['red'])
    if v['thin'] < 1:
        sel &= C['u'] < v['thin']          # one fixed draw per object: thin25 is a subset of thin50
    info['lo'] = float(lo)
    return sel


def _call(task):
    return _do_ccd(task)


def main():
    args = sys.argv[1:]
    cpath = None
    if '--colours' in args:
        i = args.index('--colours'); cpath = args[i + 1]; del args[i:i + 2]
    d, gpath, outf = args[:3]
    want = args[3:] or list(VARIANTS)
    E = os.path.basename(d.rstrip('/'))
    work = os.path.join(os.environ.get('SLURM_TMPDIR', '/tmp'), f'work-{E}')
    os.makedirs(work, exist_ok=True)
    hd, hdrs, C = load(d, E)
    gm, dt = gaia_match(C, np.load(gpath), E)
    C.update(gm)
    C.update(colour_match(C, cpath))
    n = len(C['ccd'])
    # the exposure's brightest unsaturated star: 1st percentile of FLAGS == 0 Gaia stars on the size locus
    onloc = C['g_clean'] & (np.abs(C['FWHM_IMAGE'] / C['mode'] - 1) < 0.1)
    C['m_bright'] = float(np.percentile(C['MAG_AUTO'][onloc], 1)) if onloc.sum() > 20 else 16.8
    h = (C['NUMBER'].astype(np.int64) * 2654435761 + C['ccd'].astype(np.int64) * 40503 + int(E) * 7919) % 2 ** 32
    C['test'] = (h >> 7) % 5 == 0
    C['hb'] = ((h >> 7) % 20).astype(int)
    # distance to the nearest other candidate on the same exposure [arcsec]
    C['nnd'] = np.degrees(cKDTree(xyz(C['XWIN_WORLD'], C['YWIN_WORLD'])).query(xyz(C['XWIN_WORLD'], C['YWIN_WORLD']), k=2)[0][:, 1]) * 3600
    rng = np.random.default_rng(int(E))
    C['u'] = rng.random(n)

    sels, meta = {}, {}
    for name in want:
        info = {}
        sels[name] = select(C, VARIANTS[name], rng, info)
        meta[name] = info
    anysel = np.zeros(n, bool)
    for s in sels.values():
        anysel |= s
    meas = (C['MAG_AUTO'] > 16.5) & (C['MAG_AUTO'] < 22.5) & (C['g_match'] | anysel)
    idx = np.flatnonzero(meas)

    # star moments, phases, local WCS at the measured set
    jac = {c: local_jac(hdrs[c]) for c in hdrs}
    S = np.full((len(idx), 4), np.nan); ph = np.zeros((len(idx), 2))
    for j, k in enumerate(idx):
        c = int(C['ccd'][k]); r = hd[c][2].data[int(C['row'][k])]
        vig = np.asarray(r['VIGNET'], float)
        x, y = C['XWIN_IMAGE'][k], C['YWIN_IMAGE'][k]
        try:
            S[j] = hsm(vig, jac[c](x, y), vig <= -1e30)
            ph[j] = star_offset(r, hdrs[c])
        except Exception:
            pass
    out = {f'c_{k}': v[idx] for k, v in C.items() if isinstance(v, np.ndarray)}
    out['star'] = S; out['phase'] = ph
    out['xfp'] = np.array([detsec(hdrs[int(c)])[0] + detsec(hdrs[int(c)])[1] * (x - 1) for c, x in zip(C['ccd'][idx], C['XWIN_IMAGE'][idx])])
    out['yfp'] = np.array([detsec(hdrs[int(c)])[2] + detsec(hdrs[int(c)])[3] * (y - 1) for c, y in zip(C['ccd'][idx], C['YWIN_IMAGE'][idx])])
    # the whole candidate table, without stamps, for the diagnosis (size-magnitude plane, completeness, purity)
    for k in ['ccd', 'MAG_AUTO', 'FWHM_IMAGE', 'T_WIN', 'FLUX_RADIUS', 'MU_MAX', 'SNR_WIN', 'ELLIPTICITY', 'mode', 'width',
              'g_match', 'g_astro', 'g_clean', 'g_bad', 'g_binary', 'g_ext', 'G', 'bp_rp', 'gi', 'c_remove', 'c_has', 'test',
              'r1_train', 'r1_reserve']:
        out[f'all_{k}'] = C[k].astype(np.float32) if C[k].dtype == float else C[k]
    for name in want:
        out[f'all_sel_{name}'] = sels[name]

    ccds = sorted(hd)
    ncpu = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    byccd = {c: np.flatnonzero(C['ccd'][idx] == c) for c in ccds}

    def do_ccd(task):
        # one PSFEx fit on one CCD's training stars, then the model's moments at that CCD's measured stars
        name, c = task
        v = VARIANTS[name]
        k = np.flatnonzero(sels[name] & ~held(C, v) & (C['ccd'] == c))
        js = byccd[c]; r8 = np.full((len(js), 8), np.nan)
        if len(k) < 5:
            return name, c, len(k), 0, np.nan, r8
        wd = f'{work}/{name}/{c}'
        shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)
        cat = f'{wd}/in.fits'
        h = hd[c]
        fits.HDUList([fits.PrimaryHDU(), h[1], fits.BinTableHDU(h[2].data[C['row'][k].astype(int)], header=h[2].header)]).writeto(cat, overwrite=True)
        fix_ldac_imhead(cat)
        p = psfex(cat, wd, v['over'])
        m = PSFExModel(p) if p else None
        shutil.rmtree(wd, ignore_errors=True)
        if m is None or m.accepted < 1:
            return name, c, len(k), 0, np.nan, r8
        for i, j in enumerate(js):
            kk = idx[j]
            x, y = C['XWIN_IMAGE'][kk], C['YWIN_IMAGE'][kk]
            J = jac[c](x, y)
            try:
                r8[i, :4] = hsm(m.render(x, y, 0, 0), J)
                r8[i, 4:] = hsm(m.render(x, y, ph[j, 0], ph[j, 1]), J)
            except Exception:
                pass
        return name, c, len(k), m.accepted, m.chi2, r8

    import multiprocessing as mp
    globals()['_do_ccd'] = do_ccd
    t0 = time.time()
    tasks = [(name, c) for name in want for c in ccds]
    with mp.get_context('fork').Pool(ncpu) as pool:
        results = pool.map(_call, tasks, chunksize=1)
    for name in want:
        res = np.full((len(idx), 8), np.nan); ntr = np.zeros(40, int); acc = np.zeros(40, int); chi = np.full(40, np.nan)
        for nm, c, nk, a, x2, r8 in results:
            if nm == name:
                ntr[c] = nk; acc[c] = a; chi[c] = x2; res[byccd[c]] = r8
        out[f'{name}_cen'] = res[:, :4]; out[f'{name}_pha'] = res[:, 4:]
        out[f'{name}_ntrain'] = ntr
        out[f'{name}_accepted'] = acc
        out[f'{name}_chi2'] = chi
        meta[name]['ntrain'] = int(ntr.sum()); meta[name]['nacc'] = int(acc.sum())
        print(E, name, json.dumps(meta[name]), flush=True)
    print(E, 'fits took', round(time.time() - t0), 's on', ncpu, 'cpus', flush=True)
    meta['_exp'] = dict(m_bright=C['m_bright'], dt=dt, ncand=int(n), nmeas=int(len(idx)))
    out['meta'] = np.array(json.dumps(meta))
    np.savez_compressed(outf, **out)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
