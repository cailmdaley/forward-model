"""Step-0 check: does ngmix in the true-PSF arm receive the truth PSF at the galaxy's position?

On one tile of the dry run (253.246, branch 1z2z):
1. The .psf files the arm persisted for each exposure are byte-identical to the generator's truth models, and the
   stamp arm's are not.
2. ShapePipe's own multi-epoch psfex_interp (process_me, STAMP_PHASE on, as in the arm) is replayed on the dry run's
   tile catalogue and WCS log twice: with the truth .psf and with the stamp arm's refit .psf. Per object, the HSM size
   of each replay, averaged over epochs, is set against ngmix's own fit to the PSF it was given
   (NGMIX_T_PSF_ORIG_NOSHEAR) in the true-PSF and the stamp catalogues. The true arm must track the truth replay and
   the stamp arm the refit replay.
3. At a few galaxy positions the true arm's stamp (the replay's, from the same code) is compared with GalSim's own
   rendering of the truth model there (galsim.des.DES_PSFEx, at the same sub-pixel phase), beside the refit's.

Run in the ShapePipe image with the branch's src first on PYTHONPATH. usage: python dry_check.py OUTDIR
"""
import faulthandler, glob, json, logging, os, sys, tarfile, time
faulthandler.dump_traceback_later(int(os.environ.get('DUMP_EVERY', 600)), repeat=True)
import h5py
import numpy as np
import galsim, galsim.des
from sqlitedict import SqliteDict
from shapepipe.modules.psfex_interp_package import psfex_interp as PI

OUT = sys.argv[1]
TILE, NUM, SIM = '253.246', '-253-246', '1z2z_skills_river1'
TRUE = f'/scratch/cmurray/psf_improved/truepsf/dry/true/{SIM}'
STAMP = f'/scratch/cmurray/psf_improved/twin/g2c25/stamp/{SIM}'
TRUTH = '/project/def-mjhudson/cdaley/unions/data/image-sims/exp_psf'
tdir = f'{TRUE}/sp_run/tiles/{TILE[:2]}/{TILE}/output'
sexcat = sexcat_tile = f'{tdir}/run_sp_tile_Sx/sextractor_runner/output/sexcat{NUM}.fits'
wcslog = f'{tdir}/run_sp_tile_Mh_exp/merge_headers_runner/output/log_exp_headers{NUM}.sqlite'
exps = open(f'{tdir}/run_sp_tile_Fe/find_exposures_runner/output/exp_numbers{NUM}.txt').read().split()
os.makedirs(OUT, exist_ok=True)
log = logging.getLogger('dry_check'); logging.basicConfig(level=logging.WARNING)
res = {'tile': TILE, 'sim': SIM, 'exposures': exps}


def psf_members(tar):
    with tarfile.open(tar) as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.name.endswith('.psf')}


# 1. byte identity, and unpack each set for the replay
same = diff_stamp = n = 0
for kind in ('truth', 'refit'):
    os.makedirs(f'{OUT}/{kind}', exist_ok=True)
for e in exps:
    truth = psf_members(f'{TRUTH}/{e}.tar')
    arm = psf_members(glob.glob(f'{TRUE}/sp_products/exp/*/{e}/psf/{e}.tar')[0])
    refit = psf_members(glob.glob(f'{STAMP}/sp_products/exp/*/{e}/psf/{e}.tar')[0])
    for k, v in truth.items():
        n += 1
        same += arm.get(k) == v
        diff_stamp += refit.get(k) not in (None, v)
        open(f'{OUT}/truth/{k}', 'wb').write(v)
    for k, v in refit.items():
        open(f'{OUT}/refit/{k}', 'wb').write(v)
res['bytes'] = dict(truth_models=n, true_arm_identical=int(same), stamp_arm_differs=int(diff_stamp),
                    true_arm_extra=sorted(set(arm) - set(truth)))
print('1.', res['bytes'], flush=True)

# 2. replay psfex_interp multi-epoch, as tile_vignets runs it (config_tile_PiViVi_psfex.ini, STAMP_PHASE True), on a
# random 1,500 objects of the tile (the whole tile, twice with HSM shapes, outruns an hour): every table HDU of the
# SExtractor catalogue whose rows align with the objects (the object table and its EPOCH tables) is cut the same way
from astropy.io import fits
with fits.open(sexcat) as hl:
    nobj = len(hl[2].data)
    keep = np.zeros(nobj, bool); keep[np.random.default_rng(0).choice(nobj, min(int(os.environ.get('N_REPLAY', 1500)), nobj), replace=False)] = True
    for h in hl:
        if isinstance(h, fits.BinTableHDU) and len(h.data) == nobj:
            h.data = h.data[keep]
    sexcat = f'{OUT}/sexcat_subset{NUM}.fits'
    hl.writeto(sexcat, overwrite=True)
res['replay_objects'] = int(keep.sum())
rep = {}
for kind in ('truth', 'refit'):
    od = f'{OUT}/replay_{kind}'; os.makedirs(od, exist_ok=True)
    pi = PI.PSFExInterpolator(None, sexcat, od, NUM, log, ['XWIN_WORLD', 'YWIN_WORLD'], True, 22, 2, True, 1.1)
    t0 = time.time()
    pi.process_me([f'{OUT}/{kind}'], 'star_split_ratio_80', wcslog)
    print(f'   replay {kind}: {time.time() - t0:.0f} s', flush=True)
    with SqliteDict(f'{od}/galaxy_psf{NUM}.sqlite') as db:   # one read: per-key SqliteDict lookups take ~0.1 s each
        rep[kind] = dict(db.items())


def mean_T(entry):
    if entry == 'empty':
        return np.nan
    t = [v['SHAPES']['HSM_T_PSF'] for v in entry.values()
         if v['SHAPES'].get('HSM_FLAG_PSF', 0) == 0]
    return np.mean(t) if t else np.nan


def cat(root):
    d = h5py.File(f'{root}/sp_products/final_cat_{SIM}.hdf5', 'r')[f'patches/{SIM}/{TILE}'][:]
    return {int(i): t for i, t in zip(d['NUMBER'], d['NGMIX_T_PSF_ORIG_NOSHEAR'])}


cats = {'true arm': cat(TRUE), 'stamp arm': cat(STAMP)}
ids = sorted(set(cats['true arm']) & set(cats['stamp arm']) & {int(k) for k in rep['truth']})
hsm = {k: np.array([mean_T(rep[k].get(str(i), 'empty')) for i in ids]) for k in rep}
ng = {k: np.array([cats[k][i] for i in ids]) for k in cats}
res['replay'] = {}
for c in ng:
    for k in hsm:
        x = np.log(ng[c] / hsm[k]); ok = np.isfinite(x)
        x = x[ok]; med = np.median(x)
        res['replay'][f'{c} vs {k} replay'] = dict(n=int(ok.sum()), median_log_ratio=float(med),
                                                   scatter_mad=float(1.4826 * np.median(np.abs(x - med))))
print('2. ngmix T_PSF / HSM T of the replay (log ratio; small MAD = same PSF):', flush=True)
for k, v in res['replay'].items():
    print(f'   {k:28s} n {v["n"]:6d}  median {v["median_log_ratio"]:+.5f}  MAD {v["scatter_mad"]:.5f}')
# the stamp-vs-truth size change, object by object, as each catalogue and the replays see it
d_rep = np.log(hsm['refit'] / hsm['truth']); d_cat = np.log(ng['stamp arm'] / ng['true arm'])
ok = np.isfinite(d_rep) & np.isfinite(d_cat)
res['size_change'] = dict(replay_median=float(np.median(d_rep[ok])), catalogue_median=float(np.median(d_cat[ok])),
                          correlation=float(np.corrcoef(d_rep[ok], d_cat[ok])[0, 1]),
                          slope_catalogue_on_replay=float(np.polyfit(d_rep[ok], d_cat[ok], 1)[0]),
                          rms_replay=float(d_rep[ok].std()), rms_catalogue=float(d_cat[ok].std()), n=int(ok.sum()))
print('   ln T(refit)/T(truth): replay median %+.4f, catalogues median %+.4f, per-object corr %.3f, slope %.3f, rms %.4f / %.4f' %
      tuple(res['size_change'][k] for k in ('replay_median', 'catalogue_median', 'correlation', 'slope_catalogue_on_replay',
                                            'rms_replay', 'rms_catalogue')))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, a = plt.subplots(figsize=(5, 4.6))
a.hexbin(1e2 * d_rep[ok], 1e2 * d_cat[ok], gridsize=70, bins='log', cmap='Greys', extent=(-3, 3, -3, 3))
a.plot([-3, 3], [-3, 3], 'r-', lw=0.8)
a.set_xlabel('replay: ln T(refit) − ln T(truth), HSM, % '); a.set_ylabel('catalogues: ln T_PSF(stamp arm) − ln T_PSF(true arm), ngmix, %')
a.set_title(f"Tile 253.246, {res['size_change']['n']} objects: corr {res['size_change']['correlation']:.3f}, "
            f"slope {res['size_change']['slope_catalogue_on_replay']:.2f}", fontsize=9)
fig.tight_layout(); fig.savefig(f'{OUT}/dry_check_sizes.png', dpi=110); plt.close(fig)

# 3. stamps against GalSim's rendering of the truth at a few galaxy positions
rng = np.random.default_rng(1)
picks = [int(i) for i in rng.permutation(ids) if rep['truth'].get(str(i), 'empty') != 'empty'][:4]
stamps = []
for i in picks:
    key, v = next(iter(rep['truth'][str(i)].items()))
    exp, ccd = key.rsplit('-', 1)
    dy, dx = v['OFFSET']   # [row, col]
    refit = rep['refit'].get(str(i), 'empty')
    st_refit = refit[key]['VIGNET'] if refit != 'empty' and key in refit else None
    stamps.append((i, key, v['VIGNET'], st_refit, f'{OUT}/truth/star_split_ratio_80-{exp}-{ccd}.psf', (dx, dy)))

from astropy.io import fits
cat_rows = fits.getdata(sexcat_tile, 2)   # LDAC_OBJECTS
rows = {int(n): (x, y) for n, x, y in zip(cat_rows['NUMBER'], cat_rows['XWIN_WORLD'], cat_rows['YWIN_WORLD'])}
wcsf = SqliteDict(wcslog)
res['stamps'] = []
panels = []
for i, key, st_truth, st_refit, path, (dx, dy) in stamps:
    exp, ccd = key.rsplit('-', 1)
    w = wcsf[exp][int(ccd)]['WCS']
    x0, y0 = w.all_world2pix(*rows[i], 0)
    gpsf = galsim.des.DES_PSFEx(path).getPSF(galsim.PositionD(x0 + 1, y0 + 1))   # PSFEx/GalSim positions are 1-indexed
    n = st_truth.shape[0]
    gal = gpsf.drawImage(nx=n, ny=n, scale=1.0, method='no_pixel', offset=(x0 - np.round(x0), y0 - np.round(y0))).array
    norm = lambda a: a / a.sum()
    a, g = norm(st_truth), norm(gal)
    mom = lambda im: galsim.hsm.FindAdaptiveMom(galsim.Image(im, scale=1.0), strict=False)
    ma, mg = mom(a), mom(g)
    entry = dict(object=int(i), epoch=key, offset=[float(dx), float(dy)],
                 max_abs_resid_over_peak_true=float(np.abs(a - g).max() / g.max()),
                 dT_over_T_true=float((ma.moments_sigma ** 2 / mg.moments_sigma ** 2) - 1))
    if st_refit is not None:
        r = norm(st_refit); mr = mom(r)
        entry.update(max_abs_resid_over_peak_refit=float(np.abs(r - g).max() / g.max()),
                     dT_over_T_refit=float((mr.moments_sigma ** 2 / mg.moments_sigma ** 2) - 1))
    else:
        r = None
    res['stamps'].append(entry); panels.append((entry, g, a, r))
    print('3.', entry, flush=True)
wcsf.close()
json.dump(res, open(f'{OUT}/dry_check.json', 'w'), indent=1)

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(len(panels), 5, figsize=(13, 2.7 * len(panels)))
axes = np.atleast_2d(ax)
for ir, (row, (e, g, a, r)) in enumerate(zip(axes, panels)):
    c = slice(g.shape[0] // 2 - 8, g.shape[0] // 2 + 9)
    vmax = g.max(); lim = 0.05 * vmax
    for k, (im, title, kw) in enumerate([
            (g, 'truth model (GalSim)', dict(vmin=0, vmax=vmax)),
            (a, 'true-PSF arm stamp', dict(vmin=0, vmax=vmax)),
            (a - g, 'true arm − truth', dict(vmin=-lim, vmax=lim, cmap='RdBu_r')),
            (r if r is not None else 0 * g, 'stamp arm (refit)', dict(vmin=0, vmax=vmax)),
            ((r - g) if r is not None else 0 * g, 'stamp arm − truth', dict(vmin=-lim, vmax=lim, cmap='RdBu_r'))]):
        row[k].imshow(im[c, c], origin='lower', **kw); row[k].set_xticks([]); row[k].set_yticks([])
        if ir == 0: row[k].set_title(title, fontsize=9)
    row[0].set_ylabel(f"{e['epoch']}\nΔT/T true {1e2 * e['dT_over_T_true']:+.2f}%\nrefit {1e2 * e.get('dT_over_T_refit', np.nan):+.2f}%",
                      fontsize=8)
fig.suptitle('Tile 253.246: the PSF ngmix receives in the true-PSF arm vs the truth model (residual colour scale ±5% of peak)',
             fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/dry_check_stamps.png', dpi=110)
print('wrote', OUT)
