import sys, numpy as np, logging
sys.path.insert(0, '.')
from run import exps_for
from tsims.experiment import Config, build_galaxy, comp_blocks, images_from_blocks, snr_r
from tsims import fit as F
cfg = Config('0267p062', exps_for('0267p062'), 'exp_q50', 2.0, 300., 1)
gal = build_galaxy('exp_q50', cfg.r_half, 0.3, 1.0)
imgs = images_from_blocks(cfg, gal, comp_blocks(cfg, gal))
f = 300. / snr_r(cfg, imgs); imgs = [i * f for i in imgs]
tims = F.make_tims(cfg.exps, imgs, cfg.offsets, cfg.N)
from astrometry.util.multiproc import multiproc
from legacypipe.detection import detection_maps, sed_matched_filters, run_sed_matched_filters, segment_and_group_sources, merge_hot_satur
mp = multiproc(); N = cfg.N
targetwcs = F.make_wcs(N)
detmaps, detivs, satmaps = detection_maps(tims, targetwcs, cfg.bands, mp, apodize=10)
print('detmap max', [float((d*np.sqrt(v)).max()) for d, v in zip(detmaps, detivs)], 'argmax', [np.unravel_index(np.argmax(d), d.shape) for d in detmaps])
e = np.array([], np.int32)
Tnew, newcat, hot = run_sed_matched_filters(sed_matched_filters(cfg.bands), cfg.bands, detmaps, detivs, (e, e, e), targetwcs,
      nsigma=6, saddle_fraction=0.1, saddle_min=2., saturated_pix=[np.zeros((N, N), bool)]*len(cfg.bands), veto_map=None, mp=mp)
print('N', N, 'dets', list(zip(Tnew.ibx, Tnew.iby)), 'hot pix', hot.sum())
blobmap, blobsrcs, blobslices = segment_and_group_sources(hot, Tnew)
print('blob at centre', blobmap[N//2, N//2], 'nblobs', len(blobsrcs), [len(b) for b in blobsrcs])
print(newcat)
try:
    src, mask, info = F.detect_and_fit(tims, cfg.bands, cfg.N)
    print('info', info, src)
except Exception:
    import traceback; traceback.print_exc()
