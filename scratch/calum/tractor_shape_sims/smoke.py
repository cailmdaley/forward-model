"""Smoke test: conventions and timings on one brick."""
import sys, time, json
import numpy as np
sys.path.insert(0, '.')
from run import exps_for
from tsims.experiment import Config, run_config, NODES
brick = sys.argv[1] if len(sys.argv) > 1 else '0267p062'
struct = sys.argv[2] if len(sys.argv) > 2 else 'exp_q50'
res = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
snr = float(sys.argv[4]) if len(sys.argv) > 4 else 300.
t = time.time()
ex = exps_for(brick)
print('exposures', len(ex), [(e.band, round(e.fwhm * e.pix, 2), round(e.pix, 3), round(e.sig1, 4)) for e in ex], 'load %.1fs' % (time.time() - t))
cfg = Config(brick, ex, struct, res, snr, 1)
print('fwhm_r %.2f r_half %.2f N %d s %d grids' % (cfg.fwhm_r, cfg.r_half, cfg.N, cfg.s), [(g[1], g[2]) for g in cfg.grids])
o = run_config(cfg, n_noise=int(sys.argv[5]) if len(sys.argv) > 5 else 2)
nl = o['noiseless']
print('noiseless', {k: nl[k] for k in nl if k in ('type', 're', 'e1g', 'e2g', 'sersic', 'ndet', 'nsrc_blob', 'blob_npix', 'dcen')})
print('component stamp norms', o['comp_stamp_norm'], 'r_half true', o['r_half'])
print('iso a', np.round(o['iso_a'], 2)); print('iso e1', np.round(o['iso_e1'], 3)); print('iso e2', np.round(o['iso_e2'], 3))
if 'K' in o:
    K = np.array(o['K'])
    print('mask_npix', o['mask_npix'])
    print('kernel_base', o['kernel_base'])
    print('K trace/2 per shell', np.round(0.5 * (K[:, 0, 0] + K[:, 1, 1]), 3), 'sum', round(0.5 * np.trace(K.sum(0)), 3))
    print('K offdiag sum', np.round(K.sum(0), 3).tolist())
    print('light frac', np.round(o['light_frac'], 3))
for r in o['noisy']:
    print('noisy', r['dir'], {k: (r[k]['type'], round(r[k]['e1g'], 3) if r[k]['e1g'] == r[k]['e1g'] else None, round(r[k]['e2g'], 3) if r[k]['e2g'] == r[k]['e2g'] else None) for k in '0pm'})
print('time noiseless %.1f total %.1f' % (o['t_noiseless'], o['t_total']))
