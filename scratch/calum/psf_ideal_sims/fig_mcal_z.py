"""Figure: shear bias from the PSF model through ShapePipe's metacal, against galaxy redshift, with its predictions.
  python fig_mcal_z.py TRUE.npz PSFEX.npz SIMDIR OUT.png   (gal_mcal.py outputs; SIMDIR the matching SPEC=real run, v4_dcr)

Measured: m and c (along the zenith) with PSFEx's model minus the same with the true PSF, smallest galaxies.
Predicted from PSFEx: dT_P/T_gal and -(T_P/T_gal) dg_P from HSM moments of PSFEx's model and the truth at each point.
Chromatic only: the same from a per-CCD quadratic fitted to noiseless stars (chromatic-psf-bias-at-galaxy-colours)."""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '.'); from score import fit_predict; import spectra as SP
C = dict(meas='#1f2328', pred='#257de0', chrom='#f2a600', mute='#6b7280', grid='#eceef1')
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#c8ccd2', 'xtick.color': C['mute'], 'ytick.color': C['mute']})
A, B = np.load(sys.argv[1]), np.load(sys.argv[2]); G = float(A['G']); K = 0      # hlr 0.30"
exps = sorted({k.split('_')[0] for k in B.files if k.endswith('_res')})


def mc(r):
    gp, gm = r[..., 0, :], r[..., 1, :]
    R = 0.5 * (gp[..., 2] + gm[..., 2]).mean(-1)
    m = ((gp[..., 0] - gm[..., 0]) / 2).mean(-1) / R / G - 1
    c1 = ((gp[..., 0] + gm[..., 0]) / 2).mean(-1) / R
    c2 = ((gp[..., 1] + gm[..., 1]) / 2).mean(-1) / (0.5 * (gp[..., 3] + gm[..., 3]).mean(-1))
    bad = (np.abs(m) > 0.2) | (R < 0.5) | (R > 1.5)
    return np.where(bad, np.nan, m), c1, c2, r[..., 4].mean((-1, -2)), r[..., 5].mean((-1, -2))


rows = []
for e in exps:
    idx = B[e + '_idx']; assert (A[e + '_idx'] == idx).all()
    mt, c1t, c2t, T, Tp = mc(A[e + '_res'][:, 0, K]); mp, c1p, c2p, _, _ = mc(B[e + '_res'][:, 1, K])
    zd = B[e + '_zdir']; a = 2 * np.arctan2(zd[1], zd[0]); co, si = np.cos(a), np.sin(a)
    ht, hp = B[e + '_hsm_true'][:, :3].astype(float), B[e + '_hsm_psfex']
    s = np.load(f'{sys.argv[3]}/sim-{e}.npz'); tr = s['s_train'] & np.isfinite(s['s_true'][:, :3]).all(1)
    q = fit_predict(s['s_u'][tr], s['s_v'][tr], s['s_ccd'][tr], s['s_true'][tr, :3].astype(float),
                    s['g_u'][idx], s['g_v'][idx], s['g_ccd'][idx])
    gt = s['g_true'][idx, :3].astype(float)
    rows.append(np.c_[SP.GAL_Z[B[e + '_sp'] - SP.NSTAR], mp - mt, (c1p - c1t) * co + (c2p - c2t) * si,
                      (hp[:, 2] - ht[:, 2]) / T, -(Tp / T) * ((hp[:, 0] - ht[:, 0]) * co + (hp[:, 1] - ht[:, 1]) * si),
                      (q[:, 2] - gt[:, 2]) / gt[:, 2] * Tp / T, -(Tp / T) * ((q[:, 0] - gt[:, 0]) * co + (q[:, 1] - gt[:, 1]) * si)])
D = np.concatenate(rows); z = D[:, 0]
edges = np.array([0, .2, .3, .4, .5, .6, .7, .8, .9, 1.05, 1.2, 1.45, 1.7]); mid = 0.5 * (edges[1:] + edges[:-1])
fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=150)
for ax, (jm, jp, jc), s, lab in ((axs[0], (1, 3, 5), 1e3, 'δm (10⁻³)'), (axs[1], (2, 4, 6), 1e4, 'δc along the zenith (10⁻⁴)')):
    M = lambda j: np.array([s * np.nanmean(D[(z >= lo - 1e-6) & (z < hi - 1e-6), j]) for lo, hi in zip(edges[:-1], edges[1:])])
    E = np.array([s * np.nanstd(D[(z >= lo - 1e-6) & (z < hi - 1e-6), jm]) / max(((z >= lo - 1e-6) & (z < hi - 1e-6)).sum(), 1) ** .5
                  for lo, hi in zip(edges[:-1], edges[1:])])
    ax.plot(mid, M(jc), color=C['chrom'], lw=2, ls='--', label='chromatic only (noiseless-star quadratic)')
    ax.plot(mid, M(jp), color=C['pred'], lw=2, label='predicted from PSFEx\'s size / shape error')
    ax.errorbar(mid, M(jm), E, color=C['meas'], marker='o', ms=4, lw=0, elinewidth=1.2, capsize=0, label='measured through metacal')
    ax.axhline(0, color=C['mute'], lw=0.8); ax.grid(color=C['grid'], lw=0.8); ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('galaxy redshift'); ax.set_ylabel(lab)
axs[0].set_title('multiplicative: PSFEx minus true PSF', loc='left', fontsize=9.5)
axs[1].set_title('additive, along each exposure\'s zenith', loc='left', fontsize=9.5)
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(sys.argv[4])
print('saved', sys.argv[4], len(D), 'points; mean dm %.2e pred %.2e chrom %.2e' % tuple(np.nanmean(D[:, j]) for j in (1, 3, 5)))
