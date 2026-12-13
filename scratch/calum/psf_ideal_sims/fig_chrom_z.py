"""Figure: the chromatic PSF error at galaxy points against galaxy redshift, by CWW template, with measured spectra.
  python fig_chrom_z.py ON_DIR OUT.png   (ON_DIR: a SPEC=real run with refraction, e.g. v4_dcr)"""
import sys, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '.'); from score import fit_predict; import spectra as SP
C = dict(E='#f47230', Sbc='#f2a600', Scd='#00b894', Im='#257de0', ink='#1f2328', mute='#6b7280', grid='#eceef1')
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#c8ccd2', 'axes.labelcolor': C['ink'],
                     'xtick.color': C['mute'], 'ytick.color': C['mute']})
Z, T, P = [], [], []; SPI = []; LS = []
LE = np.array([SP.lam_eff(i) for i in range(len(SP.TABLE))])
for f in sorted(glob.glob(sys.argv[1] + '/sim-*.npz')):
    z = np.load(f); tr = z['s_train'] & np.isfinite(z['s_true'][:, :3]).all(1); gt = z['g_true'][:, :3].astype(float)
    p = fit_predict(z['s_u'][tr], z['s_v'][tr], z['s_ccd'][tr], z['s_true'][tr, :3].astype(float), z['g_u'], z['g_v'], z['g_ccd'])
    ok = np.isfinite(gt).all(1); dd = p[ok] - gt[ok]
    zd = z['zdir'] / np.hypot(*z['zdir']); a = 2 * np.arctan2(zd[1], zd[0])
    SPI.append(z['g_sp'][ok]); T.append(dd[:, 2] / gt[ok, 2]); P.append(dd[:, 0] * np.cos(a) + dd[:, 1] * np.sin(a))
    LS.append(LE[z['s_sp'][tr]])
sp, T, P, LS = map(np.concatenate, (SPI, T, P, LS)); gz = SP.GAL_Z[sp - SP.NSTAR]; ty = SP.GAL_TYPE[sp - SP.NSTAR]
edges = np.arange(0, 1.71, 0.1); mid = 0.5 * (edges[1:] + edges[:-1])
fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.7), dpi=150)
for t in ('E', 'Sbc', 'Scd', 'Im'):
    zz = SP.GAL_Z[SP.GAL_TYPE == t]; axs[0].plot(zz, LE[SP.NSTAR:][SP.GAL_TYPE == t] - LS.mean(), color=C[t], lw=1.6, label=t)
    for ax, Y, s in ((axs[1], T, 100), (axs[2], P, 1e4)):
        m_, e_ = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ty == t) & (gz >= lo - 1e-6) & (gz < hi - 1e-6)
            m_.append(s * Y[m].mean() if m.sum() > 25 else np.nan); e_.append(s * Y[m].std() / max(m.sum(), 1) ** .5 if m.sum() > 25 else np.nan)
        ax.errorbar(mid, m_, e_, color=C[t], marker='o', ms=3, lw=1.2, capsize=0, label=t)
for ax, Y, s in ((axs[1], T, 100), (axs[2], P, 1e4)):
    m_ = [s * Y[(gz >= lo - 1e-6) & (gz < hi - 1e-6)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    ax.plot(mid, m_, color=C['ink'], lw=2.2, label='all galaxies')
lo, hi = np.percentile(LS, [5, 95]) - LS.mean()
axs[0].axhspan(lo, hi, color='#c8ccd2', alpha=0.5, lw=0); axs[0].text(1.68, hi + 0.4, 'training stars, 5–95%', ha='right', fontsize=7.5, color=C['mute'])
axs[0].set_ylabel('in-band mean wavelength − stars\' mean (nm)'); axs[1].set_ylabel('PSF model size error δT/T (%)')
axs[2].set_ylabel('PSF model shape error along zenith (10⁻⁴)')
for ax, ti in zip(axs, ('where the galaxy\'s light sits in r', 'size: model − truth', 'shape along the zenith: model − truth')):
    ax.axhline(0, color=C['mute'], lw=0.8); ax.grid(color=C['grid'], lw=0.8); ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('galaxy redshift'); ax.set_title(ti, loc='left', fontsize=9.5, color=C['ink'])
axs[0].legend(frameon=False, fontsize=8, title='CWW template', title_fontsize=8); axs[1].legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(sys.argv[2])
print('saved', sys.argv[2], len(T), 'galaxy points')
