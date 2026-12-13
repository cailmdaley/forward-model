"""Figures of what the instrument model learned (fold 0; fold 1 agrees): the static focal-plane pattern in (T, M1, M2),
the leading recurring modes, and the response of the coarse-cell pattern to one standard deviation of each state
variable. Whiskers: the spin-2 pattern (M1, M2) drawn as headless sticks at angle atan2(M2, M1)/2; colour: T.
  python figs_patterns.py out/model_P2_K6.npz figs/"""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
M = np.load(sys.argv[1]); od = sys.argv[2]; fp = np.load('out/fp.npz'); coef = fp['coef']
def centres(nx, ny, nccd=40):
    out = []
    for c in range(nccd):
        for ix in range(nx):
            for iy in range(ny):
                a = np.array([1, (ix + .5)*2048/nx/1000, (iy + .5)*4612/ny/1000]); out.append(coef[c] @ a)
    return np.array(out)
cf, cc = centres(4, 8), centres(2, 4)
def panel(ax, xy, P, title, scale=None, vlim=None):
    T, m1, m2 = P[:, 0], P[:, 1], P[:, 2]
    amp = np.hypot(m1, m2); ang = np.arctan2(m2, m1)/2
    scale = scale or 2.5/np.percentile(amp, 95)
    vl = vlim or np.percentile(abs(T), 98)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=T, cmap='RdBu_r', vmin=-vl, vmax=vl, s=14 if len(xy) > 400 else 60, marker='s', lw=0)
    ax.quiver(xy[:, 0], xy[:, 1], amp*np.cos(ang), amp*np.sin(ang), angles='xy', scale_units='xy', scale=1/scale, headwidth=0, headlength=0, headaxislength=0, pivot='mid', width=0.004)
    ax.quiver(xy[:, 0], xy[:, 1], -amp*np.cos(ang), -amp*np.sin(ang), angles='xy', scale_units='xy', scale=1/scale, headwidth=0, headlength=0, headaxislength=0, pivot='tail', width=0.004)
    ax.set_aspect('equal'); ax.set_title(title, fontsize=9); ax.set_xlabel('u [arcmin]'); ax.set_ylabel('v [arcmin]')
    plt.colorbar(sc, ax=ax, shrink=0.7, label='T [arcsec²]')
    ax.text(0.02, 0.02, 'stick 1′ = %.1e arcsec²' % (1/scale), transform=ax.transAxes, fontsize=7)
for fam, lab in (('p', 'PSF (stars)'), ('h', 'PSFEx residual (star − model)')):
    mu = M[f'{fam}_mu_0']; modes = M[f'{fam}_modes_0']; ev = M[f'{fam}_ev_0']; tr = float(M[f'{fam}_trace_0'])
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.2))
    panel(axs[0], cf, mu, f'{lab}: static mean pattern (exposure mean removed)')
    for k in range(3):
        panel(axs[k+1], cc, modes[:, :, k], f'recurring mode {k+1}: {ev[k]/tr:.0%} of coherent variance')
    fig.tight_layout(); fig.savefig(f'{od}/{fam}_patterns.png', dpi=110); plt.close(fig)
    beta = M[f'{fam}_beta_0']; names = list(M['feat_names'])
    fig, axs = plt.subplots(1, 5, figsize=(26, 5.2))
    for a, nm in zip(axs, ['gx', 'gy', 'gz', 'temp', 'hrs']):
        j = names.index(nm); panel(a, cc, beta[:, j, :], f'{lab}: change per 1σ of {nm}')
    fig.tight_layout(); fig.savefig(f'{od}/{fam}_state.png', dpi=110); plt.close(fig)
    # amplitude of state response vs static pattern
    amp = lambda P: np.sqrt(np.mean(P[:, 1]**2 + P[:, 2]**2)), 
    print(fam, 'rms M static %.2e | per 1σ: ' % np.sqrt(np.mean(mu[:, 1]**2 + mu[:, 2]**2)) + ' '.join('%s %.2e' % (nm, np.sqrt(np.mean(beta[:, names.index(nm), 1]**2 + beta[:, names.index(nm), 2]**2))) for nm in names[:7]),
          '| rms T static %.2e | T per 1σ: ' % np.sqrt(np.mean(mu[:, 0]**2)) + ' '.join('%s %.2e' % (nm, np.sqrt(np.mean(beta[:, names.index(nm), 0]**2))) for nm in names[:7]))
    sem = [n for n in names if n.startswith('sem')]
    print(fam, 'semester-to-semester rms of M pattern %.2e, of T pattern %.2e' % (np.sqrt(np.mean(np.var(beta[:, [names.index(n) for n in sem], 1:], axis=1).sum(-1))), np.sqrt(np.mean(np.var(beta[:, [names.index(n) for n in sem], 0], axis=1)))))
