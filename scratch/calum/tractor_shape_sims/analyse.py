"""Analyse the grid: kernels, measured radius, response, model types; and what they mean for the
LSx size-alignment measurement. Runs in the intrinsic_alignments venv on nibi (no Tractor needed).

    python analyse.py --grid runs/grid_decals.jsonl runs/grid_des.jsonl --out analysis/
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

STRUCTS = ['exp_q50', 'exp_q30', 'bd10', 'bd30', 'twist30', 'egrad', 'dev_q70']
LABEL = dict(exp_q50='exp disc q 0.5', exp_q30='exp disc q 0.3', bd10='bulge+disc B/T 0.1', bd30='bulge+disc B/T 0.3',
             twist30='disc, PA twist 30°', egrad='disc, q 0.85→0.40', dev_q70='de Vaucouleurs q 0.7')
COL = dict(zip(STRUCTS, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']))
MARK = dict(zip(STRUCTS, ['o', 's', '^', 'v', 'D', 'P', 'X']))
TYPES = ['PSF', 'REX', 'EXP', 'DEV', 'SER']
TCOL = dict(zip(TYPES, ['#9c9c9c', '#f2a600', '#257de0', '#6a4ce2', '#00b894']))
DECALS = {'2188p217': 'good', '0267p062': 'median', '0090p262': 'poor'}
EPS_N = 0.05
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'


def style():
    import matplotlib as mpl
    mpl.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                         'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight', 'lines.linewidth': 2})


def logx(ax, ticks):
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


def struct_class(t, n):
    if t == 'EXP' or (t == 'SER' and n < 1.5):
        return 'disc'
    if t == 'DEV' or (t == 'SER' and n >= 2.5):
        return 'spheroid'
    if t == 'SER':
        return 'intermediate'
    return t  # PSF, REX, NONE, ERROR


def load(files):
    rows, errs = [], []
    for f in files:
        for line in open(f):
            d = json.loads(line)
            (errs if 'error' in d else rows).append(d)
    recs = []
    for d in rows:
        nodes = np.array(d['nodes'])
        r = dict(brick=d['brick'], struct=d['struct'], res=d['res'], snr=d['snr_target'], fwhm_r=d['fwhm_r'],
                 r_half=d['r_half'], type0=d['noiseless']['type'], re0=d['noiseless'].get('re', np.nan),
                 e1g0=d['noiseless'].get('e1g', np.nan), e2g0=d['noiseless'].get('e2g', np.nan),
                 n0=d['noiseless'].get('sersic', np.nan), blob_npix=d['noiseless'].get('blob_npix', np.nan),
                 nodes=nodes, light=np.array(d['light_frac']), t=d.get('t_total', np.nan),
                 iso_a=np.array(d['iso_a']), iso_e=np.array(d['iso_e1']) + 1j * np.array(d['iso_e2']))
        # DR10 skips a source whose centre is outside its S/N > 5 mask: no catalogue shape to model.
        # The kernel is the response of a converged refit; where that refit leaves the catalogue's
        # solution (DR10 stops at dchisq 0.1, e.g. SER stalled at n = 2 for large bulge+discs) it
        # describes another fit, so it is dropped.
        nl, kb = d['noiseless'], d.get('kernel_base', {})
        kernel_ok = (d.get('mask_npix', {}).get('centre_in', True) and 'e1g' in kb
                     and abs(kb['e1g'] - nl['e1g']) <= 0.01 and abs(np.log(kb['re'] / nl['re'])) <= 0.1)
        r['kernel_off_catalogue'] = 'K' in d and not kernel_ok
        if 'K' in d and kernel_ok:
            K = np.array(d['K'])
            k = 0.5 * (K[:, 0, 0] + K[:, 1, 1])
            r.update(k=k, Rtot=k.sum(), K=K,
                     aK=float(np.exp(np.sum(k * np.log(nodes)) / k.sum())) if k.sum() > 0 else np.nan)
        else:
            r.update(k=None, Rtot=np.nan, aK=np.nan, K=None)
        r['aL'] = float(np.exp(np.sum(r['light'] * np.log(nodes)) / r['light'].sum()))
        # noisy realisations
        typ, cls, resm, resp, flip = [], [], [], [], 0
        for nz in d['noisy']:
            t0 = nz['0']
            typ.append(t0['type'])
            cls.append(struct_class(t0['type'], t0['sersic']))
            resm.append(t0['re'] / d['fwhm_r'] if np.isfinite(t0['re']) else np.nan)
            p, m = nz['p'], nz['m']
            if p['type'] in ('EXP', 'DEV', 'SER') and m['type'] in ('EXP', 'DEV', 'SER'):
                comp = 'e1g' if nz['dir'] == 0 else 'e2g'
                resp.append((p[comp] - m[comp]) / (2 * EPS_N))
                flip += p['type'] != m['type']
        r.update(types=typ, classes=cls, res_meas=np.array(resm), resp_noisy=np.array(resp), n_flip=flip)
        # The paired-noise response runs DR10's whole pipeline; a converged-refit kernel whose total
        # disagrees with it (SER refits that freeze, or wander along the n-e degeneracy) is dropped.
        if r['k'] is not None and len(resp) > 1:
            dr = r['Rtot'] - np.mean(resp)
            if abs(dr) > 0.1 and abs(dr) > 3 * np.std(resp) / np.sqrt(len(resp)):
                r['kernel_off_catalogue'] = True
                r.update(k=None, Rtot=np.nan, aK=np.nan, K=None)
        recs.append(r)
    return pd.DataFrame(recs), errs


def a_iso_match(r):
    """Semi-major axis (a / r_half) of the truth isophote whose shape matches the recovered one:
    the PA for the twisted disc, |e| for the others; nan where the profile does not bracket it."""
    if not np.isfinite(r.e1g0):
        return np.nan
    a, e = r.iso_a, r.iso_e
    o = np.argsort(a)
    a, e = a[o], e[o]
    erec = complex(r.e1g0, r.e2g0)
    if r.struct == 'twist30':
        y, target = 0.5 * np.angle(e), 0.5 * np.angle(erec)
    else:
        y, target = np.abs(e), abs(erec)
    # monotone in a for these structures; interpolate where bracketed
    for i in range(len(a) - 1):
        lo, hi = sorted((y[i], y[i + 1]))
        if lo <= target <= hi and hi > lo:
            f = (target - y[i]) / (y[i + 1] - y[i])
            return float(np.exp(np.log(a[i]) + f * (np.log(a[i + 1]) - np.log(a[i]))))
    return np.nan


# ---------------------------------------------------------------- figures of the Tractor's behaviour

def fig_kernels(df, out, brick='0267p062', snr=120):
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    ress = sorted(df.res.unique())
    cmap = colormaps['Blues']
    for ax, s in zip(axs, ['exp_q50', 'bd30', 'dev_q70']):
        sub = df[(df.brick == brick) & (df.struct == s) & (df.snr == snr)]
        for i, res in enumerate(ress):
            r = sub[sub.res == res]
            if not len(r) or r.iloc[0].k is None:
                continue
            r = r.iloc[0]
            ax.plot(r.nodes, r.k / np.diff(np.log(np.r_[r.nodes[0] / 1.5, np.sqrt(r.nodes[1:] * r.nodes[:-1]), r.nodes[-1] * 1.5])),
                    color=cmap(0.3 + 0.7 * i / (len(ress) - 1)), lw=1.6, label=f'res {res:g} ({r.type0})')
        r = sub.iloc[0]
        dl = np.diff(np.log(np.r_[r.nodes[0] / 1.5, np.sqrt(r.nodes[1:] * r.nodes[:-1]), r.nodes[-1] * 1.5]))
        ax.plot(r.nodes, r.light / dl, color='#9c9c9c', ls='--', lw=1.5, label='light (truth)')
        logx(ax, [0.2, 0.5, 1, 2, 5])
        ax.set_title(LABEL[s])
        ax.set_xlabel('semi-major axis a / r_half')
        ax.axhline(0, color='#c2c2c2', lw=0.8)
        ax.legend(fontsize=6.5, loc='upper left')
    axs[0].set_ylabel('dR / d ln a  (shape response per log radius)')
    fig.suptitle(f'Where the Tractor ellipticity comes from: ring-response kernel, brick {brick} (r seeing {sub.fwhm_r.iloc[0]:.2f}″), S/N_r {snr:g}', fontsize=9.5)
    fig.savefig(out / 'fig1_kernels.png')
    plt.close(fig)


def heat(ax, sub, col, ress, snrs, vmin, vmax, cmap, fmt):
    M = np.full((len(snrs), len(ress)), np.nan)
    for i, sn in enumerate(snrs):
        for j, rs in enumerate(ress):
            r = sub[(sub.res == rs) & (sub.snr == sn)]
            if len(r):
                M[i, j] = r.iloc[0][col]
    im = ax.imshow(M, origin='lower', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(len(snrs)):
        for j in range(len(ress)):
            if np.isfinite(M[i, j]):
                v = (M[i, j] - vmin) / (vmax - vmin)
                ax.text(j, i, fmt % M[i, j], ha='center', va='center', fontsize=6.5, color='white' if v > 0.6 else INK)
    ax.set_xticks(range(len(ress)), [f'{x:g}' for x in ress])
    ax.set_yticks(range(len(snrs)), [f'{x:g}' for x in snrs])
    ax.grid(False)
    return im


def fig_maps(df, out, brick='0267p062'):
    import matplotlib.pyplot as plt
    ss = ['exp_q50', 'bd30', 'twist30', 'dev_q70']
    ress, snrs = sorted(df.res.unique()), sorted(df.snr.unique())
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey=True)
    for j, s in enumerate(ss):
        sub = df[(df.brick == brick) & (df.struct == s)]
        im1 = heat(axs[0, j], sub, 'aK', ress, snrs, 1.0, 3.0, 'Blues', '%.2f')
        im2 = heat(axs[1, j], sub, 'Rtot', ress, snrs, 0.5, 1.05, 'Blues', '%.2f')
        axs[0, j].set_title(LABEL[s])
        axs[1, j].set_xlabel('res = r_half / FWHM_r')
    axs[0, 0].set_ylabel('S/N_r')
    axs[1, 0].set_ylabel('S/N_r')
    fig.colorbar(im1, ax=axs[0], label='measured radius a_K / r_half', shrink=0.9)
    fig.colorbar(im2, ax=axs[1], label='total shape response ΣK', shrink=0.9)
    fig.suptitle(f'Measured radius (kernel-weighted geometric mean of a) and response, brick {brick}; blank: not fitted as EXP/DEV/SER without noise', fontsize=9.5)
    fig.savefig(out / 'fig2_maps.png')
    plt.close(fig)


def fig_types(df, out, brick='0267p062'):
    import matplotlib.pyplot as plt
    ss = ['exp_q50', 'bd30', 'dev_q70']
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True, sharey=True)
    for i, sn in enumerate([30, 240]):
        for j, s in enumerate(ss):
            ax = axs[i, j]
            sub = df[(df.brick == brick) & (df.struct == s) & (df.snr == sn)].sort_values('res')
            for t in TYPES:
                ax.plot(sub.res, [np.mean([x == t for x in ty]) for ty in sub.types], marker='o', ms=4, color=TCOL[t], label=t)
            want = 'spheroid' if s == 'dev_q70' else 'disc'
            ax.plot(sub.res, [np.mean([c == want for c in cl]) for cl in sub.classes], color=INK, ls='--', lw=1.5,
                    label="in the paper's " + want + ' class')
            logx(ax, [0.25, 0.5, 1, 2, 4])
            ax.set_title(f'{LABEL[s]}, S/N {sn}')
            if i == 1:
                ax.set_xlabel('res = r_half / FWHM_r')
        axs[i, 0].set_ylabel('fraction of realisations')
    for ax in axs[0]:
        ax.legend(fontsize=6.5)
    fig.suptitle(f'DR10 model selection on the simulations (12 noise realisations each), brick {brick}', fontsize=9.5)
    fig.savefig(out / 'fig3_types.png')
    plt.close(fig)


def fig_isophote(df, out):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, s in zip(axs, ['twist30', 'egrad', 'bd30']):
        for b, lab in DECALS.items():
            sub = df[(df.brick == b) & (df.struct == s) & (df.snr == 120)].sort_values('res')
            ax.plot(sub.res, sub.a_iso, marker='o', ms=4, label=f'isophote match, {lab} seeing')
            ax.plot(sub.res, sub.aK, ls='--', lw=1.3, color=ax.lines[-1].get_color(), label=f'kernel a_K, {lab}')
        logx(ax, [0.25, 0.5, 1, 2, 4])
        ax.set_yscale('log')
        ax.set_title(LABEL[s] + ', S/N 120')
        ax.set_xlabel('res = r_half / FWHM_r')
    axs[0].set_ylabel('measured radius a / r_half')
    axs[0].legend(fontsize=6.5)
    fig.suptitle('Which isophote the Tractor shape matches: where the recovered PA (twist) or |e| equals the truth isophote', fontsize=9.5)
    fig.savefig(out / 'fig4_isophote.png')
    plt.close(fig)


# ---------------------------------------------------------------- consequence for the LSx measurement

NORTH_BRICK = '1493p527'  # DR9 BASS/MzLS (grid_north.jsonl)


def is_north(ra, dec):
    """The DR9 north footprint as the LSx sample splits it: dec > 32.375 deg in the north Galactic cap."""
    from astropy.coordinates import SkyCoord
    b = SkyCoord(ra=np.asarray(ra, float), dec=np.asarray(dec, float), unit='deg').galactic.b.deg
    return (np.asarray(dec) > 32.375) & (b > 0)


class KernelMap:
    """k(shell) interpolated in (ln res, ln S/N) for one structure, per DECaLS brick; a galaxy uses the
    brick nearest its PSFSIZE_R, or the north brick if it is in the north and that brick was simulated
    for this structure. Where the noiseless fit is not EXP/DEV/SER the nearest fitted res is used."""

    def __init__(self, df, struct):
        ds = df[df.struct == struct]  # its own res grid and shell nodes (a relabelled structure has others)
        self.ress = np.array(sorted(ds.res.unique()))
        self.snrs = np.array(sorted(ds.snr.unique()))
        self.has_north = bool(((df.brick == NORTH_BRICK) & (df.struct == struct)).any())
        self.bricks = list(DECALS) + ([NORTH_BRICK] if self.has_north else [])
        self.fwhm = np.array([df[df.brick == b].fwhm_r.iloc[0] for b in self.bricks])
        self.nodes = np.asarray(ds.nodes.iloc[0])
        self.T = np.zeros((len(self.bricks), len(self.ress), len(self.snrs), len(self.nodes)))
        for ib, b in enumerate(self.bricks):
            for j, sn in enumerate(self.snrs):
                col = []
                for i, rs in enumerate(self.ress):
                    r = df[(df.brick == b) & (df.struct == struct) & (df.res == rs) & (df.snr == sn)]
                    col.append(r.iloc[0].k if len(r) and r.iloc[0].k is not None else None)
                good = [i for i, c in enumerate(col) if c is not None]
                for i in range(len(self.ress)):
                    g = col[i] if col[i] is not None else col[min(good, key=lambda q: abs(q - i))]
                    self.T[ib, i, j] = g

    def __call__(self, res, snr, psf, north=None):
        nd = len(DECALS)
        ib = np.argmin(np.abs(psf[:, None] - self.fwhm[None, :nd]), axis=1)
        if self.has_north and north is not None:
            ib = np.where(north, nd, ib)
        x = np.clip(np.log(res), np.log(self.ress[0]), np.log(self.ress[-1]))
        y = np.clip(np.log(snr), np.log(self.snrs[0]), np.log(self.snrs[-1]))
        lx, ly = np.log(self.ress), np.log(self.snrs)
        i = np.clip(np.searchsorted(lx, x) - 1, 0, len(lx) - 2)
        j = np.clip(np.searchsorted(ly, y) - 1, 0, len(ly) - 2)
        fx = ((x - lx[i]) / (lx[i + 1] - lx[i]))[:, None]
        fy = ((y - ly[j]) / (ly[j + 1] - ly[j]))[:, None]
        T = self.T
        return ((1 - fx) * (1 - fy) * T[ib, i, j] + fx * (1 - fy) * T[ib, i + 1, j] +
                (1 - fx) * fy * T[ib, i, j + 1] + fx * fy * T[ib, i + 1, j + 1])


def r_kpc(shape_r, z):
    from astropy.cosmology import Planck18
    zg = np.linspace(0.0, 0.7, 1401)
    da = Planck18.angular_diameter_distance(zg).to_value('kpc')
    return np.asarray(shape_r, float) * np.interp(np.asarray(z, float), zg, da) * np.pi / (180 * 3600)


R_EDGES = [4.0, 5.0, 6.0, 7.0, 8.5, 10.5]
DESW = os.environ.get('DESW', '/scratch/cmurray/tractor_sims/runs/desweight.json')
DES_W = float(os.environ.get('DES_W', 2.0))  # weight FWHM (arcsec) for DES Y6 'gauss': 2.0 in the Y6 config (arXiv:2501.05665 App. A, read via summary)
G_LOC = float(os.environ.get('G_LOC', 0.7))  # location_g slope bound, |dA/d ln a| (alignment-does-not-vary-within-galaxies: +0.31 +- 0.13)


def data_points(szd):
    """Any-res blue discs in R_e bins (group adisc): A, error, median R, median res per z; and the
    covariance of the cells: the per-z joint jackknife covariance ('joint'/'adisc'), block-diagonal
    across z, with the Hartlap factor for 5 fitted parameters."""
    J = json.load(open(szd))
    out, blocks = [], []
    for z in ('z0', 'z1', 'z2'):
        c = J[z]['cells']
        jt = J[z]['joint']['adisc']
        names = [n.split('/')[-1] if '/' in n else n for n in jt['names']]
        keep = []
        for k in range(7):
            d = c.get(f'adisc/s{k}')
            if d:
                out.append(dict(z=int(z[1]), s=k, A=d['A'], err=d['A_err'], R=d['med_R_kpc'], res=d['med_res'], n=d['n']))
                keep.append(names.index(f's{k}'))
        C = np.array(jt['cov'])[np.ix_(keep, keep)]
        hart = (jt['n_jk'] - 1) / (jt['n_jk'] - len(keep) - 2)
        blocks.append(C * hart)
    n = sum(len(b) for b in blocks)
    cov = np.zeros((n, n))
    i = 0
    for b in blocks:
        cov[i:i + len(b), i:i + len(b)] = b
        i += len(b)
    return pd.DataFrame(out), cov


def piecewise(x, nodes_x, vals):
    return np.interp(np.log(x), np.log(nodes_x), vals)


def consequence(df, cat, szd, out, struct='exp_q50', kfun=None, R_alt=None):
    """Fit three hypotheses for the any-res blue-disc A1(R, z) through the simulated Tractor kernel.
    kfun(gal) -> (n, shells) replaces the one-structure kernel map (e.g. a kernel per z bin);
    R_alt(gal) -> per-galaxy radii adds a model 'size_alt': A set by that radius instead of R."""
    from scipy.optimize import least_squares
    D, COV = data_points(szd)
    Linv = np.linalg.inv(np.linalg.cholesky(COV))
    km = KernelMap(df, struct)
    gal = cat[(cat.colour_tilt == 'blue') & cat.has_shape.astype(bool) & (cat.structure == 'disc') & cat.z_bin.isin([0, 1, 2])].copy()
    gal['R'] = r_kpc(gal.SHAPE_R, gal.z_est)
    gal['s'] = np.digitize(gal.R, R_EDGES)
    gal = gal[np.isfinite(gal.res) & (gal.res > 0) & np.isfinite(gal.snr_r) & (gal.snr_r > 0)]
    if kfun is not None:
        k = kfun(gal)
    else:
        k = km(gal.res.to_numpy(), gal.snr_r.to_numpy(), gal.PSFSIZE_R.to_numpy(), is_north(gal.ra, gal.dec))  # (n, shells)
    Ralt = None if R_alt is None else np.asarray(R_alt(gal), float)
    a_rel = km.nodes
    cells = [(row.z, row.s) for row in D.itertuples()]
    idx = {c: np.flatnonzero((gal.z_bin.to_numpy() == c[0]) & (gal.s.to_numpy() == c[1])) for c in cells}
    R = gal.R.to_numpy()
    y, e = D.A.to_numpy(), D.err.to_numpy()
    Rtot = k.sum(1)
    aK = np.exp((k * np.log(a_rel)).sum(1) / Rtot)
    # per-cell summaries of where and how strongly the Tractor measures
    D['Rtot'] = [Rtot[idx[c]].mean() for c in cells]
    D['aK'] = [np.exp(np.mean(np.log(aK[idx[c]]))) for c in cells]
    D['aK_kpc'] = [np.exp(np.mean(np.log(aK[idx[c]] * R[idx[c]]))) for c in cells]
    # 5 nodes each, spanning what each model's argument reaches (np.interp clamps beyond the ends)
    xs = np.array([2.5, 4.0, 6.0, 9.0, 14.0])       # R_kpc (size)
    xl = np.array([1.5, 4.0, 8.0, 15.0, 30.0])      # a_kpc (location)
    xa = np.array([0.4, 0.8, 1.4, 2.4, 4.0])        # a / r_half (scaled)

    def pred(model, p):
        out = []
        for c in cells:
            I = idx[c]
            if model == 'size':
                v = Rtot[I] * piecewise(R[I], xs, p)
            elif model == 'size_alt':
                v = Rtot[I] * piecewise(Ralt[I], xs, p)
            elif model == 'location':
                v = (k[I] * piecewise(np.outer(R[I], a_rel), xl, p)).sum(1)
            elif model == 'scaled':
                v = (k[I] * piecewise(np.broadcast_to(a_rel, k[I].shape), xa, p)).sum(1)
            elif model == 'const':
                v = Rtot[I] * p[0]
            out.append(v.mean())
        return np.array(out)

    # DES-style Gaussian-weighted-moment kernel (desweight.py), normalised (metacal calibrates the
    # total response), interpolated in ln(angular r_half); used to predict DES - Tractor per cell
    kdes = None
    if os.path.exists(DESW):
        W = [w for w in json.load(open(DESW)) if w['struct'] == ('bd30' if struct == 'bd30' else 'exp_q50') and w['w_fwhm'] == DES_W]
        rh = np.array([w['r_half'] for w in W])
        KD = np.array([np.array(w['k']) / np.sum(w['k']) for w in W])
        x = np.clip(np.log(gal.SHAPE_R.to_numpy()), np.log(rh[0]), np.log(rh[-1]))
        kdes = np.array([np.interp(x, np.log(rh), KD[:, j]) for j in range(KD.shape[1])]).T
        kdes /= kdes.sum(1, keepdims=True)

    if kdes is not None:
        # where DES-style weighted moments measure, relative to the Tractor: ln(a_DES / a_Tractor).
        # For an isophote alignment linear in ln a, A_DES - A_Tractor = g * this, in any unit of a.
        lnTr = (k * np.log(a_rel)).sum(1) / Rtot
        lnD = (kdes * np.log(a_rel)).sum(1)
        D['aK_des'] = [float(np.exp(np.mean(lnD[idx[c]]))) for c in cells]
        D['dln_a_des_tr'] = [float(np.mean(lnD[idx[c]] - lnTr[idx[c]])) for c in cells]

    fits = {}
    # 'scaled_b': the artefact with its node amplitudes held to |A| <= 20. Where kernels of different
    # cells barely differ in shape, the free fit can trade huge, alternating node values (|A| ~ 100-900
    # against a measured -8..+2) for χ²; the bound keeps the artefact physical.
    # 'location_b': the same bound for the location model, whose free fit can oscillate in the same way.
    # 'location_g': the location model with its slope held to |dA/d ln a| <= G_LOC between nodes, the
    # within-galaxy gradient DES vs Tractor allows (+0.31 +- 0.13 per e-fold; 0.7 is ~3 sigma above it);
    # parametrised as the first node plus bounded increments
    dl = np.diff(np.log(xl))

    def unpack(model, q):
        return np.concatenate([[q[0]], q[0] + np.cumsum(q[1:])]) if model == 'location_g' else q
    models = (('const', 1), ('size', 5), ('location', 5), ('location_b', 5), ('location_g', 5), ('scaled', 5), ('scaled_b', 5)) + ((('size_alt', 5),) if Ralt is not None else ())
    for model, n in models:
        best = None
        pm = 'location' if model.startswith('location') else model[:-2] if model.endswith('_b') else model
        if model == 'location_g':
            bnd = ([-np.inf] + list(-G_LOC * dl), [np.inf] + list(G_LOC * dl))
            starts = ([0.0] * n, [-2.0] + [0.0] * (n - 1), [2.0] + [0.0] * (n - 1))
        else:
            bnd = (-20, 20) if model.endswith('_b') else (-np.inf, np.inf)
            starts = ([1.0] * n, list(np.linspace(2, -6, n)), list(np.linspace(-6, 2, n)))
        for p0 in starts:
            r = least_squares(lambda q: Linv @ (pred(pm, unpack(model, q)) - y), p0, bounds=bnd)
            if best is None or r.cost < best.cost:
                best = r
        chi2 = float(2 * best.cost)
        pbest = unpack(model, best.x)
        pr = pred(pm, pbest)
        fits[model] = dict(p=list(map(float, pbest)), chi2=chi2, dof=len(y) - n, pred=pr.tolist(),
                           chi2_diag=float(np.sum(((pr - y) / e) ** 2)))
        if kdes is not None and model in ('location', 'scaled'):
            # DES is response-calibrated (metacal), the Tractor A1 is not: A_DES - A_Tr = (where they
            # measure differs) + (1 - Rtot) A_true; both terms are in this prediction
            kt = k
            if model == 'location':
                Aa = piecewise(np.outer(R, a_rel), xl, pbest)
            else:
                Aa = piecewise(np.broadcast_to(a_rel, k.shape), xa, pbest)
            dA = ((kdes - kt) * Aa).sum(1)
            fits[model]['des_minus_tractor'] = [float(dA[idx[c]].mean()) for c in cells]
    D.to_csv(out / f'consequence_cells_{struct}.csv', index=False)
    json.dump(dict(struct=struct, fits=fits, cells=D.to_dict('records'), nodes_size=xs.tolist(), nodes_loc=xl.tolist(),
                   nodes_scaled=xa.tolist()), open(out / f'consequence_{struct}.json', 'w'), indent=1)
    return D, fits


def fig_consequence(D, fits, out, struct):
    import matplotlib.pyplot as plt
    ZC = {0: '#257de0', 1: '#f47230', 2: '#00b894'}
    ZL = {0: '0.05<z<0.20', 1: '0.20<z<0.35', 2: '0.35<z<0.55'}
    names = dict(size='galaxy alignment set by physical size\n(the paper\'s reading)',
                 location='isophote alignment set by\nphysical radius within the galaxy',
                 scaled='isophote alignment set by a / r_half\n(size acts only through resolution, S/N)')
    fig = plt.figure(figsize=(14, 4.0))
    gs = fig.add_gridspec(1, 4, wspace=0.3)
    a0 = fig.add_subplot(gs[0])
    axs = [a0, fig.add_subplot(gs[1], sharey=a0), fig.add_subplot(gs[2], sharey=a0), fig.add_subplot(gs[3])]
    for ax, m in zip(axs[:3], ['size', 'location', 'scaled']):
        f = fits[m]
        for z in (0, 1, 2):
            sel = (D.z == z).to_numpy()
            ax.errorbar(D.R[sel], D.A[sel], D.err[sel], fmt='o', ms=4.5, color=ZC[z], label=ZL[z], lw=1.2, capsize=0)
            ax.plot(D.R[sel], np.array(f['pred'])[sel], color=ZC[z], lw=1.6)
        ax.axhline(0, color='#c2c2c2', lw=0.8)
        logx(ax, [3, 5, 8, 12])
        ax.set_xlabel('median Tractor R_e (kpc)')
        ax.set_title(names[m] + f'\nχ² = {f["chi2"]:.1f} / {f["dof"]}', fontsize=8.5)
    axs[0].set_ylabel('A1, blue discs (any res)')
    axs[0].legend(fontsize=7)
    ax = axs[3]
    for z in (0, 1, 2):
        sel = (D.z == z).to_numpy()
        ax.plot(D.R[sel], D.aK[sel], marker='o', ms=4.5, color=ZC[z], label=ZL[z])
    logx(ax, [3, 5, 8, 12])
    ax.set_ylim(0.8, 2.6)
    ax.set_xlabel('median Tractor R_e (kpc)')
    ax.set_ylabel('measured radius a_K / r_half')
    ax.set_title('where the shape is measured,\nper data cell (simulated kernel)', fontsize=8.5)
    fig.suptitle(f'Three hypotheses for the measured A1(R, z), each fitted through the simulated Tractor kernel (truth: {LABEL[struct]}); lines: fits, 5 parameters each',
                 fontsize=9.5, y=1.08)
    fig.savefig(out / f'fig5_consequence_{struct}.png')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--grid', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cat', default='/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
    p.add_argument('--szd', default='/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    df, errs = load(a.grid)
    df['a_iso'] = [a_iso_match(r) for r in df.itertuples()]
    print(len(df), 'configurations,', len(errs), 'errors')
    for e in errs[:3]:
        print(e['brick'], e['struct'], e['res'], e['snr_target'], e['error'][-400:])
    tab = df.drop(columns=['nodes', 'light', 'k', 'K', 'iso_a', 'iso_e', 'types', 'classes', 'res_meas', 'resp_noisy'])
    tab['resp_noisy_mean'] = [np.mean(x) if len(x) else np.nan for x in df.resp_noisy]
    tab['resp_noisy_err'] = [np.std(x) / np.sqrt(len(x)) if len(x) > 1 else np.nan for x in df.resp_noisy]
    tab['n_resp'] = [len(x) for x in df.resp_noisy]
    tab['res_meas_med'] = [np.nanmedian(x) if np.isfinite(x).any() else np.nan for x in df.res_meas]
    for t in TYPES:
        tab['f_' + t] = [np.mean([y == t for y in ty]) for ty in df.types]
    for c in ('disc', 'spheroid', 'intermediate'):
        tab['f_' + c] = [np.mean([y == c for y in cl]) for cl in df.classes]
    tab.to_csv(out / 'grid_summary.csv', index=False)
    fig_kernels(df, out)
    fig_maps(df, out)
    fig_types(df, out)
    fig_isophote(df, out)
    cat = pd.read_parquet(a.cat)
    summ = {}
    for s in ('exp_q50', 'bd10', 'bd30', 'twist30', 'egrad'):
        D, fits = consequence(df, cat, a.szd, out, s)
        fig_consequence(D, fits, out, s)
        summ[s] = {m: (round(f['chi2'], 2), round(f['chi2_diag'], 1), f['dof']) for m, f in fits.items()}
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
