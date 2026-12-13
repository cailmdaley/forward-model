"""Bound on a within-galaxy radial gradient of the alignment, g = dA/d ln a, from the paired
DES Y6 - Tractor amplitudes (DES lane REPORT.md section 2, Tractor-size sextiles) and the simulated
ln(a_DES / a_Tractor) per cell: A_DES - A_Tractor = g * dln for an alignment linear in ln a.
"""
import csv, json, os, sys
import numpy as np

ANA = sys.argv[1] if len(sys.argv) > 1 else '/scratch/cmurray/tractor_sims/analysis'
VD = '/scratch/cmurray/ia_l11/validation_size/des/vd_fits.json'
# paired A_Tractor per sextile (REPORT.md section 2, first column)
AT = {0: [2.66, 0.98, -0.61, -1.66, -3.68, -5.54], 1: [1.65, 1.33, 1.01, -0.17, -2.17, -2.60],
      2: [1.81, 0.10, 0.28, -0.25, -1.33, -3.38]}
# paired dA = A_DES - A_Tractor and its paired error, REPORT.md section 2 (DES lane, 27 Nov)
DA = {0: [(0.02, 0.05), (-0.00, 0.08), (-0.04, 0.07), (0.04, 0.08), (-0.18, 0.13), (0.17, 0.29)],
      1: [(0.02, 0.09), (0.12, 0.06), (-0.00, 0.06), (-0.12, 0.06), (-0.14, 0.07), (-0.40, 0.12)],
      2: [(0.29, 0.35), (-0.09, 0.15), (-0.09, 0.09), (0.04, 0.09), (-0.12, 0.10), (-0.22, 0.13)]}
cells = list(csv.DictReader(open(f'{ANA}/consequence_cells_exp_q50.csv')))  # exp-disc kernel, matching the DES kernel
vd = json.load(open(VD))
rows = []
for z in (0, 1, 2):
    c = [r for r in cells if int(r['z']) == z]
    lnR = np.log([float(r['R']) for r in c])
    dl = np.array([float(r['dln_a_des_tr']) for r in c])
    rt = np.array([float(r['Rtot']) for r in c])
    for s in range(6):
        R = vd[f'z{z}']['cells'][f't/s{s}/tractor']['med_R_kpc']
        d = float(np.interp(np.log(R), lnR, dl))  # clamps beyond the measured cells
        Rt = float(np.interp(np.log(R), lnR, rt))
        # DES is response-calibrated, the Tractor is not: dA = g dln + A_T (1/Rtot - 1); remove the second term
        dA, err = DA[z][s]
        rows.append((z, s, R, d, dA - AT[z][s] * (1 / Rt - 1), err, Rt))
rows = np.array(rows)
x, y, e = rows[:, 3], rows[:, 4], rows[:, 5]
w = 1 / e ** 2
g = np.sum(w * x * y) / np.sum(w * x * x)
ge = 1 / np.sqrt(np.sum(w * x * x))
chi2 = np.sum(w * (y - g * x) ** 2)
for r in rows:
    print('z%d s%d R %.2f dln %.3f dA(response-corrected) %+.3f +- %.2f Rtot %.3f' % tuple(r))
# the across-galaxy slope of the measured A1 with ln R_e (any-res blue discs, 3 -> 12 kpc)
acr = []
for z in (0, 1, 2):
    c = [r for r in cells if int(r['z']) == z]
    X, Y, E = np.log([float(r['R']) for r in c]), np.array([float(r['A']) for r in c]), np.array([float(r['err']) for r in c])
    W = 1 / E ** 2
    Xm = np.sum(W * X) / W.sum()
    acr.append(np.sum(W * (X - Xm) * Y) / np.sum(W * (X - Xm) ** 2))
out = dict(g=g, g_err=ge, chi2=chi2, dof=len(y) - 1, across_slope=[float(a) for a in acr],
           note='g = dA/d ln a within galaxies (isophote alignment linear in ln a); kernel of exp q0.5 discs; DES as Gaussian-weighted moments, weight FWHM ' + os.environ.get('DES_W', '2.0') + '", reconvolution PSF 1.07"')
print(json.dumps(out, indent=1))
json.dump(out, open(f'{ANA}/gradient_bound.json', 'w'), indent=1)

# figure: paired DES - Tractor against where the two measure, with the fitted within-galaxy gradient
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e7e7e7', 'axes.edgecolor': '#c2c2c2'})
ZC = {0: '#257de0', 1: '#f47230', 2: '#00b894'}
ZL = {0: '0.05<z<0.20', 1: '0.20<z<0.35', 2: '0.35<z<0.55'}
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for z in (0, 1, 2):
    m = rows[:, 0] == z
    ax.errorbar(rows[m, 3], rows[m, 4], rows[m, 5], fmt='o', ms=4.5, color=ZC[z], label=ZL[z], lw=1.2)
xx = np.linspace(-0.55, 0, 10)
ax.plot(xx, g * xx, color='#191919', lw=1.6, label=f'fit: g = {g:+.2f} ± {ge:.2f} per e-fold')
ax.plot(xx, np.mean(acr) * xx, color='#9c9c9c', ls='--', lw=1.5,
        label=f'if g = across-galaxy slope ({np.mean(acr):.1f})')
ax.axhline(0, color='#c2c2c2', lw=0.8)
ax.set_ylim(-1.0, 3.2)
ax.set_xlabel('ln(a_DES / a_Tractor): how much further in DES measures')
ax.set_ylabel('A1(DES) − A1(Tractor), paired')
ax.legend(fontsize=7, loc='upper right')
ax.set_title('Within-galaxy alignment gradient from DES vs Tractor', fontsize=9.5, fontweight='bold')
fig.savefig(f'{ANA}/fig6_gradient_bound.png', dpi=150, bbox_inches='tight')
