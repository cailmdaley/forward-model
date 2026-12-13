"""Project tile counts for C1 and G6 from the twin's tile-jackknife errors (out/twin/m_grid.json). sigma ∝ 1/sqrt(N_tiles)."""
import json, numpy as np
d = json.load(open('/project/6001537/cmurray/psf_improved/out/twin/m_grid.json'))
N0 = 25
need = lambda s, t: N0 * (s / t) ** 2
cuts = list(d['cuts']); ctrl = 's0.707 n10'
print('rho(stamp,released) per cut, component mean / m1 / m2:')
rhos = []
for c in cuts:
    o = d['cuts'][c]; r = []
    for k in ('mean', 'm1', 'm2'):
        a, b, x = o['stamp'][k][1], o['released'][k][1], o['stamp-released'][k][1]
        r.append((a*a + b*b - x*x) / (2*a*b))
    rhos.append(r); print(f'  {c:11s}', ' '.join(f'{v:+.2f}' for v in r))
rhos = np.array(rhos); print('  median', np.median(rhos, 0).round(2), 'mean', rhos.mean(0).round(2))
T = 2.5e-3
single = np.array([[d['cuts'][c]['stamp'][k][1] for k in ('m1', 'm2')] for c in cuts])
paired = np.array([[d['vs_ref_within_arm'][c]['stamp'][k][1] for k in ('m1', 'm2')] for c in cuts if c != ctrl])
pk = [c for c in cuts if c != ctrl]
grid8 = ['s0.707 n10','s0.5 n10','s0.4 n10','s0.3 n10','s0.707 n7','s0.5 n7','s0.4 n7','s0.3 n7']
s8 = np.array([[d['cuts'][c]['stamp'][k][1] for k in ('m1','m2')] for c in grid8])
p8 = np.array([[d['vs_ref_within_arm'][c]['stamp'][k][1] for k in ('m1','m2')] for c in grid8 if c != ctrl])
p8n = np.array([[d['vs_ref_within_arm'][c]['stamp'][k][1] for k in ('m1','m2')] for c in grid8 if c not in (ctrl,'s0.707 n7')])
rms = lambda a: np.sqrt((a**2).mean())
print('\nC1 (stamp, per component, target 2.5e-3), rule grid of 8 cuts:')
for name, a in [('m(cut) single', s8), ('paired m(cut)-m(ctrl), 7 cuts', p8), ('paired, 6 cuts excl 0.707n7', p8n)]:
    print(f'  {name:32s} rms {1e3*rms(a):.2f} max {1e3*a.max():.2f} -> N(rms) {need(rms(a),T):5.0f}  N(max) {need(a.max(),T):5.0f}')
print('  per-entry paired errors (1e-3):', {c: (1e3*np.array([d['vs_ref_within_arm'][c]['stamp'][k][1] for k in ('m1','m2')])).round(1).tolist() for c in grid8 if c!=ctrl})
print('  jackknife error on sigma with 25 tiles ~ 1/sqrt(2*24) =', round(1/np.sqrt(48), 3))
for N in (75, 100, 125, 150, 175, 200):
    f = np.sqrt(N0/N); print(f'   N={N}: single rms {1e3*rms(s8)*f:.2f} max {1e3*s8.max()*f:.2f} | paired rms {1e3*rms(p8n)*f:.2f} max {1e3*p8.max()*f:.2f}')
print('\nG6 proxy: stamp - released component mean (1e-3), target sigma 1.0e-3:')
x = np.array([d['cuts'][c]['stamp-released']['mean'][1] for c in grid8])
for c, v in zip(grid8, x): print(f'  {c:11s} {1e3*v:.2f} -> N {need(v,1e-3):5.0f}')
print(f'  control -> N {need(x[0],1e-3):.0f}; rms over 8 cuts {1e3*rms(x):.2f} -> N {need(rms(x),1e-3):.0f}')
for N in (125, 150, 200, 250, 350):
    print(f'   N={N}: sigma_G6 control {1e3*x[0]*np.sqrt(N0/N):.2f}, rms-cut {1e3*rms(x)*np.sqrt(N0/N):.2f}')
