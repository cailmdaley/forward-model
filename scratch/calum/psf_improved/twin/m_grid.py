"""m over the cut grid for both twin arms, with one DES weight table per cut fitted on the summed sheared sims of
both arms (the review's 'pair_shared', psf_lead/review_river_twin/table_check.py), refitted in every tile deletion.
A table refitted per sheared sim (weight_table: self) follows the applied shear and biases m by -1 to -3.4e-3.

Per cut: each arm's m1, m2 and component mean, and stamp - released, all with delete-one-tile jackknife errors (the
component mean's error from the jackknife of the mean itself, so the m1-m2 correlation is kept). Across cuts within an
arm: the change from the 0.707, S/N 10 cut, each cut with its own arm table (cells differ between cuts), jackknifed
together. Also the release-table numbers at 0.707, S/N 10. Run in the sp_validation image (run_paired.sh).

Other arms and tables (the true-PSF arm, build-a-true-psf-arm-and-run-it): --arms names the arms, --table-arms the
arms whose summed sheared sims fit each cut's table (default: all of --arms), --pairs the differences to report,
--within-table shared scores the within-arm cut changes under that same table (default arm: each arm's own, as
before), --save-deletions keeps every arm's deletion samples per cut for errors on ratios of jackknife errors. The
defaults reproduce the twin's released/stamp scoring exactly.

usage: python m_grid.py OUT.json [--arms released stamp true] [--table-arms stamp true] [--pairs stamp-true ...]
       [--within-table shared] [--save-deletions DEL.npz]
"""
import argparse, json
import numpy as np
import yaml
from sp_validation import data_roots, response as R

ROOT = '/scratch/cmurray/psf_improved/twin/g2c25'
ROOTS = {'released': ROOT, 'stamp': ROOT, 'true': '/scratch/cmurray/psf_improved/truepsf/g2c25'}
ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--arms', nargs='+', default=['released', 'stamp'])
ap.add_argument('--table-arms', nargs='+')
ap.add_argument('--pairs', nargs='+', default=['stamp-released'])
ap.add_argument('--within-table', choices=('arm', 'shared'), default='arm')
ap.add_argument('--save-deletions')
args = ap.parse_args()
ARMS = tuple(args.arms)
TABLE_ARMS = tuple(args.table_arms or ARMS)
PAIRS = [tuple(p.split('-')) for p in args.pairs]
assert set(TABLE_ARMS) <= set(ARMS) and all(set(p) <= set(ARMS) for p in PAIRS)
G = 0.025
CUTS = {'s0.707 n10': '-s0p707-self', 's0.6 n10': '-s0p6n10-self', 's0.5 n10': '-s0p5n10-self', 's0.4 n10': '-s0p4-self',
        's0.3 n10': '-s0p3-self', 's0.707 n7': '-s0p707n7-self', 's0.6 n7': '-s0p6n7-self', 's0.5 n7': '-s0p5n7-self',
        's0.4 n7': '-s0p4n7-self', 's0.3 n7': '-s0p3n7-self'}
REF = 's0.707 n10'
RELEASE_TABLE = '/project/6001537/cdaley/unions/data/v2.x/v2.0.0/catalogs/des_weights.fits'


def load(d):
    man = yaml.safe_load(open(f'{d}/manifest.yaml'))
    L = lambda s: R.Sums.load(f"{d}/{s}_{man['layout']}_{man['num']}/response_sums_ngmix.npz")
    return {p['component']: (L(p['plus']), L(p['minus'])) for p in man['pairs']}


def flat(P):
    return [s for pr in P.values() for s in pr]


def mvec(P, table):
    r = R.shear_bias(P, G, table)
    return np.array([r['m1'], r['m2'], 0.5 * (r['m1'] + r['m2']), r['c1'], r['c2']])


def run(groups):
    """groups: list of (pairs-by-arm dict, table rule on the retained sums of that group's table arms (TABLE_ARMS
    present in it, else all its arms) or a fixed Table). Returns full values [group][arm] and deletion samples
    [deletion][group][arm] of mvec."""
    def tab(rule, P):
        if isinstance(rule, R.Table):
            return rule
        arms = [a for a in P if a in TABLE_ARMS] or list(P)
        return rule([s for a in arms for s in flat(P[a])])
    full = [{a: mvec(P, tab(rule, Ps)) for a, P in Ps.items()} for Ps, rule in groups]
    sims = [s for Ps, _ in groups for a in Ps for s in flat(Ps[a])]
    dels = []
    for ret in zip(*(s.deletions() for s in sims)):
        it = iter(ret); row = []
        for Ps, rule in groups:
            mine = {a: {j: (next(it), next(it)) for j in Ps[a]} for a in Ps}
            t = tab(rule, mine)
            row.append({a: mvec(mine[a], t) for a in mine})
        dels.append(row)
    return full, dels


def jk(x):
    x = np.asarray(x); n = len(x)
    return np.sqrt((n - 1) / n * ((x - x.mean(0)) ** 2).sum(0))


shared = lambda sums: R.fit_table(sum(sums[1:], sums[0]), 3)
data = {c: {a: load(f'{ROOTS[a]}/{a}-mbias{suf}') for a in ARMS} for c, suf in CUTS.items()}
KEYS = ['m1', 'm2', 'mean', 'c1', 'c2']
out = dict(table=f'one DES table per cut fitted on the summed sheared sims of {"+".join(TABLE_ARMS)} (min_count 3), '
                 'refitted per deletion',
           within_table=('each arm its own table' if args.within_table == 'arm' else 'the same per-cut table'),
           arms=list(ARMS), g_in=G, cuts={}, vs_ref_within_arm={}, release_table_s0707_n10={})
deletions = {}


def fmt(v, e): return {k: [float(v[i]), float(e[i])] for i, k in enumerate(KEYS)}


for c, Ps in data.items():
    full, dels = run([(Ps, shared)])
    o = {a: fmt(full[0][a], jk([d[0][a] for d in dels])) for a in ARMS}
    for x, y in PAIRS:
        o[f'{x}-{y}'] = fmt(full[0][x] - full[0][y], jk([d[0][x] - d[0][y] for d in dels]))
    out['cuts'][c] = o
    deletions[c] = np.array([[d[0][a] for a in ARMS] for d in dels])
    print(c, ' '.join('%s m %+.1f %+.1f mean %+.1f+-%.1f' % (a, 1e3 * o[a]['m1'][0], 1e3 * o[a]['m2'][0], 1e3 * o[a]['mean'][0], 1e3 * o[a]['mean'][1])
                      for a in ARMS + tuple(f'{x}-{y}' for x, y in PAIRS)), flush=True)
    if c == REF: continue
    # within each arm: this cut against the reference cut, each with its own arm-shared table, jackknifed together
    o2 = {}
    for a in ARMS:
        arms = [a] if args.within_table == 'arm' else sorted(set(TABLE_ARMS) | {a}, key=ARMS.index)
        full, dels = run([({b: data[c][b] for b in arms}, shared), ({b: data[REF][b] for b in arms}, shared)])
        o2[a] = fmt(full[0][a] - full[1][a], jk([d[0][a] - d[1][a] for d in dels]))
    out['vs_ref_within_arm'][c] = o2
    print('   vs', REF, ' '.join('%s mean %+.1f+-%.1f' % (a, 1e3 * o2[a]['mean'][0], 1e3 * o2[a]['mean'][1]) for a in ARMS), flush=True)

rel = R.read_table(data_roots.local(RELEASE_TABLE))
full, dels = run([(data[REF], rel)])
o = {a: fmt(full[0][a], jk([d[0][a] for d in dels])) for a in ARMS}
for x, y in PAIRS:
    o[f'{x}-{y}'] = fmt(full[0][x] - full[0][y], jk([d[0][x] - d[0][y] for d in dels]))
out['release_table_s0707_n10'] = o
print('release table', ' '.join('%s mean %+.1f+-%.1f' % (a, 1e3 * o[a]['mean'][0], 1e3 * o[a]['mean'][1]) for a in ARMS + tuple(f'{x}-{y}' for x, y in PAIRS)))
json.dump(out, open(args.out, 'w'), indent=1)
if args.save_deletions:
    # per cut: [deletion, arm, (m1, m2, mean, c1, c2)], arms in --arms order, deletions in the sums' tile order
    np.savez(args.save_deletions, arms=np.array(ARMS), keys=np.array(KEYS), cuts=np.array(list(deletions)),
             **{c.replace(' ', '_'): v for c, v in deletions.items()})
