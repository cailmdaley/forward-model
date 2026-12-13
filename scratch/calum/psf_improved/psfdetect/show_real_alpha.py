import json, sys
d = json.load(open(sys.argv[1])); f = lambda v: '%+.4f+-%.4f' % tuple(v)
print('test branch', d.get('test_branch'))
for k, r in d['results'].items():
    print('%-13s n %6d/%6d aR %s aP %s dA %s | R %.3f/%.3f RS %+.4f/%+.4f dR %s | Ronly n%5d %s  Ponly n%5d %s' % (
        k, r['n_round'], r['n_psfdetect'], f(r['alpha_round']), f(r['alpha_psfdetect']), f(r['d_alpha']), r['R_round'][0],
        r['R_psfdetect'][0], r['R_S_round'][0], r['R_S_psfdetect'][0], f(r['d_R']), r['round_only']['n'], f(r['round_only']['alpha']),
        r['psfdetect_only']['n'], f(r['psfdetect_only']['alpha'])))
print(d['check_own_mag_auto'])
