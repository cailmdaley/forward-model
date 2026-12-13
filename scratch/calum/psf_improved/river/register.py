"""Register an existing ShapePipe products directory as a branch's cached campaign (symlink + manifest), after checking
that its run yaml sets exactly the branch's ShapePipe keys and that it ran from the branch's code commit.
  python register.py REGION BRANCH PRODUCTS_DIR RUN_YAML JOBLOG"""
import sys, os, json, re, yaml
import stages as S
region, branch, prod, ryaml, jlog = sys.argv[1:6]
k, up = S.key(region, branch, 'campaign')
cfg = yaml.safe_load(open(ryaml))
for kk, v in S.sp_keys(branch).items():
    assert cfg.get(kk) == v, f'{ryaml}: {kk}={cfg.get(kk)!r}, branch {branch} wants {v!r}'
tiles = open(S.REGIONS[region]['tiles']).read().split()
assert open(cfg['tile_list']).read().split() == tiles, 'tile list differs from the region'
commit = re.search(r'job_patch: clone at (\w+)', open(jlog).read()).group(1)
assert commit == S.CODE[S.BRANCHES[branch]['code']]['commit'], f'ran at {commit}'
d = f'{S.CACHE}/campaign/{k}'; os.makedirs(d, exist_ok=True)
if not os.path.islink(f'{d}/products'): os.symlink(os.path.realpath(prod), f'{d}/products')
json.dump(dict(region=region, branch=branch, choices=up, sp_keys=S.sp_keys(branch), products=os.path.realpath(prod),
               run_yaml=os.path.realpath(ryaml), joblog=os.path.realpath(jlog), commit=commit,
               provenance='registered: run by the is-it-all-psfex thread (patch campaign), not rerun'),
          open(f'{d}/manifest.json', 'w'), indent=1)
print(branch, '->', d)
