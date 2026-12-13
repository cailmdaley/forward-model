"""Launch a branch's campaign on a region: write its run yaml into the cache entry, its manifest, and submit (or print).

  python run.py REGION BRANCH [--chunk N] [--submit] [--dry] [--sbatch "<extra sbatch-fair args>"]

The run yaml takes the science keys of the v2 release (as cdaley's smk-b01/b05, via the patch campaign's run_A.yaml),
the region's inputs and tile list, and the branch's ShapePipe keys (stages.sp_keys). Products go to
CACHE/campaign/<key>/products, so a second branch with the same campaign choices finds them and is never rerun.
--dry runs `sp run -n` on the login node (lightweight: builds the DAG only). Without --submit, prints the command.
A chunked region (REGIONS[r]['chunks']) runs one chunk per campaign: --chunk N takes chunk N's tile list and writes to
CACHE/campaign/<key>/chunk-NN/, so the chunks of one branch share its cache key and never share a products tree.
"""
import argparse, json, os, subprocess, yaml
import stages as S

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = '/project/6001537/cmurray/is_it_all_psfex/patch/run_A.yaml'   # science keys of v2; read, never edited
CONTAINER = '/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif'

ap = argparse.ArgumentParser()
ap.add_argument('region'); ap.add_argument('branch')
ap.add_argument('--submit', action='store_true'); ap.add_argument('--dry', action='store_true')
ap.add_argument('--chunk', type=int, default=None)
ap.add_argument('--sbatch', default='--cpus-per-task=96 --mem=380000M --time=8:00:00')
a = ap.parse_args()

reg = S.REGIONS[a.region]
k, up = S.key(a.region, a.branch, 'campaign')
d = f'{S.CACHE}/campaign/{k}'
if os.path.islink(f'{d}/products'):
    raise SystemExit(f'{a.branch} on {a.region} is a registered campaign ({d}); nothing to run')
assert ('chunks' in reg) == (a.chunk is not None), 'a chunked region needs --chunk, an unchunked one refuses it'
top, tiles, tag = d, reg['tiles'], ''
if a.chunk is not None:
    tiles, tag = reg['chunks'][a.chunk], f'-c{a.chunk:02d}'
    d = f'{top}/chunk-{a.chunk:02d}'
os.makedirs(d, exist_ok=True)

cfg = yaml.safe_load(open(BASE))
cfg['run'] = f'river-{a.region}-{k}{tag}'
cfg['container'] = CONTAINER
cfg['tile_list'] = tiles
cfg['inputs'] = dict(cfg['inputs'], **reg.get('inputs', {}))
cfg['outputs'] = dict(run_dir=f'/scratch/cmurray/psf_improved/work/{k}{tag}',   # job_campaign.sh moves it node-local
                      products_dir=f'{d}/products', index_db=f'{d}/products/index/run_index.sqlite')
for kk, vv in S.sp_keys(a.branch, a.region).items():           # inputs.* keys join the region's inputs, the rest are top level
    if kk == 'inputs': cfg['inputs'].update(vv)
    else: cfg[kk] = vv
ry = f'{d}/run.yaml'
yaml.safe_dump(cfg, open(ry, 'w'), sort_keys=False)

code = S.CODE[up['code']]
head = subprocess.run(['git', '-C', code['clone'], 'rev-parse', '--short=8', 'HEAD'], capture_output=True, text=True).stdout.strip()
assert head.startswith(code['commit']), f"clone {code['clone']} is at {head}, branch wants {code['commit']}"
man = f'{d}/manifest.json'
m = json.load(open(man)) if os.path.exists(man) else {}
m.update(region=a.region, branch=a.branch, choices=up, sp_keys=S.sp_keys(a.branch, a.region), products=f'{d}/products',
         run_yaml=ry, commit=code['commit'], clone=code['clone'], provenance='run by river/run.py')
if a.chunk is not None:
    m.update(chunk=a.chunk, tile_list=tiles)
    tm = f'{top}/manifest.json'                      # the branch's manifest, as deliver.py reads it
    T = json.load(open(tm)) if os.path.exists(tm) else {}
    T.update(region=a.region, branch=a.branch, choices=up, sp_keys=S.sp_keys(a.branch, a.region), commit=code['commit'],
             clone=code['clone'], chunked=len(reg['chunks']), provenance='run by river/run.py, one campaign per chunk')
    json.dump(T, open(tm, 'w'), indent=1)
json.dump(m, open(man, 'w'), indent=1)

cmd = f'SP_CLONE={code["clone"]} ~/bin/sbatch-fair {a.sbatch} --job-name=river-{a.region}{tag}-{a.branch} {HERE}/job_campaign.sh {ry}'
print(f'{a.branch} on {a.region}: key {k}\n  {ry}\n  {cmd}')
if a.dry:
    env = dict(os.environ, SP_PROFILE='nibi', SP_SNAKEMAKE_ENV='/project/6001537/cmurray/is_it_all_psfex/patch/smk-env',
               SP_STATE_DIR=f'/scratch/cmurray/psf_improved/drystate/{k}{tag}', OPENBLAS_NUM_THREADS='1')
    subprocess.run(f'source $SP_SNAKEMAKE_ENV/bin/activate && {code["clone"]}/workflow/bin/sp run -c {ry} -n --executor dryrun 2>&1 | tail -40',
                   shell=True, executable='/bin/bash', env=env)
if a.submit:
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(out.stdout, out.stderr)
    import re
    jid = re.search(r'Submitted batch job (\d+)', out.stdout + out.stderr)
    m.setdefault('jobs', []).append(jid.group(1) if jid else None); json.dump(m, open(man, 'w'), indent=1)
