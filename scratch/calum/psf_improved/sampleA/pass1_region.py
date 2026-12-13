"""Pass-1 run yamls for sample A on a chunked region: the released star stage only (PSFEx 1.0, the box, 20% reserve),
keeping each exposure's sexcat_ext, setools split and stats, so select_A.py can choose sample A from them.
One campaign per chunk (as river/run.py), products in /scratch/cmurray/psf_improved/sampleA/pass1_<region>/chunk-NN.

  python pass1_region.py REGION     -> prints one submit line per chunk (run on the 7a697ea1 worktree, as `released`)
"""
import os, sys, yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'river'))
import stages as S
R = sys.argv[1]; reg = S.REGIONS[R]
base = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pass1.yaml')))
clone = S.CODE['sp-7a697ea1']['clone']
OMIT = 'tile_exp_forest tile_merge_headers tile_get_catalogue tile_detect tile_vignets'
for i, tl in enumerate(reg['chunks']):
    p = f'/scratch/cmurray/psf_improved/sampleA/pass1_{R}/chunk-{i:02d}'
    os.makedirs(p, exist_ok=True)
    c = dict(base, run=f'sampleA-pass1-{R}-c{i:02d}', tile_list=tl, inputs=dict(reg['inputs']),
             outputs=dict(run_dir=f'/scratch/cmurray/psf_improved/work/sampleA-pass1-{R}-c{i:02d}', products_dir=p,
                          index_db=f'{p}/index/run_index.sqlite'))
    yaml.safe_dump(c, open(f'{p}/run.yaml', 'w'), sort_keys=False)
    print(f'SP_CLONE={clone} ~/bin/sbatch-fair --cpus-per-task=64 --mem=250000M --time=1:00:00 --job-name=sampleA-p1-{R}-c{i:02d} '
          f'/project/6001537/cmurray/psf_improved/river/job_campaign.sh {p}/run.yaml --omit-from {OMIT}')
