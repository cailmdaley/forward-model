"""Sample A training stars for the river's g2c25 exposures, as the DES-chain thread selects them.

  python select_A.py PASS1_PRODUCTS GAIA.npz EXPOSURES.csv OUT.fits [--then-delete-tars]

PASS1_PRODUCTS is the products tree of the pass-1 run (sampleA/pass1.yaml): per exposure one tar holding
sexcat_ext, setools' star_stat and 80/20 split, and the run's .psf. Each is unpacked into a run-dir layout,
packaged by package2.py (copied from starsel) and selected with fit_sel's seedx_nobin_f225_n4, as
psf_lead/deschain/des_chain.py:195 does.

Held out: the river's reserve stars (setools' star_split_ratio_20, seeded by file number, so the same stars the
stamp campaign reserves). They neither shape the locus nor enter A. starsel's extra test fifth is not held out
here: the river scores on its reserve alone.

OUT.fits: EXP, RA, DEC (what inputs.psf_train_stars reads), plus CCD, NUMBER, MAG_AUTO, SNR_WIN; a JSON summary
beside it.
"""
import sys, os, glob, json, tarfile, tempfile, subprocess, shutil
import numpy as np
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_sel as FS

FS.EXPDIR = os.environ.get('EXPDIR', '/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/exposures')
DEST = dict(sexcat_ext='mask_query_runner/output', star_split_ratio_20='setools_runner/output/rand_split',
            star_split_ratio_80='setools_runner/output/rand_split', star_stat='setools_runner/output/stat')

prod, gpath, expcsv, outf = sys.argv[1:5]
DELETE = '--then-delete-tars' in sys.argv[5:]       # chunked regions: drop pass 1's 0.9 GB-per-exposure tars once selected
G = np.load(gpath)
exps = [int(x) for x in open(expcsv).read().split()[1:]]
tmp = tempfile.mkdtemp(dir=os.environ.get('SLURM_TMPDIR', None))
rows, summ = [], {}
for E in exps:
    tars = glob.glob(f'{prod}/exp/*/{E}/psf/{E}.tar')
    if not tars:
        summ[E] = dict(missing=True); print(E, 'no pass-1 tar', flush=True); continue
    run = f'{tmp}/run-{E}'; S = f'{run}/output/run_sp_exp_SxSePsf'
    for d in set(DEST.values()) | {'psfex_runner/output'}:
        os.makedirs(f'{S}/{d}', exist_ok=True)
    with tarfile.open(tars[0]) as t:
        for m in t.getmembers():
            name = os.path.basename(m.name)
            if name.endswith('.psf'):
                d = 'psfex_runner/output'
            else:
                d = next((v for k, v in DEST.items() if name.startswith(k + '-')), None)
            if d is None: continue
            m.name = name
            t.extract(m, f'{S}/{d}')
    pkg = f'{tmp}/pkg-{E}'
    subprocess.run([sys.executable, f'{HERE}/package2.py', run, str(E), pkg], check=True)
    hd, hdrs, C = FS.load(pkg, str(E))
    gm, dt = FS.gaia_match(C, G, str(E)); C.update(gm)
    H = C['r1_reserve']
    C['test'] = H; C['m_bright'] = 16.8
    info = {}
    A = FS.select(C, FS.VARIANTS['seedx_nobin_f225_n4'], None, info) & ~H
    for h in hd.values(): h.close()
    rows.append(Table(dict(EXP=np.full(A.sum(), E, np.int64), RA=C['XWIN_WORLD'][A], DEC=C['YWIN_WORLD'][A],
                           CCD=C['ccd'][A].astype(np.int16), NUMBER=C['NUMBER'][A].astype(np.int64),
                           MAG_AUTO=C['MAG_AUTO'][A], SNR_WIN=C['SNR_WIN'][A])))
    r1t = C['r1_train']
    summ[E] = dict(nA=int(A.sum()), n_box_train=int(r1t.sum()), n_reserve=int(H.sum()), n_both=int((A & r1t).sum()),
                   n_gaia_clean=int(C['g_clean'].sum()), A_mag_max=float(C['MAG_AUTO'][A].max()) if A.any() else None,
                   **{k: v for k, v in info.items()})
    print(E, 'A', A.sum(), 'box train', r1t.sum(), 'both', (A & r1t).sum(), 'reserve', H.sum(), flush=True)
    shutil.rmtree(run); shutil.rmtree(pkg)
from astropy.table import vstack
T = vstack(rows); T.write(outf, overwrite=True)
json.dump(dict(n=len(T), exposures=summ), open(outf.replace('.fits', '.json'), 'w'), indent=1)
print('wrote', outf, len(T), 'stars from', len(rows), 'exposures', flush=True)
if DELETE and not any(v.get('missing') for v in summ.values()):
    shutil.rmtree(f'{prod}/exp'); print('deleted', f'{prod}/exp', flush=True)
