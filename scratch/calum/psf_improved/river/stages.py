"""The river: stages from images to calibrated shapes, the named choices at each, and branches (one choice per stage).

A branch's products are cached under CACHE/<stage-group>/<key>, where key hashes the region and every choice upstream
of (and including) the group's last stage, so an estuary costs only what lies downstream of where it leaves the main
channel. Each cache entry holds manifest.json saying exactly what made it.

Stage groups (what is computed together):
  campaign  star_selection, psf_model, galaxy_psf, detector, shape   -- one ShapePipe campaign (sp run) per region
  mouth     selection, calibration                                    -- cheap, done by deliver.py from the catalogue
Star-only branches of the PSF model (refit.py / score_exp.py on the 140 packaged exposures) are the 'stars140'
region's campaign group; see ../README.md.
"""
import hashlib, json

CACHE = '/scratch/cmurray/psf_improved/cache'
REGIONS = {
    'patch12': dict(tiles='/project/6001537/cmurray/psf_improved/regions/patch12.txt',
                    what='12 contiguous tiles 289-295.280-282, the position-stamp thread\'s ShapePipe patch (~3 deg2, 24 exposures)'),
    'g2c25': dict(tiles='/project/6001537/cmurray/psf_improved/regions/g2c25.txt',
                  what='5x5 tiles 251-255.244-248 at the centre of the shared image-sim field g2-253-246 (survey interior), '
                       'so the real campaign has a simulated twin on the same tiles',
                  inputs=dict(tiles='/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles',
                              exposures='/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/exposures',
                              catalogues='/scratch/cmurray/psf_improved/inputs/catalogues',
                              masks='/project/def-mjhudson/unions-wl/masks/dr6-2026-09-29'),
                  sim_field='g2-253-246'),
    'p3ab400': dict(tiles='/project/6001537/cmurray/psf_improved/regions/p3ab400.txt',
                    what='400 contiguous P3a+P3b tiles (100 deg2): rows 277-296, the 20 central tiles of each row of the genshear '
                         '100 deg2 footprint; the combined-PSF campaign that scores gates G1-G5 (regions/make_p3ab400.py)',
                    chunks=[f'/project/6001537/cmurray/psf_improved/regions/p3ab400/chunk-{i:02d}.txt' for i in range(16)],
                    inputs=dict(tiles='/project/def-mjhudson/unions-wl/tiles', exposures='/project/def-mjhudson/unions-wl/exposures',
                                catalogues='/project/def-mjhudson/unions-wl/catalogues',
                                masks='/project/def-mjhudson/unions-wl/masks/dr6-2026-09-29'),
                    sample_a='/project/6001537/cmurray/psf_improved/sampleA/sampleA_p3ab400.fits'),
}
CODE = {
    'sp-7a697ea1': dict(clone='/project/6001537/cmurray/psf_improved/shapepipe-7a697ea1', commit='7a697ea1',   # worktree of shapepipe/
                        what='feat/galaxy-psf-stamp-phase: registration of galaxies against phase-rendered stamps (fc1d5781) and the stamp_phase run key'),
    'sp-f97983f8': dict(clone='/project/6001537/cmurray/psf_improved/shapepipe', commit='f97983f8',
                        what='7a697ea1 + run key inputs.psf_train_stars: star_colour_runner trains PSFEx on a listed catalogue '
                             '(EXP, RA, DEC) matched to the exposure\'s SExtractor rows, reserve stars excluded; unset = as 7a697ea1'),
    'sp-psfdetect': dict(clone='/project/6001537/cmurray/psf_improved/psfdetect/shapepipe', commit='41770709',  # worktree, branch river-psfdetect
                         what='f97983f8 + run keys detect_kernel / detect_thresh: tile_detect filters with a per-tile kernel '
                              'built from the exposures\' PSFEx models (coadd_psf) at detect_thresh; unset = as f97983f8'),
    'sp-psfdetect-map': dict(clone='/project/6001537/cmurray/psf_improved/psfdetect/shapepipe-map', commit='55abd6ad',  # worktree, branch river-psfdetect-map
                             what='41770709 + detect_kernel coadd_psf_map: SExtractor dual-image detection on the tile correlated with the '
                                  'local coadd PSF (16x16 grid, bilinear), measurement on the tile'),
}
SAMPLE_A = '/project/6001537/cmurray/psf_improved/sampleA/sampleA_g2c25.fits'
STAGES = [
    ('code', CODE),
    ('star_selection', {
        'released': dict(what='run 1 setools box on FWHM_IMAGE, mag 18-22, 20% reserve', sp={}),
        'sampleA': dict(what='DES-chain sample A (fit_sel seedx_nobin_f225_n4: Gaia-seeded T_WIN locus to r 22.5, 4 sigma, '
                             'Gaia non-single stars out) in place of the box; the same 20% reserve held out (sampleA/select_A.py)',
                        sp=dict(inputs=dict(psf_train_stars=SAMPLE_A))),
    }),
    ('psf_model', {
        'psfex-1.0': dict(what='PSFEx 3.21.1, PSF_SAMPLING 1.0 (released)', sp=dict(psfex_config='default.psfex')),
        'psfex-0.7': dict(what='PSFEx 3.21.1, PSF_SAMPLING 0.7 (shapepipe#1012)', sp=dict(psfex_config='default_0p7.psfex')),
    }),
    ('galaxy_psf', {
        'centred': dict(what='stamp drawn centred on the pixel grid (released)', sp=dict(stamp_phase=False)),
        'position': dict(what='stamp drawn at the galaxy\'s sub-pixel position, galaxies registered to it (shapepipe#1034)', sp=dict(stamp_phase=True)),
    }),
    ('detection', {
        'round': dict(what='SExtractor DETECT_THRESH 1.0, round gauss_3.0_7x7, MINAREA 3, joined to the UNIONS catalogue (released)',
                      sp={}),
        'psf-tile': dict(what='per-tile mean coadd PSF as the filter (15x15, from the exposures\' PSFEx models), DETECT_THRESH 0.68 '
                              '(matched to the round filter\'s completeness in the twin), SExtractor\'s own NUMBER, no UNIONS join',
                         sp=dict(tile_detection='sextractor', detect_kernel='coadd_psf', detect_thresh=0.68)),
        'psf-map': dict(what='detection image = tile correlated with the local coadd PSF (varies across the tile, ~0.13 deg grid), '
                             'dual-image mode, DETECT_THRESH 4.1 sigma of that image (matched to the round filter\'s twin completeness), no UNIONS join',
                        sp=dict(tile_detection='sextractor', detect_kernel='coadd_psf_map', detect_thresh=4.1)),
    }),
    ('detector', {'none': dict(what='no brighter-fatter or other detector correction', sp={})}),
    ('shape', {'ngmix-mcal': dict(what='ngmix metacalibration as run in v2 (16 chunks, uberseg, fourfold_zero defects)', sp={})}),
    ('selection', {
        'v2': dict(what='FLAGS=0, r masks, IMAFLAGS_ISO=0, S/N>10, T/T_psf>0.5, 17.5<MAG_AUTO<24.7, all mcal flags 0', size=0.5, snr=10.),
        'size0.4': dict(what='as v2 with T/T_psf > 0.4', size=0.4, snr=10.),
        'size0.3': dict(what='as v2 with T/T_psf > 0.3', size=0.3, snr=10.),
    }),
    ('calibration', {'mcal-global': dict(what='mean R11, R22 of the selection, no selection response')}),
]
GROUPS = {'campaign': ['code', 'star_selection', 'psf_model', 'galaxy_psf', 'detection', 'detector', 'shape'],
          'mouth': ['selection', 'calibration']}
ORDER = [s for s, _ in STAGES]
DEFAULTS = {'detection': 'round'}          # a stage added after branches were cached: its default is left out of keys

BRANCHES = {
    # the main channel as released
    'released': dict(code='sp-7a697ea1', star_selection='released', psf_model='psfex-1.0', galaxy_psf='centred',
                     detector='none', shape='ngmix-mcal', selection='v2', calibration='mcal-global'),
    # estuary 1: the position stamp (0.7 px, at the galaxy's position, registration)
    'stamp': dict(code='sp-7a697ea1', star_selection='released', psf_model='psfex-0.7', galaxy_psf='position',
                  detector='none', shape='ngmix-mcal', selection='v2', calibration='mcal-global'),
    # its two halves, already run on patch12
    'stamp-0.7-centred': dict(code='sp-7a697ea1', star_selection='released', psf_model='psfex-0.7', galaxy_psf='centred',
                              detector='none', shape='ngmix-mcal', selection='v2', calibration='mcal-global'),
    'stamp-1.0-position': dict(code='sp-7a697ea1', star_selection='released', psf_model='psfex-1.0', galaxy_psf='position',
                               detector='none', shape='ngmix-mcal', selection='v2', calibration='mcal-global'),
}
# estuary 2: sample A's training stars on the position stamp
BRANCHES['stamp+A'] = dict(BRANCHES['stamp'], code='sp-f97983f8', star_selection='sampleA')
# PSF-shaped tile detection on the position stamp (faint-end finding round-detection-filter-selects-anti-aligned-noise)
BRANCHES['stamp+psfdetect'] = dict(BRANCHES['stamp'], code='sp-psfdetect', detection='psf-tile')
BRANCHES['stamp+psfdetect-map'] = dict(BRANCHES['stamp'], code='sp-psfdetect-map', detection='psf-map')
for b in ('released', 'stamp'):          # the selection estuaries on each
    for s in ('size0.4', 'size0.3'):
        BRANCHES[f'{b}+{s}'] = dict(BRANCHES[b], selection=s)


def key(region, branch, group):
    """Cache key of a branch's stage group: the region and every choice up to the group's last stage."""
    b = BRANCHES[branch]; last = ORDER.index(GROUPS[group][-1])
    up = {s: b.get(s, DEFAULTS.get(s)) for s in ORDER[:last + 1]
          if not (s in DEFAULTS and b.get(s, DEFAULTS[s]) == DEFAULTS[s])}
    return hashlib.sha1(json.dumps(dict(region=region, **up), sort_keys=True).encode()).hexdigest()[:12], up


def sp_keys(branch, region=None):
    """The ShapePipe run-yaml keys a branch's campaign choices set. A region with its own sample A file trains on it."""
    out = {}
    for s, ch in STAGES:
        if s in GROUPS['campaign'] and s != 'code':
            out.update(ch[BRANCHES[branch].get(s, DEFAULTS.get(s))].get('sp', {}))
    if 'inputs' in out and 'psf_train_stars' in out['inputs']:
        out['inputs'] = dict(out['inputs'], psf_train_stars=sample_a(region))
    return out


def sample_a(region):
    return REGIONS.get(region, {}).get('sample_a', SAMPLE_A)


def chunk_products(region, branch):
    """Products directories of a branch's campaign: one, or one per chunk of a chunked region (those that exist)."""
    import os
    d = f"{CACHE}/campaign/{key(region, branch, 'campaign')[0]}"
    if 'chunks' not in REGIONS[region]: return [f'{d}/products']
    return [p for i in range(len(REGIONS[region]['chunks'])) if os.path.isdir(p := f'{d}/chunk-{i:02d}/products')]


def choice(branch, stage):
    return dict(STAGES)[stage][BRANCHES[branch].get(stage, DEFAULTS.get(stage))]
