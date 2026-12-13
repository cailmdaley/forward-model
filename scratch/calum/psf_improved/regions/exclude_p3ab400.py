"""Drop from p3ab400 the tiles that depend on an exposure whose released star stage cannot run (found by sample A's
pass 1, 13 Dec): six pointings on M101 (RA 210-212, Dec 53.9-54.8), where the river code's PSF-star veto (the manual
mask, bit 8) empties whole CCDs, setools writes no split and the exposure fails its mandatory count. Chunk numbering is
kept; chunk lists and the exposure lists are rewritten. Run after make_p3ab400.py.
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
BAD = {'2079621', '2086574', '2086575', '2086581', '2086758', '2086759'}
J = json.load(open(f'{HERE}/p3ab400/chunk_exposures.json'))
drop = sorted(t for t, v in J['tile_exposures'].items() if BAD & set(v))
tiles = [t for t in open(f'{HERE}/p3ab400.txt').read().split() if t not in drop]
open(f'{HERE}/p3ab400.txt', 'w').write('\n'.join(tiles) + '\n')
for i in range(16):
    f = f'{HERE}/p3ab400/chunk-{i:02d}.txt'; tl = [t for t in open(f).read().split() if t not in drop]
    open(f, 'w').write('\n'.join(tl) + '\n')
    J['chunk_exposures'][f'chunk-{i:02d}'] = sorted(set(e for t in tl for e in J['tile_exposures'][t]))
J['excluded'] = dict(tiles=drop, exposures=sorted(BAD), why=__doc__.strip())
json.dump(J, open(f'{HERE}/p3ab400/chunk_exposures.json', 'w'), indent=0)
allexp = sorted(set(e for t in tiles for e in J['tile_exposures'][t]))
open(f'{HERE}/p3ab400/exposures.txt', 'w').write('\n'.join(allexp) + '\n')
print(len(drop), 'tiles dropped;', len(tiles), 'left;', len(allexp), 'exposures;',
      'chunk sizes', [len(open(f'{HERE}/p3ab400/chunk-{i:02d}.txt').read().split()) for i in range(16)])
