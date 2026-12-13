"""Fetch the CCD rows and merged PsfEx files of the exposures that cover one point of a brick, into
brick_ccds.json (merged: bricks already there are kept). Runs in the intrinsic_alignments venv on nibi.

    python scripts/fetch_bricks.py dr10/south 0090p262 9.04 26.25
    python scripts/fetch_bricks.py dr9/north 1493p527 149.38 52.75

The DECaLS/DES bricks were fetched on 28 Nov with this recipe inline; it is committed here so the
north brick (29 Nov) and any later one come from the same code. An exposure is kept when the point
lies 30 pixels or more inside its CCD. The CCD table is the brick's own legacysurvey-<brick>-ccds.fits,
i.e. the CCDs the production run used.
"""
import json
import os
import subprocess
import sys

from astropy.table import Table
from astropy.wcs import WCS

B = '/project/6001537/cmurray/tractor_sims/bricks'
ROOT = 'https://portal.nersc.gov/cfs/cosmo/data/legacysurvey'


def get(url, out):
    if not os.path.exists(out) or os.path.getsize(out) < 1000:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(['curl', '-s', '--max-time', '300', '-o', out, url], check=True)


def main(release_region, brick, ra, dec):
    release = release_region.split('/')[0]
    f = f'{B}/ccds-{brick}.fits'
    get(f'{ROOT}/{release_region}/coadd/{brick[:3]}/{brick}/legacysurvey-{brick}-ccds.fits', f)
    rows = []
    for r in Table.read(f):
        w = WCS(naxis=2)
        w.wcs.crval = [r['crval1'], r['crval2']]
        w.wcs.crpix = [r['crpix1'], r['crpix2']]
        w.wcs.cd = [[r['cd1_1'], r['cd1_2']], [r['cd2_1'], r['cd2_2']]]
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        x, y = w.all_world2pix(ra, dec, 1)
        if not (30 < x < r['width'] - 30 and 30 < y < r['height'] - 30):
            continue
        fn = r['image_filename'].strip().replace('.fits.fz', '-psfex.fits')
        out = f'{B}/psfex/{fn}'
        get(f'{ROOT}/{release}/calib/psfex/{fn}', out)
        rows.append(dict(image_filename=r['image_filename'].strip(), camera=r['camera'].strip(),
                         ccdname=r['ccdname'].strip(), expnum=int(r['expnum']), filter=r['filter'].strip(),
                         fwhm_pix=float(r['fwhm']), sig1=float(r['sig1']), zpt=float(r['ccdzpt']),
                         x=float(x), y=float(y), psfex=out, ok=os.path.getsize(out) > 10000,
                         cd=[[float(r['cd1_1']), float(r['cd1_2'])], [float(r['cd2_1']), float(r['cd2_2'])]]))
    js = f'{B}/brick_ccds.json'
    summary = json.load(open(js)) if os.path.exists(js) else {}
    summary[brick] = rows
    json.dump(summary, open(js, 'w'), indent=1)
    print(brick, len(rows), {b: sum(q['filter'] == b for q in rows) for b in 'griz'},
          'psfex ok', sum(q['ok'] for q in rows), sorted({q['camera'] for q in rows}))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
