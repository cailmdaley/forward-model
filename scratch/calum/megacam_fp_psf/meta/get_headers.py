"""Primary-header keywords (focus, mirror/dome/truss temperatures, wind, vents, guiding, seeing monitors) for every
v2.0.0 exposure, from CADC. Each request reads only the first 34,560 bytes of the raw file (HTTP Range), which hold
the primary header; the raven locator redirects to the storage site. Sequential, rate-limited, resumable: ids already in
the output are skipped. Authenticates with ~/.ssl/cadcproxy.pem (valid to 18 Dec 2026). Run on the login node
(compute nodes have no internet):
  nohup python3 meta/get_headers.py meta/cadc_headers.csv > /scratch/cmurray/fppsf/logs/get_headers.log 2>&1 &"""
import sys, os, ssl, time, csv, zipfile, urllib.request, numpy as np
KEYS = ['EXPNUM', 'MJD-OBS', 'EXPTIME', 'AIRMASS', 'TELALT', 'DOMEAZ', 'ROTANGLE', 'TELFOCUS', 'CALFOCUS', 'DEFOCUS',
        'WINDSCR', 'DOMELOUV', 'VENTMODE', 'DOMESHUT',
        'TESPMIRE', 'TESPMIRW', 'TESPMIRS', 'TEAPMCLW', 'TEAMIRCO', 'TEATRNGE', 'TEATRNGW', 'TESTSPHE',
        'TESTTRSH', 'TESTTRNM', 'TESTTREM', 'TESTTRWM', 'TESTTRSL', 'TESTTRSE',
        'TEALOWWS', 'TEATOPWS', 'TEA2INCH', 'TEA6FOOT', 'TEAWTHRT', 'TEMPERAT', 'WINDSPED', 'WINDDIR', 'RELHUMID', 'PRESSURE',
        'ISUSTDVX', 'ISUSTDVY', 'TCSSEHA', 'TCSSEDEC', 'TCSGEHA', 'TCSGEDEC', 'DETTEM',
        'DDSEEMED', 'WDSEEMED', 'WMSEEMED', 'SPOZPMED']
# names only, from the npz member, so the 11M-row star arrays are never loaded
with zipfile.ZipFile('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz') as z:
    names = np.lib.format.read_array(z.open('names.npy'))
out = sys.argv[1]; done = set()
if os.path.exists(out):
    with open(out) as f: done = {r['id'] for r in csv.DictReader(f)}
ctx = ssl.create_default_context(); ctx.load_cert_chain(os.path.expanduser('~/.ssl/cadcproxy.pem'))
opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
new = not os.path.exists(out) or not done
f = open(out, 'a', newline=''); w = csv.writer(f)
if new: w.writerow(['id', 'status'] + KEYS)
todo = [n for n in names if n not in done]; print(f'{len(names)} exposures, {len(done)} done, {len(todo)} to fetch', flush=True)
fails = 0
for i, n in enumerate(todo):
    url = f'https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/{n}o.fits.fz'
    rec = {}; status = 'ok'
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'Range': 'bytes=0-34559'})
            raw = opener.open(req, timeout=60).read().decode('ascii', 'replace'); break
        except Exception as e:
            raw = None; status = f'err:{type(e).__name__}:{getattr(e, "code", "")}'; time.sleep(5*(attempt + 1))
    if raw is not None:
        for k in range(0, len(raw), 80):
            card = raw[k:k + 80]
            if card.startswith('END') and card[3:].strip() == '': break
            key = card[:8].strip()
            if key in KEYS and card[8:10] == '= ':
                v = card[10:].split('/')[0].strip().strip("'").strip(); rec[key] = v
        if 'EXPNUM' not in rec: status = 'noheader'
    fails = fails + 1 if status != 'ok' else 0
    w.writerow([n, status] + [rec.get(k, '') for k in KEYS])
    if i % 50 == 0: f.flush(); print(i, n, status, flush=True)
    if fails >= 20: print('20 consecutive failures; stopping', flush=True); break
    time.sleep(0.3)
f.close(); print('finished', flush=True)
