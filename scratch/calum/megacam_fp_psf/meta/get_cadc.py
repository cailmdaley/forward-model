"""Per-exposure CFHT metadata (MJD start, exposure time, elevation, ambient temperature, humidity, filter)
for every exposure in the v2.0.0 star file, from CADC's public CAOM TAP service. Batches of 400 ids.
  python meta/get_cadc.py meta/cadc_meta.csv"""
import sys, io, time, urllib.request, urllib.parse, numpy as np, csv
names = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')['names']
out = open(sys.argv[1], 'w'); first = True
for i in range(0, len(names), 400):
    ids = ",".join(f"'{n}'" for n in names[i:i+400])
    q = ("SELECT o.observationID, p.time_bounds_lower, p.time_exposure, o.environment_elevation, "
         "o.environment_ambientTemp, o.environment_humidity, p.energy_bandpassName "
         "FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID "
         f"WHERE o.collection='CFHT' AND p.productID LIKE '%p' AND o.observationID IN ({ids})")
    data = urllib.parse.urlencode({'LANG': 'ADQL', 'FORMAT': 'csv', 'QUERY': q}).encode()
    txt = urllib.request.urlopen('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync', data, timeout=300).read().decode()
    lines = txt.splitlines()
    out.write("\n".join(lines if first else lines[1:]) + "\n"); first = False
    print(i, len(lines) - 1, flush=True); time.sleep(1)
