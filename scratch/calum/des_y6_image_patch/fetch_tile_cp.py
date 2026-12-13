"""Fetch the DECam Community Pipeline (CP) single-epoch products overlapping one DES tile.

DES's own Final Cut reductions are not public; the CP reductions of the same
DES wide exposures (proposal 2012B-0001) are, on the NOIRLab Astro Data Archive.
Resumable: files already present with the right md5 are skipped.

usage: python fetch_tile_cp.py TILENAME OUTDIR [--bands r,i,z] [--list-only] [--subset-from inputs_vs_des.json]
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitsio
import requests

API = "https://astroarchive.noirlab.edu/api"
TILE_HALF = 0.5 * 0.7306  # DES tiles are 10000 x 10000 pixels of 0.263"
DECAM_RADIUS = 1.1  # deg, generous radius of the focal plane


def tile_center(tilename):
    m = re.match(r"DES(\d{2})(\d{2})([+-])(\d{2})(\d{2})", tilename)
    hh, mm, sgn, dd, dm = m.groups()
    ra = 15.0 * (int(hh) + int(mm) / 60.0)
    dec = (int(dd) + int(dm) / 60.0) * (1 if sgn == "+" else -1)
    return ra, dec


def query(ra, dec, band, prod_type):
    r = DECAM_RADIUS + TILE_HALF * math.sqrt(2)
    dra = r / math.cos(math.radians(dec))
    body = {
        "outfields": ["md5sum", "archive_filename", "original_filename", "url", "filesize",
                      "ifilter", "exposure", "ra_center", "dec_center", "caldat",
                      "prod_type", "proc_type", "obs_type", "release_date"],
        "search": [["instrument", "decam"], ["proposal", "2012B-0001"],
                   ["proc_type", "instcal"], ["prod_type", prod_type],
                   ["obs_type", "object"],
                   ["ifilter", band, "startswith"],
                   ["ra_center", ra - dra, ra + dra], ["dec_center", dec - r, dec + r]],
    }
    resp = requests.post(f"{API}/adv_search/find/?rectype=file&limit=5000", json=body, timeout=300)
    resp.raise_for_status()
    rows = resp.json()[1:]
    out = []
    for row in rows:
        ddec = row["dec_center"] - dec
        dra_ = (row["ra_center"] - ra) * math.cos(math.radians(dec))
        if math.hypot(dra_, ddec) < r:
            out.append(row)
    return out


def expnum_of(row):
    m = re.search(r"(\d{6,8})\.fits", row["original_filename"])
    return int(m.group(1)) if m else None


def version_rank(row):
    """Prefer the Legacy Surveys reprocessing (newest CP, Gaia astrometry), then the newest CP run."""
    v = re.search(r"_o\w{2}_\w_(\w+)\.fits", row["archive_filename"]).group(1)
    m = re.fullmatch(r"(ls|v)(\d+)", v)
    if not m:
        return (0, 0, v)
    return (2 if m.group(1) == "ls" else 1, int(m.group(2)), v)


def obs_stamp(row):
    """c4d_YYMMDD_HHMMSS: the observation time, shared by every CP version of one exposure."""
    name = row["archive_filename"].split("/")[-1]
    m = re.match(r"(c4d_\d{6}_\d{6})_", name)
    return m.group(1) if m else name  # old-style tuNNNNNNN files: no shared stamp


def fill_expnum(manifest):
    """Reprocessed versions name the CP file, not the raw one, as original_filename; take the
    exposure number from a sibling version of the same observation."""
    known = {}
    for r in manifest:
        if r["expnum"] is not None:
            known.setdefault(obs_stamp(r), set()).add(r["expnum"])
    for r in manifest:
        if r["expnum"] is None and len(known.get(obs_stamp(r), ())) == 1:
            r["expnum"] = next(iter(known[obs_stamp(r)]))


def select_wide(manifest):
    """One CP version per DES wide (90 s) exposure, with its matching weight and mask."""
    wide = [r for r in manifest if abs(r["exposure"] - 90) < 1]
    by_stem = {}
    for r in wide:
        stem = re.sub(r"_o\w{2}_", "_oo?_", r["archive_filename"].split("/")[-1])
        by_stem.setdefault(stem, {})[r["prod_type"]] = r
    best = {}
    for stem, prods in by_stem.items():
        if set(prods) != {"image", "wtmap", "dqmask"}:
            continue
        im = prods["image"]
        key = (im["band"], im["expnum"] if im["expnum"] is not None else obs_stamp(im))
        if key not in best or version_rank(prods["image"]) > version_rank(best[key]["image"]):
            best[key] = prods
    return [p[t] for p in best.values() for t in ("image", "wtmap", "dqmask")]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def reads_whole(path):
    """True if every HDU's data decompresses: a truncated .fz fails here."""
    try:
        with fitsio.FITS(path) as f:
            for hdu in f:
                hdu.read()
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def download(row, outdir, accepted=(), tries=4):
    """Fetch one file; a truncated or corrupt transfer is retried, then raised."""
    fn = os.path.join(outdir, os.path.basename(row["archive_filename"]))
    if os.path.exists(fn) and os.path.getsize(fn) == row["filesize"] and md5(fn) == row["md5sum"]:
        return fn, 0.0, True
    if os.path.basename(fn) in accepted and os.path.exists(fn) and os.path.getsize(fn) == row["filesize"]:
        return fn, 0.0, True
    tmp = fn + ".part"
    for attempt in range(1, tries + 1):
        t0 = time.time()
        try:
            with requests.get(row["url"], stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            if md5(tmp) == row["md5sum"]:
                os.replace(tmp, fn)
                return fn, time.time() - t0, False
            err = "md5 mismatch"
            # The archive's catalogued md5 is wrong for some files (c4d_171208_031851_ood_g_ls9: four
            # identical transfers of exactly the catalogued size, every HDU decompresses). Accept a
            # file of exactly the catalogued size whose every HDU reads, and say so in failed.json.
            if os.path.getsize(tmp) == row["filesize"] and reads_whole(tmp):
                os.replace(tmp, fn)
                return fn, time.time() - t0, "md5_mismatch_accepted"
        except requests.RequestException as e:
            err = repr(e)
        print(f"  retry {attempt}/{tries} {os.path.basename(fn)}: {err}", flush=True)
        time.sleep(10 * attempt)
    raise RuntimeError(f"{err} for {fn} after {tries} tries")


def get_hdus(url, idx, path, tries=4):
    """The archive's retrieve endpoint returns a FITS file holding only the listed HDUs (it ignores Range)."""
    tmp = path + ".part"
    for attempt in range(1, tries + 1):
        try:
            with requests.get(f"{url}?hdus={','.join(map(str, idx))}", stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            if reads_whole(tmp):
                os.replace(tmp, path)
                return os.path.getsize(path)
            err = "does not read whole"
        except requests.RequestException as e:
            err = repr(e)
        print(f"  retry {attempt}/{tries} {os.path.basename(path)}: {err}", flush=True)
        time.sleep(10 * attempt)
    raise RuntimeError(f"{err} for {path} after {tries} tries")


def ccdnums(path):
    with fitsio.FITS(path) as f:
        return [int(f[i].read_header()["CCDNUM"]) for i in range(1, len(f))]


def hdu_index(ccd, has_ccd2):
    """CP files list CCDs in CCDNUM order and never hold CCD 61; some also lack CCD 2."""
    return ccd - (ccd > 61) - (0 if has_ccd2 or ccd < 2 else 1)


def fetch_exposure_subset(prods, des_ccds, outdir):
    """Fetch, from one exposure's image, weight and mask, only the CCDs DES used on this tile.
    A probe of HDUs 0 and 2 of the image gives the exposure number and whether the file holds CCD 2."""
    im = prods["image"]
    probe = os.path.join(outdir, "probe_" + os.path.basename(im["archive_filename"]))
    nbytes = get_hdus(im["url"], [0, 2], probe)
    with fitsio.FITS(probe) as f:
        expnum = int(f[0].read_header()["EXPNUM"])
        has2 = int(f[1].read_header()["CCDNUM"]) == 2
    os.remove(probe)
    want = sorted(des_ccds.get((im["band"], expnum), ()))
    if not want:
        return expnum, [], nbytes
    idx = [0] + [hdu_index(c, has2) for c in want]
    for prod in ("image", "wtmap", "dqmask"):
        row = prods[prod]
        fn = os.path.join(outdir, os.path.basename(row["archive_filename"]))
        if not (os.path.exists(fn) and ccdnums(fn) == want):
            nbytes += get_hdus(row["url"], idx, fn)
            got = ccdnums(fn)
            if got != want:
                raise RuntimeError(f"{fn}: asked for CCDs {want} as HDUs {idx[1:]}, got {got}")
    return expnum, want, nbytes


def fetch_subsets(chosen, inputs_json, outdir, streams):
    des = json.load(open(inputs_json))["des_inputs"]
    des_ccds = {}
    for r in des:
        des_ccds.setdefault((r["BAND"], int(r["EXPNUM"])), set()).add(int(r["CCDNUM"]))
    groups = {}
    for r in chosen:
        stem = re.sub(r"_o\w{2}_", "_oo?_", os.path.basename(r["archive_filename"]))
        groups.setdefault(stem, {})[r["prod_type"]] = r
    t0, total, failed, ledger = time.time(), 0, [], []
    todo = list(groups)
    # 6 Dec: an archive outage ("Connection refused" for ~1 h) failed 22 of 98 exposures of DES0227-0458 inside
    # get_hdus's ~100 s of retries. Failed exposures get further passes, five minutes apart.
    for npass in range(1, 5):
        if npass > 1:
            print(f"pass {npass}: retrying {len(todo)} exposures after 5 min", flush=True)
            time.sleep(300)
        failed = []
        with ThreadPoolExecutor(streams) as pool:
            futs = {pool.submit(fetch_exposure_subset, groups[stem], des_ccds, outdir): stem for stem in todo}
            for i, fut in enumerate(as_completed(futs)):
                stem = futs[fut]
                try:
                    expnum, ccds, nb = fut.result()
                except RuntimeError as e:
                    failed.append(stem)
                    print(f"[{i + 1}/{len(futs)}] FAILED {e}", flush=True)
                    continue
                total += nb
                ledger.append(dict(stem=stem, expnum=expnum, ccds=ccds, bytes=nb))
                print(f"[{i + 1}/{len(futs)}] {stem} {expnum} {len(ccds)} CCDs {nb / 1e6:.0f} MB", flush=True)
        todo = failed
        if not todo:
            break
    with open(os.path.join(outdir, "fetch_subset.json"), "w") as f:
        json.dump(dict(failed=failed, exposures=ledger, bytes=total, minutes=(time.time() - t0) / 60), f, indent=1)
    print(f"subsets: {total / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min, "
          f"{sum(1 for e in ledger if e['ccds'])} exposures used, {len(failed)} failed", flush=True)
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tilename")
    ap.add_argument("outdir")
    ap.add_argument("--bands", default="r,i,z")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--streams", type=int, default=6, help="parallel downloads")
    ap.add_argument("--subset-from", help="inputs_vs_des.json: fetch only the CCDs DES used on the tile")
    a = ap.parse_args()

    ra, dec = tile_center(a.tilename)
    os.makedirs(a.outdir, exist_ok=True)
    manifest = []
    for band in a.bands.split(","):
        for prod in ["image", "wtmap", "dqmask"]:
            rows = query(ra, dec, band, prod)
            for row in rows:
                row["band"] = band
                row["expnum"] = expnum_of(row)
            manifest += rows
            print(f"{band} {prod}: {len(rows)} files, "
                  f"{sum(r['filesize'] for r in rows) / 1e9:.1f} GB", flush=True)

    # one call fetches some bands; keep the other bands' rows that earlier calls wrote
    bands = set(a.bands.split(","))

    def merged(name, rows):
        path = os.path.join(a.outdir, name)
        old = json.load(open(path)) if os.path.exists(path) else []
        old = old["files"] if isinstance(old, dict) else old
        return [r for r in old if r["band"] not in bands] + rows

    allfiles = merged("manifest.json", manifest)  # read before the write below truncates it
    with open(os.path.join(a.outdir, "manifest.json"), "w") as f:
        json.dump({"tile": a.tilename, "ra": ra, "dec": dec, "files": allfiles}, f, indent=1)
    print(f"total {len(manifest)} files, {sum(r['filesize'] for r in manifest) / 1e9:.1f} GB", flush=True)
    fill_expnum(manifest)
    chosen = select_wide(manifest)
    allchosen = merged("selected.json", chosen)
    with open(os.path.join(a.outdir, "selected.json"), "w") as f:
        json.dump(allchosen, f, indent=1)
    nexp = {(r["band"], r["expnum"]) for r in chosen}
    print(f"selected {len(nexp)} wide exposures, {len(chosen)} files, "
          f"{sum(r['filesize'] for r in chosen) / 1e9:.1f} GB", flush=True)
    if a.list_only:
        return
    if a.subset_from:
        return 1 if fetch_subsets(allchosen, a.subset_from, a.outdir, a.streams) else 0

    fpath = os.path.join(a.outdir, "failed.json")
    prev = json.load(open(fpath)) if os.path.exists(fpath) else {}
    prev = prev if isinstance(prev, dict) else {"failed": prev}
    accepted = set(prev.get("md5_mismatch_accepted", []))
    t_all = time.time()
    nbytes = 0
    failed = []
    # the archive serves about 1 MB/s per stream, so fetch several at once
    with ThreadPoolExecutor(a.streams) as pool:
        futs = {pool.submit(download, row, a.outdir, accepted): row for row in chosen}
        for i, fut in enumerate(as_completed(futs)):
            row = futs[fut]
            name = os.path.basename(row["archive_filename"])
            try:
                fn, dt, how = fut.result()
            except RuntimeError as e:  # truncated or corrupt after every try: record, carry on
                failed.append(name)
                print(f"[{i + 1}/{len(chosen)}] FAILED {e}", flush=True)
                continue
            if how == "md5_mismatch_accepted":
                accepted.add(name)
                print(f"[{i + 1}/{len(chosen)}] {name}: md5 never matches the archive's, but the size "
                      f"does and every HDU reads; accepted", flush=True)
            if how is not True:
                nbytes += row["filesize"]
                print(f"[{i + 1}/{len(chosen)}] {name} "
                      f"{row['filesize'] / 1e6:.0f} MB {row['filesize'] / 1e6 / max(dt, 1e-3):.1f} MB/s", flush=True)
    dt = time.time() - t_all
    others = [f for f in prev.get("failed", []) if not any(f"_{b}_" in f for b in bands)]
    with open(fpath, "w") as f:
        json.dump({"failed": others + sorted(failed), "md5_mismatch_accepted": sorted(accepted)}, f, indent=1)
    if failed:
        print(f"{len(failed)} files failed: {failed}", flush=True)
    print(f"downloaded {nbytes / 1e9:.1f} GB in {dt / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
