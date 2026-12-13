"""Do the edge-CCD stripes point along or across their CCD's PSF? For cells of a tile that use the suspect
exposure-CCD and for control cells that do not, rebuild the cell coadd PSF (cellcoadd.make_cell) and measure its HSM
ellipticity, and that of the suspect CCD's warped PSF alone, in the cell pixel frame (the frame of metadetect's g).
Usage: stripe_psf.py RUNDIR TILE EXP CCD [NCELLS]"""
import sys, json
from pathlib import Path
HERE = Path("/scratch/cmurray/mdet/wt/research/metadetect")
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np, galsim, tempfile, os
from astropy.io import fits
import cellcoadd as cc

rundir, tname, E, C = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
ncell = int(sys.argv[5]) if len(sys.argv) > 5 else 40
f = fits.open(f"{rundir}/mdet_{tname}.fits")
ep = f["EPOCHS"].data
s = (ep["exp"] == E) & (ep["ccd"] == C)
incells = sorted(set(zip(ep["i"][s].tolist(), ep["j"][s].tolist())))
allc = sorted(set(zip(ep["i"].tolist(), ep["j"].tolist())))
outc = [c for c in allc if c not in set(incells)]
rng = np.random.default_rng(3)
pick_in = [incells[k] for k in rng.choice(len(incells), min(ncell, len(incells)), replace=False)]
pick_out = [outc[k] for k in rng.choice(len(outc), ncell, replace=False)]

tile = cc.Tile(tname)
tmp = Path(os.environ.get("SLURM_TMPDIR", tempfile.mkdtemp()))
ccds, missing = cc.load_ccds(tile, tmp)
boxes = cc.ccd_boxes(tile, ccds)
ksus = [k for k, c in enumerate(ccds) if int(c.e) == E and c.ccd == C]
print(f"{tname}: {len(ccds)} CCDs, suspect index {ksus}, {len(incells)} cells use it", flush=True)


def hsm(p):
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(p / p.sum(), scale=1.0), strict=False)
    return m.observed_shape.e1, m.observed_shape.e2, m.moments_sigma


def sus_psf(i, j):
    """The suspect CCD's PSFEx at the cell centre, warped into the cell frame exactly as make_cell does."""
    c = ccds[ksus[0]]
    ox, oy = tile.cell_origin(i, j)
    A, b, _ = cc.affine(tile, c, ox, oy)
    xc, yc = A @ np.array([cc.CELL / 2 - 0.5, cc.CELL / 2 - 0.5]) + b
    p = cc.eval_psfex(c.psf_basis, c.psf_info, xc + 1.0, yc + 1.0)
    h = cc.PSF_SIZE // 2
    pc, pr = np.meshgrid(np.arange(cc.PSF_SIZE) - h, np.arange(cc.PSF_SIZE) - h)
    pp = np.pad(p, cc.LANCZOS_A + 1)
    wp = cc.warp(pp, A[0, 0] * pc + A[0, 1] * pr + h + cc.LANCZOS_A + 1, A[1, 0] * pc + A[1, 1] * pr + h + cc.LANCZOS_A + 1)
    return wp / wp.sum()


rows = []
for lab, cells in (("in", pick_in), ("out", pick_out)):
    for (i, j) in cells:
        cell = cc.make_cell(tile, ccds, boxes, i, j, np.random.RandomState(1))
        if cell is None:
            continue
        e1, e2, sg = hsm(cell.psf)
        r = dict(lab=lab, i=i, j=j, ne=len(cell.epochs), e1=e1, e2=e2, sigma=sg,
                 w_sus=sum(w for (e, cd, w, _, _) in cell.epochs if int(e) == E and cd == C))
        if lab == "in":
            r["sus_e1"], r["sus_e2"], r["sus_sigma"] = hsm(sus_psf(i, j))
        rows.append(r)
for lab in ("in", "out"):
    R = [r for r in rows if r["lab"] == lab]
    a = lambda k: np.array([r[k] for r in R])
    line = f"{tname} {lab}: {len(R)} cells, coadd PSF e = ({a('e1').mean():+.3f}, {a('e2').mean():+.3f}) sd ({a('e1').std():.3f}, {a('e2').std():.3f}), sigma {a('sigma').mean():.2f} px"
    if lab == "in":
        line += f"; suspect CCD alone e = ({a('sus_e1').mean():+.3f}, {a('sus_e2').mean():+.3f}), sigma {a('sus_sigma').mean():.2f} px; its weight {a('w_sus').mean():.2f}"
    print(line, flush=True)
out = Path("/scratch/cmurray/mdet/runs/check/resid") / f"stripe_psf_{tname}.json"
out.write_text(json.dumps(rows))
print("wrote", out)
