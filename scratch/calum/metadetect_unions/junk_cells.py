"""Show the cells of a tile that hold many near-line detections (|g| > 0.95 in noshear): the cell coadd, its mask,
and each epoch's contribution, to see what the linear features are.

Usage: python junk_cells.py RUNDIR TILE OUTDIR [--big]
"""
import sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
import build_cat as BC
import cellcoadd as cc


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rundir, tname, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    c, _ = BC.load(rundir, "gauss", [tname], veto=False); d = c["noshear"]
    big = "--big" in sys.argv          # cells richest in large detections (T/Tpsf > 5) instead of |g| > 0.95
    m = (d["T_ratio"] > 5) if big else (np.hypot(d["g1"], d["g2"]) > 0.95)
    ij, cnt = np.unique(np.stack([d["cell_i"][m], d["cell_j"][m]], 1), axis=0, return_counts=True)
    top = ij[np.argsort(-cnt)][:3]
    if "--cells" in sys.argv:          # explicit cells, "i,j;i,j;i,j"
        top = np.array([[int(v) for v in c.split(",")] for c in sys.argv[sys.argv.index("--cells") + 1].split(";")])
    tile = cc.Tile(tname); ccds, _ = cc.load_ccds(tile, Path(tempfile.mkdtemp())); boxes = cc.ccd_boxes(tile, ccds)
    rng = np.random.RandomState(1)
    fig, ax = plt.subplots(len(top), 5, figsize=(15, 3.2 * len(top)))
    for r, (i, j) in enumerate(top):
        cell = cc.make_cell(tile, ccds, boxes, int(i), int(j), rng)
        s = cell.sigma
        ax[r, 0].imshow(cell.image, origin="lower", cmap="gray_r", vmin=-3 * s, vmax=10 * s)
        sel = m & (d["cell_i"] == i) & (d["cell_j"] == j)
        ox, oy = tile.cell_origin(int(i), int(j))
        ax[r, 0].plot(d["tile_x"][sel] - ox, d["tile_y"][sel] - oy, "r+", ms=4)
        ax[r, 0].set_title(f"cell ({i},{j}) coadd, {len(cell.epochs)} ep; + = |g|>0.95", fontsize=8)
        ax[r, 1].imshow(cell.mfrac, origin="lower", vmin=0, vmax=1); ax[r, 1].set_title("mfrac", fontsize=8)
        # each epoch alone, through the same pipeline: rebuild with one CCD at a time
        for k, ep in enumerate(cell.epochs[:3]):
            keep = [n for n, cd in enumerate(ccds) if cd.e == ep[0] and cd.ccd == ep[1]]
            one = cc.make_cell(tile, [ccds[n] for n in keep], boxes[keep], int(i), int(j), rng)
            ax[r, 2 + k].imshow(one.image, origin="lower", cmap="gray_r", vmin=-3 * one.sigma, vmax=10 * one.sigma)
            ax[r, 2 + k].set_title(f"epoch {ep[0]} ccd {ep[1]}, masked {ep[3]:.2f}", fontsize=8)
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(out / f"junk_{tname}.png", dpi=110)
    print("cells", top.tolist(), "counts", sorted(cnt)[-3:])


if __name__ == "__main__":
    main()
