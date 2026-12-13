"""Random subsample of LSx blue (and red) galaxies in the three z bins, with the columns that set
where Tractor measures a shape: SHAPE_R, SERSIC, TYPE, PSFSIZE_R, magnitudes, snr_r, res, structure.
Used to place the image-simulation grid on the real joint distribution."""
import numpy as np, pyarrow.parquet as pq, pandas as pd
L11 = "/scratch/cmurray/ia_l11"
cat = pq.read_table(f"{L11}/shape_catalogue.parquet", columns=["targetid","ra","dec","z_est","z_bin","TYPE","SERSIC",
      "SHAPE_R","SHAPE_E1","SHAPE_E2","PSFSIZE_R","mag_g","mag_r","mag_z","in_shape","has_tractor"]).to_pandas()
L = pq.read_table(f"{L11}/samples/labels.parquet", columns=["targetid","structure","res","snr_r","has_shape","logM"]).to_pandas()
col = pq.read_table(f"{L11}/meas/colour_tilt.parquet", columns=["colour_tilt"]).column(0).to_pandas().astype(str).to_numpy()
assert (L.targetid.to_numpy() == cat.targetid.to_numpy()).all()
for c in ["structure","res","snr_r","has_shape","logM"]: cat[c] = L[c].to_numpy()
cat["colour_tilt"] = col
cat["structure"] = cat.structure.astype(str); cat["TYPE"] = cat.TYPE.astype(str)
ok = np.isin(cat.z_bin.to_numpy(), (0,1,2)) & cat.has_tractor.to_numpy(bool)
print("rows in z bins with tractor:", ok.sum())
rng = np.random.default_rng(1)
out = []
for zb in (0,1,2):
    for cc in ("blue","red"):
        idx = np.flatnonzero(ok & (cat.z_bin.to_numpy()==zb) & (col==cc))
        print(zb, cc, len(idx), "has_shape", cat.has_shape.to_numpy(bool)[idx].sum(),
              "types", cat.TYPE.iloc[idx].value_counts().to_dict())
        out.append(cat.iloc[rng.choice(idx, min(400_000, len(idx)), replace=False)])
pd.concat(out).to_parquet("/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet", index=False)
