"""Figures for the image-patch tapestry: Piff against DES's model, the star-list repair, a cell coadd,
and the object-by-object match against DES with its coadd-seed null.

usage: python qa_figures.py TILE  -> data/TILE/qa/*.png
"""
import sys

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

tile = sys.argv[1]
D = f"data/{tile}"
BANDS = {"r": "#257de0", "i": "#f47230", "z": "#00b894"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})

# 1. our Piff model minus DES's at DES's stars, per CCD epoch
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for k, (b, c) in enumerate(BANDS.items()):
    q = pd.read_parquet(f"{D}/qa/{tile}_{b}_piff_vs_des.parquet")
    per = q.groupby(["expnum", "ccdnum"]).agg(dT=("dT", "median"), dg1=("dg1", "mean"), dg2=("dg2", "mean"))
    for j, (col, lab, sc) in enumerate([("dT", "T / T$_{DES}$ − 1  (%)", 100),
                                        ("dg1", "g$_1$ − g$_{1,DES}$  (×10$^{-3}$)", 1e3),
                                        ("dg2", "g$_2$ − g$_{2,DES}$  (×10$^{-3}$)", 1e3)]):
        v = per[col].values * sc
        y = k + np.random.default_rng(k).uniform(-0.25, 0.25, len(v))
        ax[j].scatter(v, y, s=9, color=c, alpha=0.6, lw=0)
        ax[j].plot([np.median(v)] * 2, [k - 0.35, k + 0.35], color="#191919", lw=2)
        ax[j].set_xlabel(lab)
for a in ax:
    a.axvline(0, color="#999999", lw=1, zorder=0)
    a.set_yticks(range(3), [f"{b}  ({len(pd.read_parquet(f'{D}/qa/{tile}_{b}_piff_vs_des.parquet').groupby(['expnum','ccdnum']))} CCDs)" for b in BANDS])
    a.set_ylim(-0.6, 2.6)
ax[0].set_xlim(-4, 4)
for a in ax[1:]:
    a.set_xlim(-12, 12)
    a.set_yticklabels([])
fig.suptitle("Our Piff models drawn at DES's PSF stars, against DES's own model there (one dot per CCD epoch; bar = median)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{D}/qa/piff_vs_des.png", dpi=130)

# 2. stars per CCD: DES's own public list against the union over exposures (r)
cols = ["EXPNUM", "CCDNUM", "BAND"]
t = pd.concat([ds.dataset(f"des_public/region/piff_{n}.parquet").to_table(columns=cols).to_pandas().assign(s=n)
               for n in ("train", "reserve")])
t["BAND"] = t.BAND.astype(str).str.strip()
info = yaml.safe_load(open(f"{D}/info/{tile}_r_info.yaml"))
rows = []
for s in info["src_info"]:
    if not s.get("piff_info"):
        continue
    o = t[(t.EXPNUM == s["expnum"]) & (t.CCDNUM == s["ccdnum"]) & (t.BAND == "r")]
    rows.append((len(o), (o.s == "train").any(), s["piff_info"]["nstar"]))
r = pd.DataFrame(rows, columns=["own", "has_train", "fit"])
fig, ax = plt.subplots(figsize=(5.2, 4))
for ht, c, lab in [(True, "#257de0", "train list present"), (False, "#f47230", "train list missing (reserve only)")]:
    rr = r[r.has_train == ht]
    ax.scatter(rr.own, rr.fit, s=14, color=c, lw=0, label=f"{lab}: {len(rr)}")
ax.axvline(30 / 0.8, color="#999999", lw=1, ls=":")
ax.axhline(30, color="#999999", lw=1, ls=":")
ax.text(31, 4, "v15 min_nstar 30", color="#666666", fontsize=8)
ax.plot([0, 140], [0, 112], color="#999999", lw=1)
ax.text(100, 70, "own list, 80% fitted", color="#666666", fontsize=8, rotation=33)
ax.set_xlabel("DES PSF stars listed for this CCD epoch")
ax.set_ylabel("stars in our fit (union, 80% of them)")
ax.set_xlim(0, 140)
ax.set_ylim(0, 120)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title(f"r band, {tile}: {(r.fit >= 30).sum()} of {len(r)} CCD epochs clear the cut, "
             f"{(r.own >= 37.5).sum()} did", fontsize=10)
fig.tight_layout()
fig.savefig(f"{D}/qa/star_lists.png", dpi=130)

# 3. one r-band cell coadd and its PSF, from the 200-slice test (the 20-slice file if not yet there)
import glob  # noqa: E402

import meds  # noqa: E402

mf = sorted(glob.glob(f"{D}/pizza-*/{tile}_r_meds-pizza-slices.fits.fz") +
            glob.glob(f"{D}/pztest/{tile}_r_meds-pizza-slices.fits.fz"))[0]
m = meds.MEDS(mf)
nc = m["ncutout"]
i = int(np.flatnonzero(nc > 0)[len(np.flatnonzero(nc > 0)) // 2])
im, p, bm = m.get_cutout(i, 0), m.get_psf(i, 0), m.get_cutout(i, 0, type="bmask")
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.8), gridspec_kw={"width_ratios": [1, 1]})
v = np.percentile(im, [5, 99.5])
ax[0].imshow(np.arcsinh(im / 5), origin="lower", cmap="gray_r", vmin=np.arcsinh(v[0] / 5), vmax=np.arcsinh(v[1] / 5))
ax[0].add_patch(plt.Rectangle((49.5, 49.5), 100, 100, fill=False, ec="#f47230", lw=1.2))
ax[0].set_title(f"r cell coadd, slice {i}: {m['nepoch'][i]} epochs\n(orange: the 100-px cell; the rest is buffer)", fontsize=9)
ax[1].imshow(np.log10(np.clip(p / p.max(), 1e-4, None)), origin="lower", cmap="gray_r")
ax[1].set_title("its coadded Piff PSF (log)", fontsize=9)
for a in ax:
    a.set_axis_off()
fig.tight_layout()
fig.savefig(f"{D}/qa/cell_coadd.png", dpi=130)

# 4. match to DES on the test slices: our shapes against DES's, and the scatter of the
#    difference against our own run-to-run scatter (a second coadd seed, so new noise images)
A = pd.read_parquet(f"{D}/pizza-4000-4200-nomaskpiff/match_des.parquet")
B = pd.read_parquet(f"{D}/pizza-4000-4200-s20261205/match_des.parquet")
ok = (A.matched & B.matched).values
A, B = A[ok], B[ok]
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
for j, c in ((1, "#257de0"), (2, "#f47230")):
    ax[0].scatter(A[f"des_gauss_g_{j}"], A[f"gauss_g_{j}"], s=8, lw=0, alpha=0.6, color=c, label=f"g$_{j}$")
ax[0].plot([-1, 1], [-1, 1], color="#999999", lw=1, zorder=0)
ax[0].set(xlim=(-0.8, 0.8), ylim=(-0.8, 0.8), xlabel="DES  g", ylabel="ours  g", aspect="equal")
ax[0].legend(frameon=False, loc="upper left")
edges = [10, 20, 40, 1e4]
s2n = A.des_gauss_s2n.values
mid, des_sd, null_sd = [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (s2n >= lo) & (s2n < hi)
    d = lambda X, Y: np.r_[X.gauss_g_1.values[k] - Y[0][k], X.gauss_g_2.values[k] - Y[1][k]].std()
    des_sd.append(d(A, (A.des_gauss_g_1.values, A.des_gauss_g_2.values)))
    null_sd.append(d(A, (B.gauss_g_1.values, B.gauss_g_2.values)))
    mid.append(np.median(s2n[k]))
ax[1].plot(mid, des_sd, "o-", color="#191919", ms=8, lw=2, label="ours − DES")
ax[1].plot(mid, null_sd, "s--", color="#00b894", ms=8, lw=2, label="ours, seed A − seed B")
ax[1].set(xscale="log", yscale="log", xlabel="DES gauss S/N (bin median)", ylabel="std of Δg")
ax[1].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([10, 20, 50, 100]))
ax[1].yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.05, 0.1, 0.2]))
for a_ in (ax[1].xaxis, ax[1].yaxis):
    a_.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1].legend(frameon=False)
for name, col, ref, c in (("S/N", "gauss_s2n", "des_gauss_s2n", "#191919"), ("T", "pgauss_T", "des_pgauss_T", "#7d4cdb"),
                          ("flux i", "pgauss_band_flux_i", "des_pgauss_band_flux_i_nodered", "#f47230")):
    r = (A[col] / A[ref]).values
    ax[2].hist(np.clip(r, 0.5, 1.5), bins=np.linspace(0.5, 1.5, 51), histtype="step", lw=2, color=c,
               label=f"{name}: median {np.median(r):.3f}")
ax[2].axvline(1, color="#999999", lw=1, zorder=0)
ax[2].set(xlabel="ours / DES  (clipped to 0.5–1.5)", ylabel="objects")
ax[2].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(f"{D}/qa/match_des.png", dpi=130)

# 5. the tile gate: ours against DES beside ours against our own second coadd seed (the null)
import json  # noqa: E402
G = json.load(open(f"{D}/gate/gate.json"))
N = json.load(open(f"{D}/gate/null-s20261205.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
labels = ["reference → ours", "ours → reference", "counts, ours / ref."]
vals = lambda r: [100 * r["frac_des_matched"], 100 * r["frac_ours_matched"], 100 * r["count_ratio"]]
xx = np.arange(3)
for off, r, c, lab in ((-0.18, G, "#191919", "reference: DES public"), (0.18, N, "#00b894", "reference: ours, second seed")):
    b = ax[0].bar(xx + off, vals(r), 0.34, color=c, label=lab)
    ax[0].bar_label(b, fmt="%.1f", fontsize=8.5, padding=2)
ax[0].set_xticks(xx, labels)
ax[0].set(ylim=(70, 112), ylabel="%")
ax[0].axhline(98, color="#e24d8b", lw=1, ls=":")
ax[0].text(-0.45, 98.8, "original 98% gate", color="#e24d8b", fontsize=8, ha="left")
ax[0].legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
for f_, c, lab in (("gate", "#191919", "ours / DES"), ("null-s20261205", "#00b894", "ours / ours, second seed")):
    p = pd.read_parquet(f"{D}/gate/{f_}_matched.parquet")
    rr = (p.gauss_s2n / p.des_gauss_s2n).values
    ax[1].hist(np.clip(rr, 0.5, 1.5), bins=np.linspace(0.5, 1.5, 61), histtype="step", lw=2, color=c,
               label=f"{lab}: median {np.median(rr):.3f}")
ax[1].axvline(1, color="#999999", lw=1, zorder=0)
ax[1].set(xlabel="gauss S/N ratio on matched pairs (clipped to 0.5–1.5)", ylabel="pairs")
ax[1].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig(f"{D}/qa/gate.png", dpi=130)

# 6. depth: each band's S/N ratio against that band's epoch difference per slice (epoch_depth.py)
E = json.load(open(f"{D}/gate/epoch_depth.json"))["snr_vs_band_epochs"]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for b, c in BANDS.items():
    by = E[b]["by_dn"]
    dn = np.array(sorted(int(k) for k in by))
    ax[0].plot(dn, [by[str(k)]["median_snr_ratio"] for k in dn], "o-", color=c, lw=1.6,
               label=f"{b}: equal-epoch fit {E[b]['snr_ratio_at_equal_epochs']:.3f}, slope {E[b]['slope']:.2f}")
    ax[0].plot(dn, [by[str(k)]["pred"] for k in dn], ":", color=c, lw=1.2)
    ax[1].bar(["fewer", "same", "more"].index("fewer") + list(BANDS).index(b) * 0.27 - 0.27,
              100 * E[b]["frac_fewer_epochs"], 0.25, color=c, label=b)
    ax[1].bar(2 + list(BANDS).index(b) * 0.27 - 0.27, 100 * E[b]["frac_more_epochs"], 0.25, color=c)
ax[0].axhline(1, color="#999999", lw=1, zorder=0)
ax[0].set(xlabel="epochs in the slice, ours − DES (that band)", ylabel="median pgauss S/N, ours / DES")
ax[0].legend(frameon=False, fontsize=8, loc="upper left", title="dotted: √(n_ours / n_DES)", title_fontsize=8)
ax[1].set_xticks([0, 2], ["slices with fewer epochs than DES", "with more"])
ax[1].set(ylabel="% of matched pairs (DES band S/N > 10)")
ax[1].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(f"{D}/qa/depth.png", dpi=130)
print("written", f"{D}/qa/")
