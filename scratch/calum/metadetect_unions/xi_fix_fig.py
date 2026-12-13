"""Per-tile small-scale ξ+ (0.5–4′) of metadetect before (prod2) and after (prod3) the saturation fix, against v2's on
the same tile. Usage: xi_fix_fig.py PROD2/xi_tiles.json PROD3/xi_tiles.json OUT.png"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ld = lambda p: {r["tile"]: r for r in json.load(open(p)) if r.get("md_xip") == r.get("md_xip") and "md_xip" in r}
a, b = ld(sys.argv[1]), ld(sys.argv[2])
ts = sorted(set(a) & set(b))
v2 = np.array([b[t]["v2_xip"] for t in ts]) * 1e4
x2 = np.array([a[t]["md_xip"] for t in ts]) * 1e4
x3 = np.array([b[t]["md_xip"] for t in ts]) * 1e4
err = np.array([np.hypot(b[t]["md_err"], b[t]["v2_err"]) for t in ts]) * 1e4
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
lim = (-6, 30)
ax[0].scatter(v2, x2, s=9, c="#9aa3ad", label="prod2: gauss + ghost veto")
ax[0].scatter(v2, x3, s=9, c="#2a78d6", label="prod3: + saturation at 32,760")
ax[0].plot(lim, lim, color="0.5", lw=0.8)
ax[0].set_xlim(-6, 8); ax[0].set_ylim(*lim)
ax[0].set_xlabel("v2 ξ₊(0.5–4′) × 10⁴, per tile"); ax[0].set_ylabel("metadetect ξ₊(0.5–4′) × 10⁴")
ax[0].legend(frameon=False, loc="upper left")
for t, xv, y3 in zip(ts, v2, x3):
    if y3 > 5: ax[0].annotate(t, (xv, y3), fontsize=7, xytext=(4, 0), textcoords="offset points")
bins = np.linspace(-6, 8, 57)
ax[1].hist(np.clip((x2 - v2) / err, -6, 8), bins, color="#9aa3ad", alpha=.8, label="prod2")
ax[1].hist(np.clip((x3 - v2) / err, -6, 8), bins, histtype="step", lw=1.6, color="#2a78d6", label="prod3")
g = np.linspace(-6, 8, 200); ax[1].plot(g, len(ts) * (bins[1] - bins[0]) * np.exp(-g**2 / 2) / np.sqrt(2 * np.pi), color="0.4", lw=0.8, label="N(0,1)")
ax[1].set_xlabel("(md − v2) / σ per tile, clipped at 8"); ax[1].set_ylabel("tiles"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(sys.argv[3])
print("tiles", len(ts), "prod2 z>3:", int(((x2 - v2) / err > 3).sum()), "prod3 z>3:", int(((x3 - v2) / err > 3).sum()))
