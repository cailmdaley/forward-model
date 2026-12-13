"""Mosaic of prep_cosmos truths (asinh stretch), each cropped to 4 r_half: python mosaic_truth.py <truth dir> <out.png>"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d, out = sys.argv[1], sys.argv[2]
meta = json.load(open(f'{d}/meta.json'))
nc = 8
nr = int(np.ceil(len(meta) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(1.6 * nc, 1.75 * nr))
for ax in axs.ravel():
    ax.axis('off')
for ax, m in zip(axs.ravel(), meta):
    T = np.load(f"{d}/{m['ident']}.npz")['T']
    h = int(4 * m['r_half_px'])
    cy, cx = int(round(m['cy'])), int(round(m['cx']))
    c = T[max(0, cy - h):cy + h, max(0, cx - h):cx + h]
    ax.imshow(np.arcsinh(c / (0.05 * c.max())), origin='lower', cmap='magma')
    ax.set_title(f"n {m['sersic_n']:.1f}  z {m['zphot']:.2f}", fontsize=7)
fig.tight_layout()
fig.savefig(out, dpi=110)
