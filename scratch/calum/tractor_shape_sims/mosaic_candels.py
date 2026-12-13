"""Colour mosaic of prep_candels truths (rest-frame z, r, g as R, G, B; one asinh stretch per galaxy), each
cropped to 4 r_half, titled with z_C -> z_L and the g / z half-light radius ratio (> 1: bluer outside).

    python mosaic_candels.py <truth dir> <out.png>
"""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prep_cosmos import half_light


def main():
    d, out = sys.argv[1], sys.argv[2]
    meta = sorted(json.load(open(f'{d}/meta.json')), key=lambda m: (m['zbin'], m['z_C']))
    nc = 8
    nr = int(np.ceil(len(meta) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(1.7 * nc, 1.85 * nr))
    for ax in axs.ravel():
        ax.axis('off')
    ratios = {}
    for ax, m in zip(axs.ravel(), meta):
        f = np.load(f"{d}/{m['ident']}.npz")
        T = {b: f[f'T_{b}'].astype(float) for b in 'grz'}
        rg, rz = half_light(T['g'])['r_half_px'], half_light(T['z'])['r_half_px']
        ratios[m['ident']] = rg / rz
        h = int(4 * m['r_half_px'])
        cy, cx = int(round(m['cy'])), int(round(m['cx']))
        sl = (slice(max(0, cy - h), cy + h), slice(max(0, cx - h), cx + h))
        rgb = np.dstack([T['z'][sl], T['r'][sl], T['g'][sl]])
        s = 0.03 * rgb[..., 1].max()
        rgb = np.arcsinh(np.clip(rgb, 0, None) / s)
        ax.imshow(np.clip(rgb / rgb.max(), 0, 1), origin='lower')
        ax.set_title(f"z {m['z_C']:.2f}→{m['z_L']:.2f}  g/z {rg / rz:.2f}", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    json.dump(ratios, open(out.replace('.png', '_gz_ratio.json'), 'w'), indent=1)
    print('g/z half-light ratio: median %.3f, 16-84 %%: %.3f %.3f' % tuple(np.percentile(list(ratios.values()), [50, 16, 84])))


if __name__ == '__main__':
    main()
