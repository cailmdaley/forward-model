"""Draw docs/assets/header.svg: a narcissus over water, its reflection resolved into noisy pixels.

The flower and the faint sheared galaxies above the waterline are the sky; the reflection
below is what a survey records of it. Run `python docs/assets/make_header.py` to regenerate.
"""

from pathlib import Path

import numpy as np

W, H, WATER = 1280, 400, 216
CELL = 8
INK, DEEP, TEAL = "#0c121b", "#10222b", "#2f7f86"
IVORY, SAFFRON, ORANGE, CORE = "#f2ead6", "#eeb02c", "#d9791a", "#7a430d"
STEM, LEAF = "#6f9d63", "#4f7f55"

rng = np.random.default_rng(1907)


def bezier(p0, p1, p2, p3, n=40):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def ribbon(spine, width):
    """Polygon of varying `width` along a polyline `spine`."""
    d = np.gradient(spine, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    half = 0.5 * np.asarray(width)[:, None]
    return np.concatenate([spine + half * n, (spine - half * n)[::-1]])


def tepal(center, angle, length, width, squash):
    """Pointed ovate petal from `center` along `angle`, foreshortened by `squash` in y."""
    s = np.linspace(0, 1, 24)
    w = width * np.sin(np.pi * s**0.75) ** 0.9
    xy = np.concatenate([np.stack([s * length, w / 2], 1), np.stack([s * length, -w / 2], 1)[::-1]])
    c, sn = np.cos(angle), np.sin(angle)
    xy = xy @ np.array([[c, sn], [-sn, c]])
    return center + xy * [1, squash]


def ellipse(center, a, b, rot=0.0, n=36, frill=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + frill * np.sin(9 * t)
    xy = np.stack([a * r * np.cos(t), b * r * np.sin(t)], 1)
    c, s = np.cos(rot), np.sin(rot)
    return center + xy @ np.array([[c, s], [-s, c]])


def inside(poly, pts):
    """Even-odd point-in-polygon for `pts` of shape (n, 2)."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-30) + x0)
    return cross.sum(1) % 2 == 1


# --- the scene above the water: (polygon, colour), painted in order ---------------------------
head = np.array([868.0, 132.0])
stem_spine = bezier((1012, WATER + 6), (1018, 70), (935, 30), head + [10, -6], 60)
shapes = [
    (ribbon(bezier((1030, WATER + 6), (1046, 120), (1090, 70), (1118, 44), 40), np.linspace(15, 0.5, 40)), LEAF),
    (ribbon(bezier((1000, WATER + 6), (982, 150), (958, 118), (930, 100), 40), np.linspace(13, 0.5, 40)), LEAF),
    (ribbon(stem_spine, np.linspace(7.5, 5, 60)), STEM),
]
tilt = np.deg2rad(-20)
for k in range(6):
    a = tilt + k * np.pi / 3
    shapes.append((tepal(head, a, 58 if k % 2 else 52, 30, 0.82), IVORY if k % 2 else "#ece3cb"))
shapes += [
    (ellipse(head, 21, 18, frill=0.07, n=72), ORANGE),
    (ellipse(head + [-1.5, 1.5], 15, 12.5, frill=0.05, n=72), SAFFRON),
    (ellipse(head + [-2.5, 2.5], 6, 5), CORE),
]

# faint sheared galaxies: (x, y, a, b, rot, colour, opacity)
galaxies = []
for _ in range(70):
    x, y = rng.uniform(20, W - 20), rng.uniform(14, WATER - 16)
    if np.hypot(x - head[0], y - head[1]) < 90 or (60 < x < 620 and 105 < y < WATER):
        continue
    a = rng.uniform(1.4, 4.2)
    col = rng.choice([IVORY, IVORY, IVORY, SAFFRON, TEAL])
    galaxies.append((x, y, a, a * rng.uniform(0.35, 0.9), rng.uniform(0, 180), col, rng.uniform(0.25, 0.8)))


def path(poly):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in poly) + "Z"


svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
    'aria-label="narcissus: a narcissus flower leaning over water; its reflection is made of noisy pixels">',
    "<defs>"
    f'<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#080c13"/>'
    f'<stop offset="1" stop-color="#121c29"/></linearGradient>'
    f'<linearGradient id="water" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#173540"/>'
    f'<stop offset="1" stop-color="{INK}"/></linearGradient>'
    "</defs>",
    f'<rect width="{W}" height="{H}" fill="url(#sky)"/>',
    f'<rect y="{WATER}" width="{W}" height="{H - WATER}" fill="url(#water)"/>',
]
for x, y, a, b, rot, col, op in galaxies:
    svg.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{a:.1f}" ry="{b:.1f}" fill="{col}" opacity="{op:.2f}" '
               f'transform="rotate({rot:.0f} {x:.1f} {y:.1f})"/>')
for poly, col in shapes:
    svg.append(f'<path d="{path(poly)}" fill="{col}"/>')

# --- the reflection: sample the mirrored scene on a pixel grid, with ripple and noise ----------
xs = np.arange(CELL / 2, W, CELL)
ys = np.arange(WATER + CELL / 2 + 2, H, CELL)
gx, gy = np.meshgrid(xs, ys)
depth = (gy - WATER) / (H - WATER)
sx = gx + 5 * depth * np.sin(gy / 6.5) + rng.normal(0, 1.2, gx.shape)
sky_pts = np.stack([sx.ravel(), (2 * WATER - gy).ravel()], 1)
colour = np.full(sky_pts.shape[0], "", dtype=object)
for poly, col in shapes:
    colour[inside(poly, sky_pts)] = col
for x, y, a, b, rot, col, op in galaxies:
    hit = np.hypot(sky_pts[:, 0] - x, sky_pts[:, 1] - y) < max(a, CELL * 0.55)
    colour[hit & (colour == "")] = col
noise = rng.uniform(0.45, 1.0, colour.shape)
fade = 1 - 0.75 * depth.ravel()
for (px, py), col, nz, fd in zip(np.stack([gx.ravel(), gy.ravel()], 1), colour, noise, fade):
    if col == "":
        if rng.uniform() < 0.035 and not (80 < px < 650 and py < WATER + 60):  # background noise pixels
            col, nz = rng.choice([TEAL, IVORY]), rng.uniform(0.05, 0.16) / max(fd, 0.2)
        else:
            continue
    svg.append(f'<rect x="{px - CELL / 2 + 0.5:.1f}" y="{py - CELL / 2 + 0.5:.1f}" width="{CELL - 1}" '
               f'height="{CELL - 1}" fill="{col}" opacity="{min(0.95, nz * fd):.2f}"/>')

svg.append(f'<line x1="0" y1="{WATER}" x2="{W}" y2="{WATER}" stroke="{TEAL}" stroke-width="1" opacity="0.7"/>')
for _ in range(16):
    x, y, L = rng.uniform(0, W), rng.uniform(WATER + 8, H - 10), rng.uniform(30, 160)
    svg.append(f'<line x1="{x:.0f}" y1="{y:.0f}" x2="{x + L:.0f}" y2="{y:.0f}" stroke="{TEAL}" '
               f'stroke-width="1" opacity="{rng.uniform(0.12, 0.35):.2f}"/>')

serif = "'Iowan Old Style','Palatino Linotype',Palatino,'Book Antiqua',Georgia,serif"
svg += [
    f'<text x="88" y="{WATER - 22}" font-family="{serif}" font-size="92" font-style="italic" '
    f'letter-spacing="1" fill="{IVORY}">narcissus</text>',
    f'<text x="92" y="{WATER + 44}" font-family="{serif}" font-size="21" letter-spacing="0.6" '
    f'fill="{IVORY}" opacity="0.72">a differentiable forward model of the sky as a survey sees it</text>',
    "</svg>",
]
Path(__file__).with_name("header.svg").write_text("\n".join(svg))
