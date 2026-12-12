"""Draw docs/assets/header.svg: a narcissus on the bank of a stream, looking at its reflection in noisy pixels.

The flower and the galaxies it shears above the waterline are the sky; the reflection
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


def frame(axis_deg, tilt):
    """Screen basis of a disc whose normal points along `axis_deg` on screen, foreshortened by `tilt`."""
    a = np.deg2rad(axis_deg)
    u = np.array([np.cos(a), np.sin(a)])
    return u, np.array([-u[1], u[0]]), tilt


def tepal(center, basis, theta, length, width, curl=0.2, sway=0.0, n=64):
    """One perianth segment lying in the flower's disc: outline, midrib, and tip, in screen coordinates.

    Broadest a third of the way out, drawn to a point, bent back away from the cup by `curl`
    and leaning sideways by `sway`.
    """
    u, v, q = basis
    s = np.linspace(0, 1, n)
    half = 0.5 * width * np.sin(np.pi * s**0.62) ** 0.85
    mid = sway * width * np.sin(np.pi * s) * s

    def to_screen(a, b):
        c, sn = np.cos(theta), np.sin(theta)
        along, across = a * c - b * sn, a * sn + b * c
        back = curl * length * (a / length) ** 2
        return center + np.outer(along * q - back, u) + np.outer(across, v)

    a = s * length
    outline = np.concatenate([to_screen(a, mid + half), to_screen(a, mid - half)[::-1]])
    return outline, to_screen(a, mid)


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


# --- the scene above the water ------------------------------------------------------------------
# `shapes` holds (polygon, svg fill, flat colour): the fill paints the flower, the flat colour its reflection.
# `strokes` holds (polyline, colour, width, opacity, index of the shape it is drawn on) for veins and ribs,
# which the reflection does not resolve.
head = np.array([860.0, 106.0])
basis = frame(104, 0.42)  # the flower hangs its head and looks down at its reflection
u, v, q = basis
gradients, shapes, strokes = [], [], []


def gradient(p0, p1, stops):
    gid = f"g{len(gradients)}"
    gradients.append(
        f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" '
        f'x2="{p1[0]:.1f}" y2="{p1[1]:.1f}">'
        + "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in stops)
        + "</linearGradient>"
    )
    return f"url(#{gid})"


def leaf(p0, p1, p2, p3, width):
    spine = bezier(p0, p1, p2, p3, 80)
    w = width * np.sin(np.pi * np.linspace(0.12, 1, 80) ** 0.8) ** 0.7
    shapes.append((ribbon(spine, w), gradient(spine[0], spine[-1], [(0, "#3f6b49"), (1, "#6f9d63")]), LEAF))
    strokes.append((spine[4:-6], "#9cc58a", 1.1, 0.55, len(shapes) - 1))


# the bank of the stream, where the flower is rooted
bx = np.linspace(905, W, 80)
rise = np.clip((bx - 905) / 230, 0, 1)
bank_top = WATER - 30 * rise**2 * (3 - 2 * rise) - 2.5 * np.sin(bx / 23) * rise
bank = np.concatenate([np.stack([bx, bank_top], 1), [[W, WATER + 1], [905, WATER + 1]]])
shapes.append((bank, gradient((0, WATER - 34), (0, WATER), [(0, "#1d3a2c"), (1, "#0f201c")]), "#1a3328"))
for gx0 in rng.uniform(940, W - 10, 46):
    base = np.array([gx0, np.interp(gx0, bx, bank_top) + 2])
    tip = base + [rng.normal(0, 4), -rng.uniform(5, 15)]
    strokes.append((np.array([base, 0.5 * (base + tip) + [rng.normal(0, 1.5), 0], tip]), "#3f6b49", 1.0, rng.uniform(0.4, 0.9), len(shapes) - 1))

leaf((1030, WATER - 2), (1046, 120), (1090, 70), (1122, 40), 16)
leaf((1000, WATER - 2), (992, 168), (980, 140), (952, 118), 13)
neck = head - 14 * u
stem_spine = bezier((1012, WATER - 2), (1030, 10), (880, -8), neck, 80)
shapes.append((ribbon(stem_spine, np.linspace(8, 5, 80)), gradient((1004, 0), (1020, 0), [(0, "#5d8c57"), (1, "#86b277")]), STEM))
sheath, _ = tepal(stem_spine[66], frame(205, 1.0), 0.0, 38, 11, curl=0.0, sway=0.5)
shapes.append((sheath, "#b9a57a", "#b9a57a"))

# six tepals: the outer three first, the inner three over them
for whorl, (length, width, tint) in enumerate([(74, 48, "#e9dfc4"), (67, 44, IVORY)]):
    for k in range(3):
        theta = np.deg2rad(18 + 60 * whorl + 120 * k)
        sway = 0.10 * (-1) ** k
        outline, midrib = tepal(head, basis, theta, length, width, curl=0.22, sway=sway)
        fill = gradient(midrib[0], midrib[-1], [(0, "#cfc88f"), (0.3, tint), (1, "#fbf7ea")])
        shapes.append((outline, fill, tint))
        strokes.append((np.vstack([outline, outline[:1]]), "#a99d78", 0.7, 0.55, len(shapes) - 1))
        strokes.append((midrib[8:-5], "#c4b88d", 0.9, 0.7, len(shapes) - 1))
        for side in (-1, 1):
            vein, _ = tepal(head, basis, theta, length, width, curl=0.22, sway=sway + 0.16 * side)
            strokes.append((_[10:-12], "#d2c7a0", 0.6, 0.5, len(shapes) - 1))

# the cup: a short trumpet from the centre of the disc toward the viewer, with a frilled rim
turn = np.linspace(0, 2 * np.pi, 160, endpoint=False)
frill = 1 + 0.07 * np.sin(11 * turn) + 0.035 * np.sin(17 * turn + 1.3)


def ring(center, radius, wobble=1.0):
    r = radius * (1 + wobble * (frill - 1))
    return center + np.outer(r * np.cos(turn) * q, u) + np.outer(r * np.sin(turn), v)


mouth = head + 35 * u
cup_fill = gradient(head, mouth, [(0, "#f3c446"), (1, ORANGE)])
shapes.append((ring(head, 13, 0), cup_fill, SAFFRON))
shapes.append((np.array([head + 13 * v, mouth + 23 * v, mouth - 23 * v, head - 13 * v]), cup_fill, SAFFRON))
for b in np.linspace(-0.8, 0.8, 7):
    strokes.append((np.array([head + 13 * b * v, mouth + 23 * b * v]), "#b85f10", 0.7, 0.35, len(shapes) - 1))
shapes += [
    (ring(mouth, 24), ORANGE, ORANGE),
    (ring(mouth - 1.5 * u, 20, 0.8), "#c9690f", "#c9690f"),
    (ring(mouth - 6 * u, 14, 0.3), "#a2520c", "#a2520c"),
    (ring(mouth - 10 * u, 7.5, 0), CORE, CORE),
]
strokes.append((np.vstack([ring(mouth, 24), ring(mouth, 24)[:1]]), "#f4a640", 0.9, 0.8, len(shapes) - 4))
anthers = [mouth - 7 * u + 5 * np.cos(t) * q * u + 5 * np.sin(t) * v for t in np.linspace(0.4, 2 * np.pi + 0.4, 6, endpoint=False)]

# faint galaxies, sheared tangentially around the flower as if it lensed them: (x, y, a, b, rot, colour, opacity)
galaxies = []
for k in range(120):
    x, y = rng.uniform(20, W - 20), rng.uniform(14, WATER - 16)
    if k >= 90:  # a ring of arcs close to the flower
        r, t = rng.uniform(104, 180), rng.uniform(0, 2 * np.pi)
        x, y = head[0] + r * np.cos(t), head[1] + r * np.sin(t)
        if not 14 < y < WATER - 16:
            continue
    r = np.hypot(x - head[0], y - head[1])
    if r < 96 or (60 < x < 720 and 105 < y < WATER) or (880 < x < 1130 and y > 20) or y > np.interp(x, bx, bank_top) - 8:
        continue
    e = rng.normal(0, 0.16) + 1j * rng.normal(0, 0.16)
    e -= min(0.62, 62 / r) * np.exp(2j * np.arctan2(y - head[1], x - head[0]))
    e = e / max(1.0, abs(e) / 0.8)
    size = rng.uniform(1.6, 3.6)
    ratio = (1 - abs(e)) / (1 + abs(e))
    col = rng.choice([IVORY, IVORY, IVORY, SAFFRON, TEAL])
    galaxies.append((x, y, size / np.sqrt(ratio), size * np.sqrt(ratio), np.degrees(np.angle(e)) / 2, col, rng.uniform(0.3, 0.85)))


def path(poly):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in poly) + "Z"


svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
    'aria-label="narcissus: a narcissus flower leaning over water; its reflection is made of noisy pixels">',
    "<defs>"
    f'<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#080c13"/>'
    f'<stop offset="1" stop-color="#121c29"/></linearGradient>'
    f'<linearGradient id="water" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#173540"/>'
    f'<stop offset="1" stop-color="{INK}"/></linearGradient>' + "".join(gradients) + "</defs>",
    f'<rect width="{W}" height="{H}" fill="url(#sky)"/>',
    f'<rect y="{WATER}" width="{W}" height="{H - WATER}" fill="url(#water)"/>',
]
for x, y, a, b, rot, col, op in galaxies:
    svg.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{a:.1f}" ry="{b:.1f}" fill="{col}" opacity="{op:.2f}" '
               f'transform="rotate({rot:.0f} {x:.1f} {y:.1f})"/>')
for i, (poly, fill, _) in enumerate(shapes):
    svg.append(f'<path d="{path(poly)}" fill="{fill}"/>')
    for line, col, width, op, owner in strokes:
        if owner == i:
            d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in line)
            svg.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}" stroke-linecap="round" opacity="{op}"/>')
for x, y in anthers:
    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.7" fill="#f8dc7a"/>')

# --- the reflection: sample the mirrored scene on a pixel grid, with ripple and noise ----------
xs = np.arange(CELL / 2, W, CELL)
ys = np.arange(WATER + CELL / 2 + 2, H, CELL)
gx, gy = np.meshgrid(xs, ys)
depth = (gy - WATER) / (H - WATER)
sx = gx + 5 * depth * np.sin(gy / 6.5) + rng.normal(0, 1.2, gx.shape)
sky_pts = np.stack([sx.ravel(), (2 * WATER - gy).ravel()], 1)
colour = np.full(sky_pts.shape[0], "", dtype=object)
for poly, _, flat in shapes:
    colour[inside(poly, sky_pts)] = flat
for x, y, a, b, rot, col, op in galaxies:
    hit = np.hypot(sky_pts[:, 0] - x, sky_pts[:, 1] - y) < max(a, CELL * 0.55)
    colour[hit & (colour == "")] = col
noise = rng.uniform(0.6, 1.0, colour.shape)
fade = 1 - 0.6 * depth.ravel()
for (px, py), col, nz, fd in zip(np.stack([gx.ravel(), gy.ravel()], 1), colour, noise, fade):
    if col == "":
        if rng.uniform() < 0.035 and not (80 < px < 730 and py < WATER + 60):  # background noise pixels
            col, nz = rng.choice([TEAL, IVORY]), rng.uniform(0.05, 0.16) / max(fd, 0.2)
        else:
            continue
    svg.append(f'<rect x="{px - CELL / 2 + 0.5:.1f}" y="{py - CELL / 2 + 0.5:.1f}" width="{CELL - 1}" '
               f'height="{CELL - 1}" fill="{col}" opacity="{min(0.95, nz * fd):.2f}"/>')

svg.append(f'<line x1="0" y1="{WATER}" x2="{W}" y2="{WATER}" stroke="{TEAL}" stroke-width="1" opacity="0.7"/>')
for _ in range(16):
    x, y, L = rng.uniform(0, W), rng.uniform(WATER + 8, H - 10), rng.uniform(30, 160)
    if x < 740 and y < WATER + 60:  # keep ripples off the subtitle
        continue
    svg.append(f'<line x1="{x:.0f}" y1="{y:.0f}" x2="{x + L:.0f}" y2="{y:.0f}" stroke="{TEAL}" '
               f'stroke-width="1" opacity="{rng.uniform(0.12, 0.35):.2f}"/>')

serif = "'Iowan Old Style','Palatino Linotype',Palatino,'Book Antiqua',Georgia,serif"
svg += [
    f'<text x="88" y="{WATER - 22}" font-family="{serif}" font-size="92" font-style="italic" '
    f'letter-spacing="1" fill="{IVORY}">narcissus</text>',
    f'<text x="92" y="{WATER + 44}" font-family="{serif}" font-size="21" letter-spacing="0.6" '
    f'fill="{IVORY}" opacity="0.72">a differentiable forward model of the sky conditioned on its image</text>',
    "</svg>",
]
Path(__file__).with_name("header.svg").write_text("\n".join(svg))
