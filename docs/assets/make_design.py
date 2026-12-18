"""Draw docs/assets/design.svg from docs/assets/design.toml: the core design as a line of objects joined by operators.

True objects sit above the waterline as smooth discs and observed objects below it as noisy pixels,
as in the header. Graphviz places every node and routes every edge, so this script holds no coordinates.
Run `python docs/assets/make_design.py` to regenerate; it needs Graphviz's `dot` on the path.
"""

import json
import subprocess
import textwrap
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
W, MARGIN, TOP, BOTTOM = 1280, 44, 30, 44
CELL = 8
INK, TEAL = "#0c121b", "#2f7f86"
IVORY, SAFFRON = "#f2ead6", "#eeb02c"
SERIF = "'Iowan Old Style','Palatino Linotype',Palatino,'Book Antiqua',Georgia,serif"
DISC, SYMBOL, OPERATOR, SUBTITLE, CONDITION, CAPTION = 27, 34, 18, 13, 14, 13

rng = np.random.default_rng(1907)


def load_design(path):
    """Return the objects, conditioning objects, operators, and closure links as plain dictionaries."""
    design = tomllib.loads(path.read_text())
    objects = {}
    for key, obj in design["objects"].items():
        hat_of = obj.get("hat_of")
        objects[key] = {
            "symbol": design["objects"][hat_of]["symbol"] if hat_of else obj["symbol"],
            "hat": bool(hat_of),
            "name": obj["name"],
            "side": "survey" if hat_of else obj.get("side", "sky"),
        }
    operators = [
        {
            "id": op.get("id", op["name"]),
            "name": op["name"],
            "subtitle": op.get("subtitle", ""),
            "from": [op["from"]] if isinstance(op["from"], str) else op["from"],
            "to": op["to"],
            "conditioned_on": op.get("conditioned_on", []),
        }
        for op in design["operators"]
    ]
    closures = [
        {"label": c["label"], "between": c["between"]}
        for c in design.get("closures", [])
    ]
    return objects, design.get("conditions", {}), operators, closures


def longest_path(nodes, edges):
    """Longest directed path through `nodes`; among equals, the one that follows the earlier edges."""
    out = {n: [h for t, h in edges if t == n and h in nodes] for n in nodes}
    best = {}

    def walk(n):
        if n not in best:
            tails = [walk(h) for h in out[n]]
            best[n] = [n] + (max(tails, key=len) if tails else [])
        return best[n]

    return max((walk(n) for n in nodes), key=len)


def text_width(text, size):
    return 0.52 * size * len(text)


def layout(objects, conditions, operators, closures):
    """Ask `dot` for a layout. Return node positions and sizes, edge curves, closures, and bounding box."""
    nodes, edges = {}, []  # edges: (tail, head, kind); "in" and "out" join an operator to its objects
    op_by_id = {}
    for key, obj in objects.items():
        nodes[key] = {"kind": "object", "w": 2 * DISC, "h": 2 * DISC, **obj}
    for key, cond in conditions.items():
        nodes[f"cond_{key}"] = {"kind": "condition", "w": text_width(cond["name"], CONDITION) + 22, "h": 26, **cond}
        if "is" in cond:
            edges.append((cond["is"], f"cond_{key}", "is"))
    for k, op in enumerate(operators):
        sides = {objects[o]["side"] for o in [*op["from"], op["to"]]}
        node_id = f"op_{k}"
        op_by_id[op["id"]] = node_id
        w = max(text_width(op["name"], OPERATOR), text_width(op["subtitle"], SUBTITLE)) + 16
        h = 38 if op["subtitle"] else 26
        nodes[node_id] = {
            "kind": "operator",
            "name": op["name"],
            "subtitle": op["subtitle"],
            "side": sides.pop() if len(sides) == 1 else "crossing",
            "w": w,
            "h": h,
        }
        edges += [(o, node_id, "in") for o in op["from"]]
        edges.append((node_id, op["to"], "out"))
        edges += [(f"cond_{c}", node_id, "condition") for c in op["conditioned_on"]]

    closure_pairs = []
    for k, cl in enumerate(closures):
        a, b = op_by_id[cl["between"][0]], op_by_id[cl["between"][1]]
        same_crossing = nodes[a].get("side") == "crossing" and nodes[b].get("side") == "crossing"
        if same_crossing:
            cid = f"closure_{k}"
            nodes[cid] = {"kind": "closure", "name": cl["label"], "side": "crossing",
                          "w": text_width(cl["label"], CONDITION) + 28, "h": 22}
            closure_pairs.append((a, b, cl["label"], cid))
        else:
            closure_pairs.append((a, b, cl["label"], None))

    # Each side has one line: its longest chain of objects and operators. `dot` keeps a line on one rank.
    # The survey line runs back under the sky line, so an observed object sits below the true object it reflects.
    flow = [(t, h) for t, h, kind in edges if kind in ("in", "out")]
    lines = {side: longest_path([n for n, v in nodes.items() if v.get("side") == side], flow) for side in ("sky", "survey")}
    on_line = {n for line in lines.values() for n in line}

    # Order the crossing rank so same-rank closure badges sit between the two operators they compare.
    crossing_nodes = [n for n, v in nodes.items() if v.get("side") == "crossing" and v["kind"] == "operator"]
    for a, b, _, cid in closure_pairs:
        if cid is not None and a in crossing_nodes and b in crossing_nodes:
            ia, ib = crossing_nodes.index(a), crossing_nodes.index(b)
            crossing_nodes.insert(min(ia, ib) + 1, cid)

    # Without `mclimit=0`, `dot` reorders a line when that removes an edge crossing.
    dot = ["digraph design {", "rankdir=TB; nodesep=0.22; ranksep=0.66; splines=true; mclimit=0;",
           'node [shape=box fixedsize=true label=""]; edge [dir=none];']
    for name, node in nodes.items():
        shape = " shape=circle" if node["kind"] == "object" else ""
        dot.append(f'{name} [width={node["w"] / 72:.3f} height={node["h"] / 72:.3f}{shape}];')
    for line in lines.values():
        dot.append("{rank=same; " + "; ".join(line) + ";}")
    dot.append("{rank=same; " + "; ".join(crossing_nodes) + ";}")
    dot.append("{rank=min; " + "; ".join(n for n, v in nodes.items() if v["kind"] == "condition") + ";}")
    for a, b, _, cid in closure_pairs:
        if cid is not None:
            dot.append(f"{a} -> {cid} [style=invis];")
            dot.append(f"{cid} -> {b} [style=invis];")
    flipped = set()
    for k, (tail, head, kind) in enumerate(edges):
        side = nodes[head if tail in on_line else tail].get("side")
        along = tail in on_line and head in on_line and nodes[tail].get("side") == nodes[head].get("side")
        branch = (tail in on_line) != (head in on_line) and side in lines and kind != "condition"
        # `dot` puts an edge's tail above or left of its head. A conditioning object sits above the object it is,
        # the survey line runs right to left, a branch off the sky line rises, and a branch off the survey line sinks.
        if kind == "is" or (along and side == "survey") or (branch and (side == "sky") == (tail in on_line)):
            tail, head = head, tail
            flipped.add(k)
        weight = 8 if kind != "condition" and "crossing" in (nodes[tail].get("side"), nodes[head].get("side")) else 1
        t_port, h_port = "", ""
        if kind == "out" and head == "c_hat" and nodes[tail].get("side") == "crossing":
            h_port = ":ne" if "pixel" in nodes[tail].get("subtitle", "") else ":n"
        if kind == "in" and tail == "c_hat" and nodes[head]["name"] == "summarize":
            t_port = ":nw"
        if k in flipped:
            t_port, h_port = h_port, t_port
        dot.append(f"{tail}{t_port} -> {head}{h_port} [id=e{k} weight={weight}];")
    dot.append("}")

    out = json.loads(subprocess.run(["dot", "-Tjson0"], input="\n".join(dot), capture_output=True, text=True, check=True).stdout)
    for item in out["objects"]:
        if item["name"] in nodes:
            nodes[item["name"]]["xy"] = np.array(item["pos"].split(","), float)
    curves = []
    for edge in out["edges"]:
        if "id" not in edge:
            continue
        k = int(edge["id"][1:])
        pts = np.array([p.split(",") for p in edge["pos"].split()], float)
        curves.append((pts[::-1] if k in flipped else pts, *edges[k]))
    return nodes, curves, closure_pairs, np.array(out["bb"].split(","), float)


def halo_text(x, y, text, size, fill, style="", anchor="middle", opacity=1.0):
    """Text with a dark outline under it, so that it stays legible where a line passes behind."""
    attrs = f'x="{x:.1f}" y="{y:.1f}" font-family="{SERIF}" font-size="{size:.1f}" text-anchor="{anchor}" {style}'
    return [
        f'<text {attrs} fill="none" stroke="{INK}" stroke-width="{0.3 * size:.1f}" stroke-linejoin="round" opacity="0.9">{text}</text>',
        f'<text {attrs} fill="{fill}" opacity="{opacity}">{text}</text>',
    ]


def arrowhead(tip, along, fill, length=9.0, half_width=3.8):
    along = along / np.hypot(*along)
    across = np.array([-along[1], along[0]])
    a = tip - length * along + half_width * across
    b = tip - length * along - half_width * across
    return f'<path d="M{tip[0]:.1f},{tip[1]:.1f} L{a[0]:.1f},{a[1]:.1f} L{b[0]:.1f},{b[1]:.1f}Z" fill="{fill}"/>'


def draw(nodes, curves, closure_pairs, bb):
    scale = (W - 2 * MARGIN) / (bb[2] - bb[0])
    height = TOP + scale * (bb[3] - bb[1]) + BOTTOM

    def to_canvas(p):
        p = np.atleast_2d(p)
        return np.stack([MARGIN + scale * (p[:, 0] - bb[0]), TOP + scale * (bb[3] - p[:, 1])], 1)

    for node in nodes.values():
        node["xy"] = to_canvas(node["xy"])[0]
        node["w"], node["h"] = scale * node["w"], scale * node["h"]
    crossing = [v for v in nodes.values() if v.get("side") == "crossing"]
    water = float(np.mean([v["xy"][1] for v in crossing]))
    centers = np.array([v["xy"] for v in nodes.values()])
    reach = np.array([0.5 * max(v["w"], v["h"]) for v in nodes.values()])

    def clear(x, y, pad):
        return np.all(np.hypot(centers[:, 0] - x, centers[:, 1] - y) > reach + pad)

    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height:.0f}" width="{W}" height="{height:.0f}" role="img" '
            'aria-label="The core design: true objects above a waterline, observed objects below it, recipe steps, and closure tests between oracles and emulators">'
        ),
        (
            '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#080c13"/>'
            '<stop offset="1" stop-color="#121c29"/></linearGradient>'
            '<linearGradient id="water" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#173540"/>'
            f'<stop offset="1" stop-color="{INK}"/></linearGradient></defs>'
        ),
        f'<rect width="{W}" height="{water:.1f}" fill="url(#sky)"/>',
        f'<rect y="{water:.1f}" width="{W}" height="{height - water:.1f}" fill="url(#water)"/>',
    ]

    # faint galaxies in the sky and noise pixels in the water, clear of the nodes
    for _ in range(70):
        x, y = rng.uniform(16, W - 16), rng.uniform(12, water - 12)
        e, size = rng.uniform(0.1, 0.6), rng.uniform(1.4, 3.2)
        ratio = (1 - e) / (1 + e)
        if clear(x, y, 14):
            svg.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{size / np.sqrt(ratio):.1f}" ry="{size * np.sqrt(ratio):.1f}" '
                       f'fill="{rng.choice([IVORY, IVORY, SAFFRON, TEAL])}" opacity="{rng.uniform(0.2, 0.55):.2f}" '
                       f'transform="rotate({rng.uniform(0, 180):.0f} {x:.1f} {y:.1f})"/>')
    grid_x = np.arange(CELL / 2, W, CELL)
    grid_y = np.arange(water + CELL / 2 + 2, height, CELL)
    for x in grid_x:
        for y in grid_y:
            if rng.uniform() < 0.03 and clear(x, y, 14):
                svg.append(f'<rect x="{x - CELL / 2 + 0.5:.1f}" y="{y - CELL / 2 + 0.5:.1f}" width="{CELL - 1}" height="{CELL - 1}" '
                           f'fill="{rng.choice([TEAL, IVORY])}" opacity="{rng.uniform(0.05, 0.16):.2f}"/>')

    # the waterline, broken where an operator or closure badge crosses it
    gaps = sorted((v["xy"][0] - v["w"] / 2, v["xy"][0] + v["w"] / 2) for v in crossing)
    x = 0.0
    for left, right in [*gaps, (W, W)]:
        if left > x:
            svg.append(f'<line x1="{x:.1f}" y1="{water:.1f}" x2="{left:.1f}" y2="{water:.1f}" stroke="{TEAL}" stroke-width="1" opacity="0.7"/>')
        x = max(x, right)
    for label, dy in (("the sky", -11), ("what a survey records", 23)):
        svg.append(f'<text x="{W - MARGIN / 2}" y="{water + dy:.1f}" font-family="{SERIF}" font-size="16" font-style="italic" '
                   f'letter-spacing="1" text-anchor="end" fill="{TEAL}">{label}</text>')

    styles = {
        "in": f'stroke="{IVORY}" stroke-width="2" opacity="0.9"',
        "out": f'stroke="{IVORY}" stroke-width="2" opacity="0.9"',
        "condition": f'stroke="{TEAL}" stroke-width="1.6" stroke-dasharray="6 5"',
        "is": f'stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="1.5 5" stroke-linecap="round"',
    }
    for pts, tail, head, kind in curves:
        p = to_canvas(pts)
        d = f"M{p[0, 0]:.1f},{p[0, 1]:.1f} C" + " ".join(f"{x:.1f},{y:.1f}" for x, y in p[1:])
        svg.append(f'<path d="{d}" fill="none" {styles[kind]}/>')
        if kind == "out":
            tip = p[-1]
            along = tip - p[np.flatnonzero(np.hypot(*(p - tip).T) > 1)[-1]]
            svg.append(arrowhead(tip, along, IVORY, length=11.0, half_width=4.5))

    # closure tests linking oracle and emulator paths
    for a_id, b_id, label, cid in closure_pairs:
        na, nb = nodes[a_id], nodes[b_id]
        pa, pb = na["xy"], nb["xy"]
        diff = pb - pa
        dist = float(np.hypot(*diff))
        u = diff / dist
        if cid is not None:
            if pa[0] > pb[0]:
                na, nb, pa, pb, u = nb, na, pb, pa, -u
            start = np.array([pa[0] + na["w"] / 2 + 4, pa[1]])
            end = np.array([pb[0] - nb["w"] / 2 - 4, pb[1]])
            mid = nodes[cid]["xy"]
        else:
            # Ray-box exit distance from each operator label box, with small breathing room.
            def box_exit(node, vec):
                dx = (0.5 * node["w"] + 4) / max(abs(vec[0]), 1e-6)
                dy = (0.5 * node["h"] + 4) / max(abs(vec[1]), 1e-6)
                return min(dx, dy)
            start = pa + box_exit(na, u) * u
            end = pb - box_exit(nb, u) * u
            mid = 0.5 * (start + end)
        svg.append(f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{end[0]:.1f}" y2="{end[1]:.1f}" '
                   f'stroke="{SAFFRON}" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.85"/>')
        svg.append(arrowhead(start, start - end, SAFFRON, length=8.0, half_width=3.2))
        svg.append(arrowhead(end, end - start, SAFFRON, length=8.0, half_width=3.2))
        bw = (text_width(label, CONDITION - 1) + 18) * scale
        bh = 20 * scale
        svg.append(f'<rect x="{mid[0] - bw / 2:.1f}" y="{mid[1] - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{bh / 2:.1f}" '
                   f'fill="{INK}" fill-opacity="0.85" stroke="{SAFFRON}" stroke-width="1.1" stroke-dasharray="3 2"/>')
        svg.append(f'<text x="{mid[0]:.1f}" y="{mid[1] + 0.32 * (CONDITION - 1) * scale:.1f}" font-family="{SERIF}" '
                   f'font-size="{(CONDITION - 1) * scale:.1f}" font-style="italic" text-anchor="middle" fill="{SAFFRON}">{label}</text>')

    for node in nodes.values():
        x, y = node["xy"]
        if node["kind"] == "closure":
            continue
        if node["kind"] == "operator":
            if node["subtitle"]:
                svg += halo_text(x, y - 0.12 * OPERATOR * scale, node["name"], OPERATOR * scale, SAFFRON, 'font-style="italic"')
                svg += halo_text(x, y + 0.92 * SUBTITLE * scale, node["subtitle"], SUBTITLE * scale, SAFFRON, 'font-style="italic"', opacity=0.88)
            else:
                svg += halo_text(x, y + 0.32 * OPERATOR * scale, node["name"], OPERATOR * scale, SAFFRON, 'font-style="italic"')
        elif node["kind"] == "condition":
            w, h = node["w"], node["h"]
            svg.append(f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" '
                       f'fill="{INK}" fill-opacity="0.6" stroke="{TEAL}" stroke-width="1.2"/>')
            svg.append(f'<text x="{x:.1f}" y="{y + 0.33 * CONDITION * scale:.1f}" font-family="{SERIF}" font-size="{CONDITION * scale:.1f}" '
                       f'text-anchor="middle" fill="{IVORY}" opacity="0.9">{node["name"]}</text>')
        else:
            r = node["w"] / 2
            if node["side"] == "sky":
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{IVORY}"/>')
            else:  # the same disc as a survey records it: sampled on the pixel grid, with noise
                for px in grid_x[np.abs(grid_x - x) < r + CELL]:
                    for py in grid_y[np.abs(grid_y - y) < r + CELL]:
                        if np.hypot(px - x, py - y) < r + rng.normal(0, 1.5):
                            svg.append(f'<rect x="{px - CELL / 2 + 0.5:.1f}" y="{py - CELL / 2 + 0.5:.1f}" width="{CELL - 1}" '
                                       f'height="{CELL - 1}" fill="{IVORY}" opacity="{rng.uniform(0.65, 0.98):.2f}"/>')
            size = SYMBOL * scale
            svg.append(f'<text x="{x:.1f}" y="{y + 0.3 * size:.1f}" font-family="{SERIF}" font-size="{size:.1f}" font-style="italic" '
                       f'text-anchor="middle" fill="{INK}">{"ı" if node["hat"] and node["symbol"] == "i" else node["symbol"]}</text>')
            if node["hat"]:
                top = y - 0.5 * size
                svg.append(f'<path d="M{x - 0.2 * size:.1f},{top + 0.13 * size:.1f} L{x + 0.03 * size:.1f},{top:.1f} '
                           f'L{x + 0.26 * size:.1f},{top + 0.13 * size:.1f}" fill="none" stroke="{INK}" stroke-width="{0.07 * size:.1f}" '
                           'stroke-linecap="round" stroke-linejoin="round"/>')
            rows = textwrap.wrap(node["name"], 15)
            step = 1.25 * CAPTION * scale
            first = y - r - 9 - step * (len(rows) - 1) if node["side"] == "sky" else y + r + 9 + 0.8 * CAPTION * scale
            for k, row in enumerate(rows):
                svg += halo_text(x, first + k * step, row, CAPTION * scale, IVORY, opacity=0.8)

    svg.append("</svg>")
    return "\n".join(svg)


if __name__ == "__main__":
    (HERE / "design.svg").write_text(draw(*layout(*load_design(HERE / "design.toml"))))
