# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
Draws the geometry of a benchmark from a small drawing description: not an
image made by a generative model, but shapes, dimensions and labels that the
LLM writes from the metadata and the mesh code, checked here and drawn here
as SVG.

The description (stored in benchmark.geometry_drawing, editable in the
review) is a JSON object:

    {"title": "Annulus between two concentric cylinders",
     "elements": [
       {"type": "region", "shape": "ring", "center": [0, 0], "r_inner": 1, "r_outer": 2, "material": "fluid"},
       {"type": "radius", "center": [0, 0], "r": 1, "angle": 20, "label": "R_1"},
       {"type": "rotation", "center": [0, 0], "r": 1, "label": "\\\\Omega_1", "direction": "ccw"}]}

Coordinates are in the benchmark's own units, y upwards. Element types:

    region     shape circle (center, r) | ring (center, r_inner, r_outer) |
               rectangle (corner, width, height) | polygon (points);
               material fluid | solid | empty (a hole, drawn over the rest) | domain; optional label
    radius     center, r, angle (degrees), label         -- a radius line
    dimension  from, to, label, optional offset          -- a dimension line between two points
    rotation   center, r, label, direction ccw | cw      -- a curved arrow
    arrow      from, to, label                           -- a load, an inflow, a velocity
    boundary   from, to (a straight edge) or center, r, start, end (an arc, degrees);
               label, style wall | symmetry | load | inflow | outflow | free
    point      at, label                                 -- a point where a value is read
    axes       origin, length, labels [x, y] (or [r, theta])

check() refuses a description whose labels are not in the metadata, or whose
labelled lengths disagree with the values the metadata gives -- so a drawing
cannot show a quantity the benchmark does not have, or a radius of 3 where the
metadata says 2.
"""

from __future__ import annotations

import html
import math
import re
from typing import Any

MAX_ELEMENTS = 60
WIDTH = 520
TOLERANCE = 0.02  # a labelled length may differ from the metadata's value by 2 %

COLORS = {"fluid": "#dcebf7", "solid": "#c8ced8", "empty": "#ffffff", "domain": "#e8eef5"}
STROKE = "#0d1b3e"
ACCENT = {"rotation": "#b07d00", "arrow": "#b4321e", "point": "#792182", "dimension": "#1f5f99",
          "radius": "#1f5f99", "boundary": "#0f7b8a"}
BOUNDARY_DASH = {"symmetry": "7 4", "free": "2 4", "wall": "", "load": "", "inflow": "", "outflow": ""}

GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
         "eta": "η", "theta": "θ", "vartheta": "ϑ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
         "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ",
         "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
         "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω"}
_UNI_TO_NAME = {v: k.lower() for k, v in GREEK.items()}
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


class DrawingError(ValueError):
    """The description cannot be drawn, or disagrees with the metadata."""


# --------------------------------------------------------------------------
# labels: "R_1", "\\Omega_1", "\\Gamma_{L}", "A", "fluid"


def _parts(label: str) -> tuple[str, str]:
    """(main, subscript) of a label, with Greek letters as their characters."""
    text = label.strip().strip("$")
    m = re.match(r"^\\?([A-Za-z]+|.)\s*(?:_\s*\{?([^}]*)\}?)?\s*$", text)
    if not m:
        return text.replace("\\", ""), ""
    main, sub = m.group(1), (m.group(2) or "")
    main = GREEK.get(main, main) if text.startswith("\\") or main in GREEK else main
    sub = re.sub(r"\\([A-Za-z]+)", lambda g: GREEK.get(g.group(1), g.group(1)), sub)
    return main, sub


def token(text: str) -> str:
    """A label or a piece of metadata, reduced for comparing: "\\Omega_{1}",
    "Ω₁", "$\\Omega_1$" and "omega_1" all give "omega1"."""
    text = str(text).translate(_SUBSCRIPTS)
    text = "".join(_UNI_TO_NAME.get(ch, ch) for ch in text)
    return re.sub(r"[\\{}_$\s^]", "", text).lower()


def _context_tokens(context: str) -> set[str]:
    words = set()
    for raw in re.findall(r"\\?[A-Za-zΑ-Ωα-ω]+(?:_\{?[A-Za-z0-9,\\]+\}?|[₀-₉]+)?", context):
        words.add(token(raw))
    return words


def label_known(label: str, context_tokens: set[str]) -> bool:
    """Is every word of the label something the metadata names?"""
    pieces = [p for p in re.split(r"[\s,/()=]+", label) if p]
    return bool(pieces) and all(token(p) in context_tokens or re.fullmatch(r"[\d.]+", p) for p in pieces)


def _is_symbol(raw: str) -> bool:
    main = _parts(raw.strip("$"))[0]
    return 0 < len(main) <= 2


def known_values(rows: list[dict[str, Any]], text: str = "") -> dict[str, float]:
    """Symbol token -> value, from domain_quantities rows (name, value, unit)
    and from Markdown tables such as | Inner radius | $R_1$ | 1 | m |."""
    out: dict[str, float] = {}

    def number(v: Any) -> float | None:
        try:
            return float(str(v).replace(",", ".").split()[0])
        except (ValueError, IndexError):
            return None

    for row in rows or []:
        if not isinstance(row, dict):
            continue
        value = number(row.get("value"))
        if value is None:
            continue
        for sym in re.findall(r"\$?\\?[A-Za-zΑ-Ωα-ω]+(?:_\{?[A-Za-z0-9]+\}?|[₀-₉]+)?\$?", str(row.get("name", ""))):
            if _is_symbol(sym):  # R_1, \\Omega_1 -- not a word like "radius"
                out.setdefault(token(sym), value)
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.strip().startswith("|") else []
        if len(cells) < 2:
            continue
        syms = [c for c in cells if re.fullmatch(r"\$?\\?[A-Za-zΑ-Ωα-ω]+(?:_\{?[A-Za-z0-9]+\}?|[₀-₉]+)?\$?", c)]
        nums = [number(c) for c in cells if number(c) is not None and re.match(r"^-?[\d.,]+(\s|$)", c)]
        if syms and nums:
            out.setdefault(token(syms[0]), nums[0])
    return out


# --------------------------------------------------------------------------
# checking


def _num(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise TypeError
    return float(v)


def _pt(v: Any) -> tuple[float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise TypeError
    return _num(v[0]), _num(v[1])


_REQUIRED = {
    "region": ("shape",), "radius": ("center", "r"), "dimension": ("from", "to"),
    "rotation": ("center", "r"), "arrow": ("from", "to"), "boundary": (), "point": ("at",), "axes": ("origin",),
}


def check(spec: Any, *, context: str = "", values: dict[str, float] | None = None) -> dict[str, Any]:
    """The description, cleaned; DrawingError listing every problem."""
    problems: list[str] = []
    if not isinstance(spec, dict) or not isinstance(spec.get("elements"), list):
        raise DrawingError('expected {"elements": [...]}')
    elements = spec["elements"]
    if not elements or len(elements) > MAX_ELEMENTS:
        raise DrawingError(f"expected 1 to {MAX_ELEMENTS} elements")
    tokens = _context_tokens(context) if context else None
    values = values or {}
    clean = []
    for i, el in enumerate(elements):
        where = f"element {i + 1}"
        if not isinstance(el, dict) or el.get("type") not in _REQUIRED:
            problems.append(f"{where}: unknown type {el.get('type') if isinstance(el, dict) else el!r}")
            continue
        t = el["type"]
        where = f"element {i + 1} ({t})"
        try:
            for key in _REQUIRED[t]:
                if key not in el:
                    raise KeyError(key)
            e = dict(el)
            if t == "region":
                shape = el["shape"]
                if shape == "circle":
                    _pt(el["center"])
                    if _num(el["r"]) <= 0:
                        raise ValueError("r must be > 0")
                elif shape == "ring":
                    _pt(el["center"])
                    if not 0 < _num(el["r_inner"]) < _num(el["r_outer"]):
                        raise ValueError("needs 0 < r_inner < r_outer")
                elif shape == "rectangle":
                    _pt(el["corner"])
                    if _num(el["width"]) <= 0 or _num(el["height"]) <= 0:
                        raise ValueError("width and height must be > 0")
                elif shape == "polygon":
                    pts = el["points"]
                    if not isinstance(pts, list) or not 3 <= len(pts) <= 200:
                        raise ValueError("needs 3 to 200 points")
                    for p in pts:
                        _pt(p)
                else:
                    raise ValueError(f"unknown shape {shape!r}")
                e["material"] = el.get("material") if el.get("material") in COLORS else "domain"
            elif t in ("radius", "rotation"):
                _pt(el["center"])
                if _num(el["r"]) <= 0:
                    raise ValueError("r must be > 0")
                _num(el.get("angle", 30 if t == "radius" else 45))
                if t == "rotation" and el.get("direction", "ccw") not in ("ccw", "cw"):
                    raise ValueError("direction must be ccw or cw")
            elif t in ("dimension", "arrow"):
                a, b = _pt(el["from"]), _pt(el["to"])
                if a == b:
                    raise ValueError("from and to are the same point")
                _num(el.get("offset", 0))
            elif t == "boundary":
                if "from" in el:
                    _pt(el["from"]), _pt(el["to"])
                else:
                    _pt(el["center"]), _num(el["r"]), _num(el["start"]), _num(el["end"])
                if el.get("style", "wall") not in BOUNDARY_DASH:
                    raise ValueError(f"style must be one of {sorted(BOUNDARY_DASH)}")
            elif t == "point":
                _pt(el["at"])
            elif t == "axes":
                _pt(el["origin"])
                _num(el.get("length", 1))
        except (KeyError, TypeError) as exc:
            problems.append(f"{where}: missing or not a number: {exc}" if isinstance(exc, KeyError)
                            else f"{where}: a coordinate or size is not a number")
            continue
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
            continue
        label = el.get("label")
        if label is not None:
            if not isinstance(label, str) or not label.strip() or len(label) > 32:
                problems.append(f"{where}: label must be a short text")
                continue
            if tokens is not None and not label_known(label, tokens):
                problems.append(f"{where}: label {label!r} is not something the metadata names")
            length = _labelled_length(el)
            expected = values.get(token(label))
            if length is not None and expected is not None and expected > 0 \
                    and abs(length - expected) > TOLERANCE * expected:
                problems.append(f"{where}: {label} is drawn {length:g} long, but the metadata says {expected:g}")
        if t == "axes":
            labels = el.get("labels", ["x", "y"])
            if not (isinstance(labels, list) and len(labels) == 2 and all(isinstance(x, str) for x in labels)):
                problems.append(f"{where}: labels must be two texts")
        clean.append(e)
    if problems:
        raise DrawingError("; ".join(problems))
    xs, ys = zip(*_extent(clean))
    if max(xs) - min(xs) <= 0 or max(ys) - min(ys) <= 0:
        raise DrawingError("the drawing has no width or no height")
    title = spec.get("title") if isinstance(spec.get("title"), str) else ""
    return {"title": title[:120], "elements": clean}


def _labelled_length(el: dict[str, Any]) -> float | None:
    if el["type"] == "radius":
        return float(el["r"])
    if el["type"] == "dimension":
        (x0, y0), (x1, y1) = el["from"], el["to"]
        return math.hypot(x1 - x0, y1 - y0)
    return None


def _extent(elements: list[dict[str, Any]]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for el in elements:
        t = el["type"]
        if t == "region":
            s = el["shape"]
            if s in ("circle", "ring"):
                (cx, cy), r = el["center"], el.get("r", el.get("r_outer"))
                pts += [(cx - r, cy - r), (cx + r, cy + r)]
            elif s == "rectangle":
                (x, y), w, h = el["corner"], el["width"], el["height"]
                pts += [(x, y), (x + w, y + h)]
            else:
                pts += [tuple(p) for p in el["points"]]
        elif t in ("dimension", "arrow") or (t == "boundary" and "from" in el):
            pts += [tuple(el["from"]), tuple(el["to"])]
        elif t == "boundary":
            (cx, cy), r = el["center"], el["r"]
            pts += [(cx - r, cy - r), (cx + r, cy + r)]
        elif t in ("radius", "rotation"):
            (cx, cy), r = el["center"], el["r"]
            pts += [(cx - r, cy - r), (cx + r, cy + r)]
        elif t == "point":
            pts.append(tuple(el["at"]))
        elif t == "axes":
            (x, y), n = el["origin"], el.get("length", 1)
            pts += [(x, y), (x + n, y + n)]
    return pts


# --------------------------------------------------------------------------
# drawing


def _label_svg(x: float, y: float, label: str, *, color: str = STROKE, anchor: str = "middle",
               size: float = 17) -> str:
    main, sub = _parts(label)
    symbol = len(main) <= 2 and not re.fullmatch(r"\d+", main)
    style = "font-style:italic;" if symbol else ""
    out = (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" dominant-baseline="middle" fill="{color}" '
           f'font-size="{size if symbol else size - 3}" style="{style}">{html.escape(main)}')
    if sub:
        out += f'<tspan font-size="{size * 0.68:.1f}" dy="{size * 0.28:.1f}" style="font-style:normal">{html.escape(sub)}</tspan>'
    return out + "</text>"


def _arrowhead(x: float, y: float, angle: float, color: str, size: float = 9) -> str:
    a1, a2 = angle + math.radians(155), angle - math.radians(155)
    return (f'<path d="M{x:.1f} {y:.1f} L{x + size * math.cos(a1):.1f} {y + size * math.sin(a1):.1f} '
            f'L{x + size * math.cos(a2):.1f} {y + size * math.sin(a2):.1f} Z" fill="{color}"/>')


def render(spec: dict[str, Any]) -> str:
    """The SVG of a checked description (see check)."""
    elements = spec["elements"]
    pts = _extent(elements)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    pad = 58
    scale = (WIDTH - 2 * pad) / max(w, h * 1.0) if w >= h else (WIDTH * 0.8 - 2 * pad) / h
    height = int(h * scale + 2 * pad)
    width = int(w * scale + 2 * pad)

    def X(x: float) -> float:
        return pad + (x - x0) * scale

    def Y(y: float) -> float:
        return pad + (y1 - y) * scale

    def L(d: float) -> float:
        return d * scale

    regions = [p for el in elements if el["type"] == "region" for p in _extent([el])] or pts
    mid_x = (min(p[0] for p in regions) + max(p[0] for p in regions)) / 2
    mid_y = (min(p[1] for p in regions) + max(p[1] for p in regions)) / 2
    back, holes, front = [], [], []
    for el in elements:
        t = el["type"]
        if t == "region":
            fill = COLORS[el["material"]]
            s = el["shape"]
            if s == "circle":
                svg = (f'<circle cx="{X(el["center"][0]):.1f}" cy="{Y(el["center"][1]):.1f}" r="{L(el["r"]):.1f}" '
                       f'fill="{fill}" stroke="{STROKE}" stroke-width="2"/>')
            elif s == "ring":
                cx, cy, ro, ri = X(el["center"][0]), Y(el["center"][1]), L(el["r_outer"]), L(el["r_inner"])
                svg = (f'<path d="M{cx + ro:.1f} {cy:.1f} A{ro:.1f} {ro:.1f} 0 1 0 {cx - ro:.1f} {cy:.1f} '
                       f'A{ro:.1f} {ro:.1f} 0 1 0 {cx + ro:.1f} {cy:.1f} Z M{cx + ri:.1f} {cy:.1f} '
                       f'A{ri:.1f} {ri:.1f} 0 1 1 {cx - ri:.1f} {cy:.1f} A{ri:.1f} {ri:.1f} 0 1 1 {cx + ri:.1f} {cy:.1f} Z" '
                       f'fill="{fill}" fill-rule="evenodd" stroke="{STROKE}" stroke-width="2"/>')
            elif s == "rectangle":
                (x, y), rw, rh = el["corner"], el["width"], el["height"]
                svg = (f'<rect x="{X(x):.1f}" y="{Y(y + rh):.1f}" width="{L(rw):.1f}" height="{L(rh):.1f}" '
                       f'fill="{fill}" stroke="{STROKE}" stroke-width="2"/>')
            else:
                d = " ".join(f"{X(px):.1f},{Y(py):.1f}" for px, py in el["points"])
                svg = f'<polygon points="{d}" fill="{fill}" stroke="{STROKE}" stroke-width="2" stroke-linejoin="round"/>'
            (holes if el["material"] == "empty" else back).append(svg)
            if el.get("label"):
                lx, ly = _region_label_at(el)
                front.append(_label_svg(X(lx), Y(ly), el["label"], color="#3d4a63", size=15))
        elif t == "boundary":
            c = ACCENT["boundary"]
            dash = BOUNDARY_DASH[el.get("style", "wall")]
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            if "from" in el:
                (ax, ay), (bx, by) = el["from"], el["to"]
                front.append(f'<line x1="{X(ax):.1f}" y1="{Y(ay):.1f}" x2="{X(bx):.1f}" y2="{Y(by):.1f}" '
                             f'stroke="{c}" stroke-width="4"{dash_attr} stroke-linecap="round"/>')
                mx, my = (ax + bx) / 2, (ay + by) / 2
                nx, ny = -(by - ay), (bx - ax)
            else:
                (cx, cy), r, a, b = el["center"], el["r"], math.radians(el["start"]), math.radians(el["end"])
                large = 1 if (el["end"] - el["start"]) % 360 > 180 else 0
                front.append(f'<path d="M{X(cx + r * math.cos(a)):.1f} {Y(cy + r * math.sin(a)):.1f} '
                             f'A{L(r):.1f} {L(r):.1f} 0 {large} 0 {X(cx + r * math.cos(b)):.1f} {Y(cy + r * math.sin(b)):.1f}" '
                             f'fill="none" stroke="{c}" stroke-width="4"{dash_attr}/>')
                m = (a + b) / 2
                mx, my = cx + r * math.cos(m), cy + r * math.sin(m)
                nx, ny = math.cos(m), math.sin(m)
            if el.get("label"):
                n = math.hypot(nx, ny) or 1
                nx, ny = nx / n, ny / n
                if nx * (mx - mid_x) + ny * (my - mid_y) < 0:  # point away from the middle of the drawing
                    nx, ny = -nx, -ny
                anchor = "start" if nx > 0.5 else "end" if nx < -0.5 else "middle"
                front.append(_label_svg(X(mx) + 14 * nx, Y(my) - 16 * ny, el["label"], color=c, anchor=anchor,
                                        size=15))
        elif t == "radius":
            c = ACCENT["radius"]
            (cx, cy), r, a = el["center"], el["r"], math.radians(el.get("angle", 30))
            ex, ey = cx + r * math.cos(a), cy + r * math.sin(a)
            front.append(f'<circle cx="{X(cx):.1f}" cy="{Y(cy):.1f}" r="2.5" fill="{c}"/>')
            front.append(f'<line x1="{X(cx):.1f}" y1="{Y(cy):.1f}" x2="{X(ex):.1f}" y2="{Y(ey):.1f}" stroke="{c}" stroke-width="1.8"/>')
            front.append(_arrowhead(X(ex), Y(ey), math.atan2(Y(ey) - Y(cy), X(ex) - X(cx)), c))
            if el.get("label"):
                mx, my = X(cx) + 0.72 * (X(ex) - X(cx)), Y(cy) + 0.72 * (Y(ey) - Y(cy))
                front.append(_label_svg(mx - 14 * math.sin(a), my - 14 * math.cos(a), el["label"], color=c))
        elif t == "dimension":
            c = ACCENT["dimension"]
            (ax, ay), (bx, by) = el["from"], el["to"]
            off = float(el.get("offset", 0))
            length = math.hypot(bx - ax, by - ay)
            nx, ny = -(by - ay) / length, (bx - ax) / length  # left of from -> to
            p = (X(ax + off * nx), Y(ay + off * ny))
            q = (X(bx + off * nx), Y(by + off * ny))
            ang = math.atan2(q[1] - p[1], q[0] - p[0])
            if off:
                front += [f'<line x1="{X(ax):.1f}" y1="{Y(ay):.1f}" x2="{p[0]:.1f}" y2="{p[1]:.1f}" stroke="{c}" stroke-width="1" stroke-dasharray="3 3"/>',
                          f'<line x1="{X(bx):.1f}" y1="{Y(by):.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{c}" stroke-width="1" stroke-dasharray="3 3"/>']
            front.append(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{c}" stroke-width="1.6"/>')
            front += [_arrowhead(*q, ang, c), _arrowhead(*p, ang + math.pi, c)]
            if el.get("label"):
                side = 1 if off >= 0 else -1  # the label on the far side of the line
                mx, my = (p[0] + q[0]) / 2 + 14 * side * nx, (p[1] + q[1]) / 2 - 14 * side * ny
                front.append(_label_svg(mx, my, el["label"], color=c))
        elif t == "rotation":
            c = ACCENT["rotation"]
            (cx, cy), r = el["center"], el["r"]
            rr = L(r) + 12
            mid = math.radians(el.get("angle", 45))
            a, b = mid - math.radians(35), mid + math.radians(35)
            ccw = el.get("direction", "ccw") == "ccw"
            sx, sy = X(cx) + rr * math.cos(a), Y(cy) - rr * math.sin(a)
            ex, ey = X(cx) + rr * math.cos(b), Y(cy) - rr * math.sin(b)
            if not ccw:
                sx, sy, ex, ey = ex, ey, sx, sy
            sweep = 0 if ccw else 1
            front.append(f'<path d="M{sx:.1f} {sy:.1f} A{rr:.1f} {rr:.1f} 0 0 {sweep} {ex:.1f} {ey:.1f}" fill="none" stroke="{c}" stroke-width="2.4"/>')
            end = b if ccw else a
            tangent = math.atan2(-math.cos(end), -math.sin(end)) if ccw else math.atan2(math.cos(end), math.sin(end))
            front.append(_arrowhead(ex, ey, tangent, c, 11))
            if el.get("label"):
                front.append(_label_svg(X(cx) + (rr + 16) * math.cos(mid), Y(cy) - (rr + 16) * math.sin(mid), el["label"], color=c))
        elif t == "arrow":
            c = ACCENT["arrow"]
            (ax, ay), (bx, by) = el["from"], el["to"]
            ang = math.atan2(Y(by) - Y(ay), X(bx) - X(ax))
            front.append(f'<line x1="{X(ax):.1f}" y1="{Y(ay):.1f}" x2="{X(bx):.1f}" y2="{Y(by):.1f}" stroke="{c}" stroke-width="2.2"/>')
            front.append(_arrowhead(X(bx), Y(by), ang, c, 11))
            if el.get("label"):
                front.append(_label_svg(X(bx) + 18 * math.cos(ang), Y(by) + 18 * math.sin(ang) - 2, el["label"], color=c,
                                        anchor="start" if math.cos(ang) > 0.5 else "end" if math.cos(ang) < -0.5 else "middle"))
        elif t == "point":
            c = ACCENT["point"]
            px, py = X(el["at"][0]), Y(el["at"][1])
            front.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{c}" stroke="#fff" stroke-width="1.5"/>')
            if el.get("label"):
                front.append(_label_svg(px + 12, py - 12, el["label"], color=c, anchor="start"))
        elif t == "axes":
            (ox, oy), n = el["origin"], el.get("length", 1)
            labels = el.get("labels", ["x", "y"])
            for (dx, dy), lab in (((n, 0), labels[0]), ((0, n), labels[1])):
                ang = math.atan2(Y(oy + dy) - Y(oy), X(ox + dx) - X(ox))
                front.append(f'<line x1="{X(ox):.1f}" y1="{Y(oy):.1f}" x2="{X(ox + dx):.1f}" y2="{Y(oy + dy):.1f}" stroke="#5a6476" stroke-width="1.4"/>')
                front.append(_arrowhead(X(ox + dx), Y(oy + dy), ang, "#5a6476", 8))
                front.append(_label_svg(X(ox + dx) + (12 if dx else -10), Y(oy + dy) + (0 if dx else 2), lab,
                                        color="#5a6476", size=15, anchor="start" if dx else "end"))
    title = html.escape(spec.get("title") or "Geometry of the benchmark")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'font-family="\'STIX Two Text\', \'Times New Roman\', serif" role="img" aria-label="{title}">'
            f'<title>{title}</title><rect width="100%" height="100%" fill="#ffffff"/>'
            + "".join(back) + "".join(holes) + "".join(front) + "</svg>\n")


def _region_label_at(el: dict[str, Any]) -> tuple[float, float]:
    s = el["shape"]
    if s == "ring":
        (cx, cy) = el["center"]
        r = (el["r_inner"] + el["r_outer"]) / 2
        return cx - r * math.cos(math.radians(30)), cy - r * math.sin(math.radians(30))
    if s == "circle":
        return tuple(el["center"])
    if s == "rectangle":
        (x, y) = el["corner"]
        return x + el["width"] * 0.62, y + el["height"] * 0.5
    xs, ys = zip(*el["points"])
    return sum(xs) / len(xs), sum(ys) / len(ys)


def checked_lengths(spec: dict[str, Any], values: dict[str, float]) -> list[str]:
    """The labels of the radii and dimensions whose length was checked
    against a value of the metadata (and matched it: check() refuses the
    rest). A drawing without any is drawn to a guessed scale."""
    return [el["label"] for el in spec.get("elements", [])
            if el.get("label") and _labelled_length(el) is not None and values.get(token(el["label"]))]


def draw(spec: Any, *, context: str = "", values: dict[str, float] | None = None) -> tuple[dict[str, Any], str]:
    """Check a description against the metadata and draw it: (clean description, SVG)."""
    clean = check(spec, context=context, values=values)
    return clean, render(clean)
