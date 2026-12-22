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
    note       at, text, optional anchor start | middle | end  -- a short grey note (a boundary condition)
    mesh       center, r_inner, r_outer, radial, angular (a ring) or corner, width, height, nx, ny
               -- faint lines that suggest the mesh

A label is a symbol, optionally with its value: "\\omega_1 = 100 rad/s",
"r_0 = 1 m". The value must be one the metadata gives (for a radius or a
dimension: its drawn length).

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

BACKGROUND = "#f3f5f9"
COLORS = {"fluid": "#d6e6f7", "solid": "#e8ecf3", "empty": BACKGROUND, "domain": "#e3ecf7"}
STROKE = "#0b1452"
NOTE = "#6b7280"
MESH = "#bcd1e9"
ACCENT = {"rotation": "#3a6fb0", "arrow": "#b4321e", "point": "#792182", "dimension": STROKE,
          "radius": STROKE, "boundary": "#0f7b8a"}
FONT = "'IBM Plex Sans', 'Helvetica Neue', Arial, sans-serif"
MAX_MESH_LINES = 32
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


_UNI_TO_NAME_CS = {v: k for k, v in GREEK.items()}


def token_cs(text: str) -> str:
    """Like token, but keeping upper and lower case: R_1 and r_1 are different symbols."""
    text = str(text).translate(_SUBSCRIPTS)
    text = "".join(_UNI_TO_NAME_CS.get(ch, ch) for ch in text)
    return re.sub(r"[\\{}_$\s^]", "", text)


_LABEL = re.compile(r"^\s*(?P<sym>[^=]+?)\s*=\s*(?P<num>-?\d+(?:[.,]\d+)?(?:[eE]-?\d+)?)\s*(?P<unit>[^=]*)$")


_POLAR = re.compile(r"polar|cylindrical coordinates|\(\s*r\s*,\s*\\?(theta|θ|phi|φ)\s*\)|"
                    r"radial(ly)?(?![a-z]).{0,80}(?<![A-Za-z])angular|angular(?![a-z]).{0,80}(?<![A-Za-z])radial", re.I | re.S)


def uses_polar_coordinates(context: str) -> bool:
    """Does the metadata solve in polar (or cylindrical) coordinates -- radial and angular directions?"""
    return bool(_POLAR.search(context or ""))


def split_label(label: str) -> tuple[str, float | None, str]:
    """(symbol, value or None, unit) of a label: "\\omega_1 = 100 rad/s"."""
    m = _LABEL.match(label or "")
    if not m:
        return (label or "").strip(), None, ""
    return m.group("sym").strip(), float(m.group("num").replace(",", ".")), m.group("unit").strip()


def numbers_in(text: str) -> set[float]:
    return {float(n.replace(",", ".")) for n in re.findall(r"(?<![A-Za-z_\\])-?\d+(?:[.,]\d+)?(?:[eE]-?\d+)?", text or "")
            if _is_float(n)}


def _is_float(n: str) -> bool:
    try:
        float(n.replace(",", "."))
        return True
    except ValueError:
        return False


def value_for(values: dict[str, float], sym: str) -> float | None:
    """The metadata's value of a symbol: exact case first (R_1 is not r_1),
    else a match ignoring case when only one symbol matches (Omega1 in the code, \\omega_1 in the text)."""
    key = token_cs(sym)
    if key in values:
        return values[key]
    main = re.match(r"[A-Za-z]*", key).group(0)
    if len(main) <= 2:
        return None  # R_1 and r_1 are different symbols
    same = {v for k, v in values.items() if k.lower() == key.lower()}
    return same.pop() if len(same) == 1 else None


_GREEK_WORDS = "|".join(sorted(GREEK, key=len, reverse=True))
_SYMBOL = re.compile(
    r"(?<![A-Za-z\\])(\\?(?:" + _GREEK_WORDS + r")(?:_\{?[A-Za-z0-9,]{1,4}\}?)?"
    r"|[A-Za-z]{1,2}(?:_\{?[A-Za-z0-9,]{1,4}\}?|[0-9]{1,2})"
    r"|[Α-Ωα-ω](?:[₀-₉0-9]+|_\{?[A-Za-z0-9,]{1,4}\}?)?)(?![A-Za-z])")


def symbols_in(text: str, limit: int = 40) -> list[str]:
    """The symbols a text uses, as it writes them: r0, R_1, \\Omega_1, omega, Ω₁."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _SYMBOL.finditer(text or ""):
        sym = m.group(1)
        key = token_cs(sym)
        if key and key not in seen:
            seen.add(key)
            out.append(sym)
        if len(out) >= limit:
            break
    return out


def _context_tokens(context: str) -> set[str]:
    words = set()
    for raw in re.findall(r"\\?[A-Za-zΑ-Ωα-ω]+(?:_\{?[A-Za-z0-9,\\]+\}?|[₀-₉]+|[0-9]{1,2}(?![0-9]))?", context):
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
                out.setdefault(token_cs(sym), value)
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.strip().startswith("|") else []
        if len(cells) < 2:
            continue
        syms = [c for c in cells if re.fullmatch(r"\$?\\?[A-Za-zΑ-Ωα-ω]+(?:_\{?[A-Za-z0-9]+\}?|[₀-₉]+)?\$?", c)]
        nums = [number(c) for c in cells if number(c) is not None and re.match(r"^-?[\d.,]+(\s|$)", c)]
        if syms and nums:
            out.setdefault(token_cs(syms[0]), nums[0])
    # parameters in the code and its input files: "Problem.Omega1": 100.0, Omega1 = 100, Radius1 = 1
    for name, num in re.findall(r"(?:[A-Za-z]+\.)?\b([A-Za-z]{1,8}[0-9]{1,2})\"?\s*[:=]\s*(-?\d+(?:\.\d+)?)\b", text):
        main = re.match(r"[A-Za-z]+", name).group(0)
        if len(main) <= 2 or main.lower() in GREEK_LOWER:
            out.setdefault(token_cs(name), float(num))
    return out


GREEK_LOWER = {k.lower() for k in GREEK}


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
    "note": ("at", "text"), "mesh": (),
}
_NOTE_WORDS = {"and", "or", "at", "on", "of", "the", "a", "with", "is", "fixed", "at rest", "rest", "no", "slip"}


def check(spec: Any, *, context: str = "", values: dict[str, float] | None = None) -> dict[str, Any]:
    """The description, cleaned; DrawingError listing every problem."""
    problems: list[str] = []
    if not isinstance(spec, dict) or not isinstance(spec.get("elements"), list):
        raise DrawingError('expected {"elements": [...]}')
    elements = spec["elements"]
    if not elements or len(elements) > MAX_ELEMENTS:
        raise DrawingError(f"expected 1 to {MAX_ELEMENTS} elements")
    tokens = _context_tokens(context) if context else None
    known_numbers = numbers_in(context) if context else None
    polar = uses_polar_coordinates(context)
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
            elif t == "note":
                _pt(el["at"])
                if not isinstance(el["text"], str) or not el["text"].strip() or len(el["text"]) > 60:
                    raise ValueError("text must be a short text (at most 60 characters)")
                if el.get("anchor", "middle") not in ("start", "middle", "end"):
                    raise ValueError("anchor must be start, middle or end")
                if tokens is not None:
                    for piece in re.split(r"\s*[,;]\s*", el["text"].strip()):
                        sym, num, unit = split_label(piece)
                        words = [w for w in re.split(r"[\s/()=-]+", f"{sym} {unit}") if w]
                        unknown = [w for w in words if w.lower() not in _NOTE_WORDS
                                   and not label_known(w, tokens) and not re.fullmatch(r"[\d.]+", w)]
                        if unknown:
                            raise ValueError(f"text names what the metadata does not: {', '.join(unknown)}")
                        if num is not None and known_numbers is not None and num not in known_numbers:
                            raise ValueError(f"{piece!r}: the metadata gives no value {num:g}")
            elif t == "mesh":
                if "center" in el:
                    _pt(el["center"])
                    if not 0 <= _num(el.get("r_inner", 0)) < _num(el["r_outer"]):
                        raise ValueError("needs 0 <= r_inner < r_outer")
                    counts = (el.get("radial", 6), el.get("angular", 8))
                else:
                    _pt(el["corner"])
                    if _num(el["width"]) <= 0 or _num(el["height"]) <= 0:
                        raise ValueError("width and height must be > 0")
                    counts = (el.get("nx", 8), el.get("ny", 8))
                if not all(isinstance(n, int) and 1 <= n <= 400 for n in counts):
                    raise ValueError("the numbers of cells must be whole numbers from 1 to 400")
        except (KeyError, TypeError) as exc:
            problems.append(f"{where}: missing or not a number: {exc}" if isinstance(exc, KeyError)
                            else f"{where}: a coordinate or size is not a number")
            continue
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
            continue
        label = el.get("label")
        if label is not None:
            if not isinstance(label, str) or not label.strip() or len(label) > 40:
                problems.append(f"{where}: label must be a short text")
                continue
            sym, num, unit = split_label(label)
            if tokens is not None and not label_known(sym, tokens):
                problems.append(f"{where}: label {sym!r} is not something the metadata names")
            if tokens is not None and unit and not label_known(unit, tokens):
                problems.append(f"{where}: unit {unit!r} is not one the metadata uses")
            length = _labelled_length(el)
            expected = value_for(values, sym)
            if length is not None and expected is not None and expected > 0 \
                    and abs(length - expected) > TOLERANCE * expected:
                problems.append(f"{where}: {sym} is drawn {length:g} long, but the metadata says {expected:g}")
            if num is not None:
                if length is not None and abs(length - num) > TOLERANCE * max(abs(num), 1e-12):
                    problems.append(f"{where}: {sym} = {num:g} is drawn {length:g} long")
                elif expected is not None and abs(num - expected) > TOLERANCE * max(abs(expected), 1e-12):
                    problems.append(f"{where}: {sym} = {num:g}, but the metadata says {expected:g}")
                elif expected is None and known_numbers is not None and num not in known_numbers:
                    problems.append(f"{where}: {sym} = {num:g} -- the metadata gives no value {num:g}")
        if t == "axes":
            if polar:
                continue  # x-y axes do not belong in a problem solved in polar coordinates: left out
            labels = el.get("labels", ["x", "y"])
            if not (isinstance(labels, list) and len(labels) == 2 and all(isinstance(x, str) for x in labels)):
                problems.append(f"{where}: labels must be two texts")
            elif tokens is not None and not all(label_known(x, tokens) for x in labels):
                problems.append(f"{where}: axis labels {labels} are not coordinates the metadata names")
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
        elif t in ("point", "note"):
            pts.append(tuple(el["at"]))
        elif t == "mesh":
            if "center" in el:
                (cx, cy), r = el["center"], el["r_outer"]
                pts += [(cx - r, cy - r), (cx + r, cy + r)]
            else:
                (x, y), w, h = el["corner"], el["width"], el["height"]
                pts += [(x, y), (x + w, y + h)]
        elif t == "axes":
            (x, y), n = el["origin"], el.get("length", 1)
            pts += [(x, y), (x + n, y + n)]
    return pts


# --------------------------------------------------------------------------
# drawing


def _runs(text: str) -> list[tuple[str, bool]]:
    """Text and subscript runs of a symbol written LaTeX-like or plainly:
    "\\omega_1" -> ω, 1(sub); "r_{out}" -> r, out(sub); "r0" -> r, 0(sub); "Ω₁" -> Ω, 1(sub)."""
    text = text.replace("$", "")
    text = re.sub(r"\\([A-Za-z]+)", lambda m: GREEK.get(m.group(1), m.group(1)), text)
    text = re.sub(r"\b(" + "|".join(sorted(GREEK, key=len, reverse=True)) + r")(?=_|\d|\b)",
                  lambda m: GREEK[m.group(1)], text)
    pattern = re.compile(r"_\{([^}]*)\}|_([A-Za-z0-9,]+)|([₀-₉]+)|(?<=[A-Za-zΑ-Ωα-ω])(\d{1,2})(?![\d.])")
    runs: list[tuple[str, bool]] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], False))
        sub = next(g for g in m.groups() if g is not None)
        runs.append((sub.translate(_SUBSCRIPTS), True))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], False))
    return [(t.replace("\\", ""), sub) for t, sub in runs if t]


def _label_svg(x: float, y: float, label: str, *, color: str = STROKE, anchor: str = "middle",
               size: float = 17, bold: bool = False) -> str:
    """A label: its symbol with real subscripts, then " = value unit" if it has one."""
    sym, num, unit = split_label(label)
    runs = _runs(sym)
    if num is not None:
        runs.append((f" = {num:g}" + (f" {unit}" if unit else ""), False))
    weight = ' font-weight="600"' if bold else ""
    out = (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" dominant-baseline="middle" fill="{color}" '
           f'font-size="{size}"{weight} xml:space="preserve" stroke="#ffffff" stroke-opacity="0.85" '
           f'stroke-width="4" stroke-linejoin="round" paint-order="stroke">')
    shift = size * 0.3
    lowered = False
    for text, sub in runs:
        dy = (shift if sub and not lowered else -shift if lowered and not sub else 0)
        lowered = sub
        size_attr = f' font-size="{size * 0.62:.1f}"' if sub else ""
        out += f'<tspan dy="{dy:.1f}"{size_attr}>{html.escape(text)}</tspan>' if (dy or sub) else html.escape(text)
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
    pad = 72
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
    back, holes, front, meshes, edges = [], [], [], [], []
    circles = []  # (x, y, r) in pixels: circles and the inner edges of rings
    for el in elements:
        if el["type"] == "region" and el["shape"] in ("circle", "ring"):
            r = el["r"] if el["shape"] == "circle" else el["r_inner"]
            circles.append((X(el["center"][0]), Y(el["center"][1]), L(r)))

    def text_width(text: str, size: float) -> float:
        sym, num, unit = split_label(text)
        n = len("".join(t for t, _ in _runs(sym))) + (len(f" = {num:g} {unit}") if num is not None else 0)
        return n * size * 0.5

    def fit_beside(x: float, y: float, text: str, size: float, r_line: float) -> tuple[float, float]:
        """A radius label whose line lies in a circle: kept inside that circle, smaller if needed."""
        inside = [c for c in circles if c[2] >= r_line * 0.98 and math.hypot(x - c[0], y - c[1]) < c[2] * 0.95]
        if not inside:
            return x, size
        cx, cy, r = min(inside, key=lambda c: c[2])
        half = math.sqrt(max(r * r - (y - cy) ** 2, 0)) - 6
        width = text_width(text, size)
        if width > 2 * half > 0:
            size, width = max(9.0, size * 2 * half / width), 2 * half
        lo, hi = cx - half + width / 2, cx + half - width / 2
        return min(max(x, lo), hi), size

    def fit(x: float, y: float, text: str, size: float, anchor: str) -> tuple[float, float, str]:
        """A text that starts in a circle stays in it: centred in the circle, smaller if needed."""
        inside = [c for c in circles if math.hypot(x - c[0], y - c[1]) < c[2] * 0.95]
        if not inside:
            return x, size, anchor
        cx, cy, r = min(inside, key=lambda c: c[2])
        half = math.sqrt(max(r * r - (y - cy) ** 2, 0)) - 6
        sym, num, unit = split_label(text)
        n = len("".join(t for t, _ in _runs(sym))) + (len(f" = {num:g} {unit}") if num is not None else 0)
        width = n * size * 0.5
        if width > 2 * half > 0:
            size = max(9.0, size * 2 * half / width)
        return cx, size, "middle"

    texts: list[dict[str, Any]] = []
    obstacles: list[tuple[float, float, float, float]] = []  # arrows the texts must not cover
    prio = [2]

    def put(x: float, y: float, label: str, **kw: Any) -> None:
        texts.append({"x": x, "y": y, "label": label, "kw": kw, "prio": prio[0], "order": len(texts)})

    for el in elements:
        t = el["type"]
        prio[0] = PRIORITY.get(t, 2)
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
            # a circle that is a ring's inner edge gets no outline of its own: the ring draws it
            inner_edge = s == "circle" and any(
                o.get("shape") == "ring" and o.get("center") == el["center"] and abs(o.get("r_inner", -1) - el["r"]) < 1e-9
                for o in elements if o.get("type") == "region")
            svg = svg.replace('stroke-width="2"', 'stroke-width="0"' if inner_edge else 'stroke-width="3.5"')
            (holes if el["material"] == "empty" else back).append(svg)
            if not inner_edge:
                edges.append(re.sub(r'fill="[^"]*"', 'fill="none"', svg, count=1))
            if el.get("label"):
                lx, ly = _region_label_at(el)
                put(X(lx), Y(ly), el["label"], color=NOTE, size=15)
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
                put(X(mx) + 14 * nx, Y(my) - 16 * ny, el["label"], color=c, anchor=anchor,
                                        size=15)
        elif t == "radius":
            c = ACCENT["radius"]
            (cx, cy), r, a = el["center"], el["r"], math.radians(el.get("angle", 30))
            ex, ey = cx + r * math.cos(a), cy + r * math.sin(a)
            front.append(f'<line x1="{X(cx):.1f}" y1="{Y(cy):.1f}" x2="{X(ex):.1f}" y2="{Y(ey):.1f}" stroke="{c}" '
                         f'stroke-width="2" stroke-dasharray="6 5"/>')
            if el.get("label"):
                nx, ny = -math.sin(a), -math.cos(a)  # beside the line, on screen
                if ny > 0.2:
                    nx, ny = -nx, -ny  # above the line, or to its side
                inner = any(c[2] >= L(r) * 0.98 and math.hypot(X(cx) - c[0], Y(cy) - c[1]) < 1 for c in circles)
                f = 0.5 if inner else 0.8
                mx, my = X(cx) + f * (X(ex) - X(cx)), Y(cy) + f * (Y(ey) - Y(cy))
                size = 18
                tw = text_width(el["label"], size)
                lx, ly = mx + (12 + tw / 2) * nx, my + 14 * ny
                if inner:
                    lx, size = fit_beside(lx, ly, el["label"], size, L(r))
                put(lx, ly, el["label"], color=c, size=size, anchor="middle")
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
                put(mx, my, el["label"], color=c)
        elif t == "rotation":
            c = ACCENT["rotation"]
            (cx, cy), r = el["center"], el["r"]
            rr = 0.62 * L(r)
            mid = math.radians(el.get("angle", 90))
            a, b = mid - math.radians(65), mid + math.radians(65)
            ccw = el.get("direction", "ccw") == "ccw"
            sx, sy = X(cx) + rr * math.cos(a), Y(cy) - rr * math.sin(a)
            ex, ey = X(cx) + rr * math.cos(b), Y(cy) - rr * math.sin(b)
            if not ccw:
                sx, sy, ex, ey = ex, ey, sx, sy
            sweep = 0 if ccw else 1
            front.append(f'<path d="M{sx:.1f} {sy:.1f} A{rr:.1f} {rr:.1f} 0 0 {sweep} {ex:.1f} {ey:.1f}" fill="none" '
                         f'stroke="{c}" stroke-width="3.5" stroke-linecap="round"/>')
            end = b if ccw else a
            tangent = math.atan2(-math.cos(end), -math.sin(end)) if ccw else math.atan2(math.cos(end), math.sin(end))
            front.append(_arrowhead(ex, ey, tangent, c, 12))
            if el.get("label"):
                # the label starts at the centre, under the arc; the placing moves it off the arc
                lx, ly = X(cx), Y(cy)
                lx, size, anchor = fit(lx, ly, el["label"], 17, "middle")
                put(lx, ly, el["label"], color=STROKE, size=size, bold=True, anchor=anchor)
            xs_ = [sx, ex] + [X(cx) + rr * math.cos(a + (b - a) * i / 8) for i in range(9)]
            ys_ = [sy, ey] + [Y(cy) - rr * math.sin(a + (b - a) * i / 8) for i in range(9)]
            obstacles.append((min(xs_) - 6, min(ys_) - 6, max(xs_) + 6, max(ys_) + 6))
        elif t == "arrow":
            c = ACCENT["arrow"]
            (ax, ay), (bx, by) = el["from"], el["to"]
            ang = math.atan2(Y(by) - Y(ay), X(bx) - X(ax))
            front.append(f'<line x1="{X(ax):.1f}" y1="{Y(ay):.1f}" x2="{X(bx):.1f}" y2="{Y(by):.1f}" stroke="{c}" stroke-width="2.2"/>')
            front.append(_arrowhead(X(bx), Y(by), ang, c, 11))
            if el.get("label"):
                put(X(bx) + 18 * math.cos(ang), Y(by) + 18 * math.sin(ang) - 2, el["label"], color=c,
                                        anchor="start" if math.cos(ang) > 0.5 else "end" if math.cos(ang) < -0.5 else "middle")
        elif t == "point":
            c = ACCENT["point"]
            px, py = X(el["at"][0]), Y(el["at"][1])
            front.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{c}" stroke="#fff" stroke-width="1.5"/>')
            if el.get("label"):
                put(px + 12, py - 12, el["label"], color=c, anchor="start")
        elif t == "note":
            nx_, size, anchor = fit(X(el["at"][0]), Y(el["at"][1]), el["text"], 15, el.get("anchor", "middle"))
            put(nx_, Y(el["at"][1]), el["text"], color=NOTE, size=size, anchor=anchor)
        elif t == "mesh":
            line = f'stroke="{MESH}" stroke-width="1.2" fill="none"'
            if "center" in el:
                cx, cy = X(el["center"][0]), Y(el["center"][1])
                ri, ro = L(el.get("r_inner", 0)), L(el["r_outer"])
                n_r = min(el.get("radial", 6), 10)
                n_a = min(el.get("angular", 8), 24)
                for i in range(1, n_r):
                    meshes.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{ri + (ro - ri) * i / n_r:.1f}" {line}/>')
                for j in range(n_a):
                    t_ = 2 * math.pi * j / n_a
                    meshes.append(f'<line x1="{cx + ri * math.cos(t_):.1f}" y1="{cy - ri * math.sin(t_):.1f}" '
                                  f'x2="{cx + ro * math.cos(t_):.1f}" y2="{cy - ro * math.sin(t_):.1f}" {line}/>')
            else:
                (x, y), w_, h_ = el["corner"], el["width"], el["height"]
                nx_, ny_ = min(el.get("nx", 8), 16), min(el.get("ny", 8), 16)
                for i in range(1, nx_):
                    meshes.append(f'<line x1="{X(x + w_ * i / nx_):.1f}" y1="{Y(y):.1f}" x2="{X(x + w_ * i / nx_):.1f}" '
                                  f'y2="{Y(y + h_):.1f}" {line}/>')
                for j in range(1, ny_):
                    meshes.append(f'<line x1="{X(x):.1f}" y1="{Y(y + h_ * j / ny_):.1f}" x2="{X(x + w_):.1f}" '
                                  f'y2="{Y(y + h_ * j / ny_):.1f}" {line}/>')
        elif t == "axes":
            (ox, oy), n = el["origin"], el.get("length", 1)
            labels = el.get("labels", ["x", "y"])
            for (dx, dy), lab in (((n, 0), labels[0]), ((0, n), labels[1])):
                ang = math.atan2(Y(oy + dy) - Y(oy), X(ox + dx) - X(ox))
                front.append(f'<line x1="{X(ox):.1f}" y1="{Y(oy):.1f}" x2="{X(ox + dx):.1f}" y2="{Y(oy + dy):.1f}" stroke="#5a6476" stroke-width="1.4"/>')
                front.append(_arrowhead(X(ox + dx), Y(oy + dy), ang, "#5a6476", 8))
                put(X(ox + dx) + (12 if dx else -10), Y(oy + dy) + (0 if dx else 2), lab,
                                        color="#5a6476", size=15, anchor="start" if dx else "end")
    front += _place_texts(texts, circles, obstacles)
    title = html.escape(spec.get("title") or "Geometry of the benchmark")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'font-family="{html.escape(FONT)}" role="img" aria-label="{title}">'
            f'<title>{title}</title><rect width="100%" height="100%" rx="14" fill="{BACKGROUND}"/>'
            + "".join(back) + "".join(meshes) + "".join(holes) + "".join(edges) + "".join(front) + "</svg>\n")


PRIORITY = {"rotation": 0, "note": 1, "radius": 2, "dimension": 2, "point": 2, "arrow": 2, "boundary": 2,
            "region": 4, "axes": 5}


def _text_box(item: dict[str, Any]) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) of a text, estimated from its length and size."""
    kw = item["kw"]
    size = kw.get("size", 17)
    sym, num, unit = split_label(item["label"])
    n = len("".join(t for t, _ in _runs(sym))) + (len(f" = {num:g} {unit}") if num is not None else 0)
    w = n * size * (0.56 if kw.get("bold") else 0.5)
    h = size * 1.15
    anchor = kw.get("anchor", "middle")
    left = item["x"] - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
    return left, item["y"] - h / 2, left + w, item["y"] + h / 2


def _overlap(a: tuple[float, ...], b: tuple[float, ...], gap: float = 2) -> bool:
    return a[0] < b[2] + gap and b[0] < a[2] + gap and a[1] < b[3] + gap and b[1] < a[3] + gap


def _overlap_area(a: tuple[float, ...], b: tuple[float, ...], gap: float = 2) -> float:
    w = min(a[2], b[2]) + gap - max(a[0], b[0])
    h = min(a[3], b[3]) + gap - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _place_texts(texts: list[dict[str, Any]], circles: list[tuple[float, float, float]],
                 obstacles: list[tuple[float, float, float, float]] = ()) -> list[str]:
    """Draw the texts so that none covers another: the more important first
    (rotations, then lengths, then notes, then materials); a text that would
    cover one already placed moves down or up by its height, and a text that
    starts inside a circle stays inside it (smaller if needed)."""
    placed: list[tuple[float, float, float, float]] = list(obstacles)
    out: list[str] = []
    for item in sorted(texts, key=lambda t: (t["prio"], t["order"])):
        x0, y0 = item["x"], item["y"]
        inside = [c for c in circles if math.hypot(x0 - c[0], y0 - c[1]) < c[2] * 0.95]
        circle = min(inside, key=lambda c: c[2]) if inside else None
        size0 = item["kw"].get("size", 17)
        h = size0 * 1.2
        best, least = None, None
        for k in [0] + [j * sign for j in range(1, 21) for sign in (1, -1)]:
            cand = dict(item, y=y0 + k * h / 3, kw=dict(item["kw"]))
            if circle:
                cx, cy, r = circle
                if abs(cand["y"] - cy) > r - h / 2 - 3:
                    continue
                half = math.sqrt(max(r * r - (cand["y"] - cy) ** 2, 0)) - 6
                box = _text_box(cand)
                if box[0] < cx - half or box[2] > cx + half:  # too wide here: smaller, then shift in
                    w = box[2] - box[0]
                    if w > 2 * half:
                        cand["kw"]["size"] = max(9.0, size0 * 2 * half / w)
                        box = _text_box(cand)
                        w = box[2] - box[0]
                    shift = max(cx - half - box[0], 0) - max(box[2] - (cx + half), 0)
                    cand["x"] += shift
            box = _text_box(cand)
            covered = sum(_overlap_area(box, p) for p in placed)
            if not covered:
                best = cand
                break
            if least is None or covered < least[0]:
                least = (covered, cand)
        best = best or (least[1] if least else item)
        placed.append(_text_box(best))
        out.append(_label_svg(best["x"], best["y"], best["label"], **best["kw"]))
    return out


def _region_label_at(el: dict[str, Any]) -> tuple[float, float]:
    s = el["shape"]
    if s == "ring":
        (cx, cy) = el["center"]
        r = (el["r_inner"] + el["r_outer"]) / 2  # in the middle of the annulus, lower right
        return cx + r * math.cos(math.radians(-45)), cy + r * math.sin(math.radians(-45))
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
    out = []
    for el in spec.get("elements", []):
        if el.get("label") and _labelled_length(el) is not None:
            sym, num, _ = split_label(el["label"])
            if value_for(values, sym) or num is not None:
                out.append(el["label"])
    return out


def draw(spec: Any, *, context: str = "", values: dict[str, float] | None = None) -> tuple[dict[str, Any], str]:
    """Check a description against the metadata and draw it: (clean description, SVG)."""
    clean = check(spec, context=context, values=values)
    return clean, render(clean)
