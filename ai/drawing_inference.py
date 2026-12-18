# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
ai.drawing_inference

Asks the LLM for a drawing description of the benchmark's geometry
(metadata/drawing.py): shapes, dimensions and labels, in the benchmark's
own units, from the metadata and the code that builds the mesh. The answer
is checked against the metadata before it counts -- a label the metadata
does not name, or a length that disagrees with its value, makes the LLM try
again -- and benchmantic draws the SVG itself.
"""

from __future__ import annotations

import json
from typing import Any

from ai.inference import (
    CHARS_PER_TOKEN_ESTIMATE, DEFAULT_TPM_BUDGET, PROVIDER_CONFIG, _query_llm_json_array,
    estimate_request_tokens,
)
from metadata import drawing

SYSTEM_PROMPT = """You draw the geometry of simulation benchmarks as a schematic, \
for a model validation platform. You do not make a picture: you write a small \
JSON drawing description, which is drawn by a program. Draw the 2D cross-section \
or the domain the simulation solves on, to scale, with the quantities, boundaries \
and loads that define the problem.

Rules:
- Coordinates and sizes in the benchmark's own units, y upwards; use the values \
the metadata and the code give (e.g. a radius of 2 if R_2 = 2).
- Every label must be a symbol or word that appears in the metadata or the code \
(R_1, \\\\Omega_1, \\\\sigma_0, L, a, A, symmetry, wall, inflow, ...). Write symbols \
LaTeX-like: R_1, \\\\Gamma_L, \\\\Omega_1.
- Draw a symmetric part only if the simulation models only that part.
- Keep it simple: the domain, solid parts, holes, the defining dimensions, \
moving walls, loads, inflow/outflow, symmetry lines, points where values are read. \
At most 40 elements.
- Never invent a quantity the benchmark does not have.

Answer with a JSON array of exactly one object:
[{"drawing": {"title": "...", "elements": [...]}, "confidence": 0.0-1.0, "explanation": "..."}]

Element types (all coordinates [x, y]):
  {"type": "region", "shape": "circle", "center": [x, y], "r": r, "material": "fluid|solid|empty|domain", "label": optional}
  {"type": "region", "shape": "ring", "center": [x, y], "r_inner": r1, "r_outer": r2, "material": ...}
  {"type": "region", "shape": "rectangle", "corner": [x, y], "width": w, "height": h, "material": ...}
  {"type": "region", "shape": "polygon", "points": [[x, y], ...], "material": ...}   (an arc: several points)
    material "empty" is a hole, drawn over the other regions
  {"type": "radius", "center": [x, y], "r": r, "angle": degrees, "label": "R_1"}
  {"type": "dimension", "from": [x, y], "to": [x, y], "offset": distance to the left of from->to, "label": "L"}
  {"type": "rotation", "center": [x, y], "r": r, "angle": degrees, "direction": "ccw|cw", "label": "\\\\Omega_1"}
  {"type": "arrow", "from": [x, y], "to": [x, y], "label": optional}        (load, inflow, velocity)
  {"type": "boundary", "from": [x, y], "to": [x, y], "style": "wall|symmetry|load|inflow|outflow|free", "label": optional}
  {"type": "boundary", "center": [x, y], "r": r, "start": degrees, "end": degrees, "style": ..., "label": optional}
  {"type": "point", "at": [x, y], "label": "A"}
  {"type": "axes", "origin": [x, y], "length": l, "labels": ["x", "y"]}
"""


def context_text(bench: dict[str, Any], docs: str = "") -> str:
    """The metadata as text: what the labels may name and where the values come from."""
    parts = []
    for key in ("title", "summary", "source_description", "domain", "dimension", "regime", "boundary_conditions",
                "geometry_caption", "governing_equations", "configuration_notes"):
        value = bench.get(key)
        if value not in (None, "", []) and not (isinstance(value, str) and value.startswith("‹")):
            parts.append(f"{key}: {json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value}")
    rows = bench.get("domain_quantities")
    if isinstance(rows, list):
        parts.append("domain_quantities: " + json.dumps(rows, ensure_ascii=False))
    for key in ("model_parameters", "numerical_parameters", "metrics"):
        rows = bench.get(key)
        if isinstance(rows, list):
            parts.append(f"{key}: " + ", ".join(str(r.get("name")) for r in rows if isinstance(r, dict)))
    if docs:
        parts.append("documentation:\n" + docs)
    return "\n".join(parts)


def values_of(bench: dict[str, Any], docs: str = "") -> dict[str, float]:
    rows = bench.get("domain_quantities") if isinstance(bench.get("domain_quantities"), list) else []
    return drawing.known_values(rows, docs + "\n" + str(bench.get("source_description") or ""))


def propose(bench: dict[str, Any], *, docs: str = "", code: str = "", provider: str, model: str | None = None,
            verbose: bool = False, debug: bool = False, tpm_budget: int = DEFAULT_TPM_BUDGET,
            allow_model_fallback: bool = True) -> dict[str, Any]:
    """{drawing, svg, confidence, explanation}: a checked description and its SVG."""
    context = context_text(bench, docs)
    values = values_of(bench, docs)
    if tpm_budget == DEFAULT_TPM_BUDGET:
        tpm_budget = int(PROVIDER_CONFIG.get(provider, {}).get("tpm_budget") or tpm_budget)

    def prompt(code_text: str) -> str:
        return (f"Benchmark metadata:\n{context}\n\n"
                + (f"Code that builds the mesh and sets the parameters:\n{code_text}\n\n" if code_text else "")
                + "Write the drawing description.")

    room = int((tpm_budget * 0.9 - estimate_request_tokens(SYSTEM_PROMPT, prompt(""), 1)) * CHARS_PER_TOKEN_ESTIMATE)
    if len(code) > room:
        code = code[: max(0, room)] if room > 1500 else ""

    def validator(data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise ValueError("expected [{drawing, confidence, explanation}]")
        item = data[0]
        try:
            clean, svg = drawing.draw(item.get("drawing"), context=context + "\n" + code, values=values)
        except drawing.DrawingError as exc:
            raise ValueError(f"the drawing does not fit the metadata: {exc}") from exc
        try:
            confidence = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
        except (TypeError, ValueError):
            confidence = 0.5
        return [{"drawing": clean, "svg": svg, "confidence": confidence,
                 "explanation": str(item.get("explanation") or "").strip()}]

    return _query_llm_json_array(
        provider=provider, model=model, system_prompt=SYSTEM_PROMPT, prompt=prompt(code), item_count=1,
        item_label="drawing", validator=validator, retries=3, retry_delay=2.0, verbose=verbose, debug=debug,
        tpm_budget=tpm_budget, allow_model_fallback=allow_model_fallback,
    )[0]
