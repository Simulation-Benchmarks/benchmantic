#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
review_table.py

The one review of a benchmantic run: every answer of the LLM, and every field
still to fill in, as tables -- parameters, metrics, the parameter mapping, the
MaRDI links, the benchmark's platform fields, and each software's. Review them
in the browser or in Excel; a change goes into the files benchmantic keeps its
answers in, and the JSON files are rebuilt from them (no LLM call).

    python3 review_table.py open  outputs/dumux               # in the browser: edit, Save
    python3 review_table.py excel outputs/dumux               # writes outputs/dumux/review.xlsx
    python3 review_table.py apply outputs/dumux/review.xlsx   # after editing it in Excel / Numbers

workflow.py writes review.xlsx at the end of every run.

Where each table's edits go:
    Parameters, Metrics      .parameter_metadata_cache.json / .metric_metadata_cache.json
                             next to the implementation (the formula and ideal value
                             of a metric: the dataset file's platformMetadata)
    Parameter mapping        .parameter_mapping_cache.json
    Research problem         .semantic_links_cache.json
    Benchmark, Software, ... <name>_dataset.jsonld (platformMetadata)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ai import corrections as corrections_store  # noqa: E402
from ai import review as ai_review  # noqa: E402
from ai.cache import cache_path, load_cache, load_metric_cache, metric_cache_path  # noqa: E402
from metadata import platform  # noqa: E402

RUN_RECORD = ".benchmantic_run.json"
REBUILD_ENV = "BENCHMANTIC_REVIEW_REBUILD"
MAPPING_CACHE = ".parameter_mapping_cache.json"
LINKS_CACHE = ".semantic_links_cache.json"
QK_PREFIX = "http://qudt.org/vocab/quantitykind/"
LOW_CONFIDENCE = 0.7
DATATYPES = ["Integer", "Float", "Double", "String"]

# ---------------------------------------------------------------------------
# small helpers


def text(value: Any) -> str:
    """A value as the text of one cell: lists comma-separated, placeholders
    and None empty."""
    if value is None or platform.is_placeholder(value):
        return ""
    if isinstance(value, list):
        return ", ".join(text(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_run(output_dir: Path) -> dict[str, Any]:
    record = _json(output_dir / RUN_RECORD)
    if not record:
        raise SystemExit(f"Error: {output_dir / RUN_RECORD} not found -- run workflow.py first; "
                         "it records where the answers to review are kept.")
    return record


def _input_name(ini: list[str]) -> str:
    section, key = ini
    return f"{section}.{key}" if section else key


def _qk_short(qk: Any) -> str:
    return str(qk).removeprefix(QK_PREFIX) if qk else ""


def _check(confidence: Any, threshold: float, reviewed: bool = False) -> str:
    if reviewed or confidence is None:
        return ""
    try:
        c = float(confidence)
    except (TypeError, ValueError):
        return ""
    return f"⚠ {c:.0%}" if c < threshold else f"{c:.0%}"


PICTURE_SUFFIXES = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}


def _found_check(found: dict[str, Any]) -> str:
    """The Check cell of a looked-up value: where it is from, to confirm."""
    where = found.get("source", "lookup")
    if found.get("file"):
        where += f": {found['file']}"
    elif found.get("title"):
        where += f": {found['title']}"
    if found.get("checked"):
        where += f"; sizes: {found['checked']}"
    return f"⚠ check ({where})"


def _sentence(s: str) -> str:
    """`s` ending in a full stop and a space, ready for the next sentence."""
    s = (s or "").strip()
    return "" if not s else s + (" " if s[-1] in ".!?" else ". ")


def _configurations(benchmark: Path | None) -> list[dict[str, Any]]:
    """[{id, values: {parameter: value}}] of the benchmark description."""
    if benchmark is None or not benchmark.exists():
        return []
    src = platform.sources_from_files(benchmark)
    out = []
    for ref in platform._as_list(src.bench.get("has parameter set")):  # noqa: SLF001
        node = src.node(ref)
        values = {}
        for part in platform._as_list(node.get("has part")):  # noqa: SLF001
            p = src.node(part)
            if p.get("label"):
                values[p["label"]] = platform._variable_value(p)  # noqa: SLF001
        out.append({"id": node.get("identifier") or node.get("label"), "values": values})
    return out


def _code_values(output_dir: Path, record: dict[str, Any]) -> dict[str, str]:
    """Each input's value in the code (the template), from the mapping file."""
    stem = (record.get("benchmark") or "").removesuffix("_benchmark.jsonld")
    doc = _json(output_dir / f"{stem}_mapping.json") or {}
    return {i.get("input"): i.get("template_value", "") for i in doc.get("inputs") or [] if i.get("input")}


def _mapping_result(expression: str | None, code: str, configs: list[dict[str, Any]]) -> tuple[str, str]:
    """What the expression gives per configuration, and a warning if that
    never fits the input's value in the code."""
    from metadata.mapping import render, values_match

    if not expression:
        return "", ""
    results = []
    for c in configs:
        try:
            v = render(expression, c["values"])
        except Exception as exc:  # noqa: BLE001
            return f"error: {exc}", "⚠ does not evaluate"
        results.append(" ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v))
    gives = " / ".join(results)
    if not code or not results:
        return gives, ""
    if any(values_match(r, code) for r in results):
        return gives, ""
    n_code, n_gives = len(code.split()), len(results[0].split())
    if n_code != n_gives:
        return gives, f"⚠ gives {n_gives} value(s), the code has {n_code}"
    # same form, other numbers: usually the code's own value is just none of the
    # configurations (DuMux's '80 80' when cells_radial is 20, 40, 80) -- a note, no ⚠
    return gives, "differs from the code's value (fine if that is none of the configurations)"


def _parameter_values(benchmark: Path | None) -> tuple[dict[str, Any], list[dict]]:
    if benchmark is None or not benchmark.exists():
        return {}, []
    src = platform.sources_from_files(benchmark)
    constant, varying = platform._parameter_table(src)  # noqa: SLF001
    values = {r["name"]: r.get("value") for r in constant}
    values.update({r["name"]: r.get("values") for r in varying})
    return values, constant + varying


_WHERE = {"config": "the run config", "description": "the code", "dataset": "the code"}


def _what_to_write(spec: dict[str, Any]) -> str:
    s = spec.get("help") or ""
    if spec["source"] in _WHERE:
        where = f" (`{spec['from']}`)" if spec["source"] == "config" else ""
        s = _sentence(s) + f"Normally read from {_WHERE[spec['source']]}{where}, but it is missing there."
    if spec.get("values") and not all(v in s for v in spec["values"]):
        s = _sentence(s) + "One of: " + ", ".join(spec["values"]) + "."
    return s


# ---------------------------------------------------------------------------
# the review: sections of tables, the same for the browser and Excel
#
#   {"title", "threshold", "sections": [section]}
#   section = {"id": table id or None (read only), "title", "sheet" (Excel tab, <= 31 chars),
#              "intro", "notes": [str], "add_rows": bool,
#              "columns": [{"name", "edit": bool, "wide": bool}],
#              "rows": [{"cells": [str], "choices": {column: [str]}}]}


REQUIRED = " *"


def _col(name: str, edit: bool = True, wide: bool = False, required: bool = False) -> dict[str, Any]:
    """A column; a required one is named with ' *' (and has "required")."""
    return {"name": name + (REQUIRED if required else ""), "edit": edit, "wide": wide, "required": required}


def _plain(name: str) -> str:
    """A column or field name without the required mark."""
    return str(name or "").strip().removesuffix("*").strip()


def build_review(output_dir: Path) -> dict[str, Any]:
    record = load_run(output_dir)
    threshold = float(record.get("threshold") or LOW_CONFIDENCE)
    module_dir = Path(record["module_dir"])
    benchmark = output_dir / record["benchmark"] if record.get("benchmark") else None
    dataset = output_dir / record["dataset"] if record.get("dataset") else None
    block = platform.read_block(_json(dataset)) if dataset and dataset.exists() else None
    schema = platform.load_schema()
    reviewed = set(record.get("reviewed") or [])
    sections: list[dict[str, Any]] = []

    # parameters
    params = load_cache(module_dir) or []
    values, bench_params = _parameter_values(benchmark)
    cols = [_col("Input", False), _col("Name", required=True), _col("Unit", required=True), _col("Quantity kind"),
            _col("Type", required=True), _col("Description", wide=True), _col("Value(s)", False), _col("Check", False)]
    rows = [{"cells": [_input_name(p["ini"]), text(p.get("semantic_name")), text(p.get("unit")),
                       _qk_short(p.get("quantityKind")), str(p.get("datatype", "")).removeprefix("schema:"),
                       text(p.get("explanation")), text(values.get(p.get("semantic_name"))),
                       _check(p.get("confidence"), threshold, _input_name(p["ini"]) in reviewed)],
             "choices": {"Type" + REQUIRED: DATATYPES}} for p in params]
    mapping = _json(module_dir / MAPPING_CACHE)
    # With a reference the benchmark's values are in their own table; next to a
    # software input they would mislead (Grid.Cells0 gets 10 10, not cells_radial = 20).
    if (mapping and mapping.get("items")) or not any(r["cells"][6] for r in rows):
        cols.pop(6)
        for r in rows:
            r["cells"].pop(6)
    sections.append({"id": "parameters", "title": "Parameters", "sheet": "Parameters",
                     "intro": "This software's inputs that differ between configurations or describe the "
                              "problem. Unit: a QUDT unit (unit:M, unit:PA, unit:UNITLESS); quantity kind: a QUDT "
                              "quantity kind (Length, Pressure, Count), empty for switches and names.",
                     "columns": cols, "rows": rows})

    if mapping and mapping.get("items") and bench_params:
        sections.append({"id": None, "title": "The benchmark's parameters", "sheet": "Benchmark parameters",
                         "intro": "Taken from the reference description, so that every software uses the same "
                                  "names; the mapping says how this software's inputs follow from them. Read only: "
                                  "they change with the reference.",
                         "columns": [_col("Name", False), _col("Unit", False), _col("Value(s)", False),
                                     _col("Description", False, wide=True)],
                         "rows": [{"cells": [r["name"], text(r.get("unit")), text(r.get("value", r.get("values"))),
                                             text(r.get("description"))]} for r in bench_params]})

    # metrics (+ the platform's formula and ideal value)
    metrics = load_metric_cache(module_dir) or []
    pm = {r.get("name"): r for r in ((block or {}).get("benchmark", {}).get("metrics") or [])
          if isinstance(r, dict)}
    metric_ai = ((block or {}).get("benchmark", {}).get("_ai") or {}).get("metrics") or {}
    sections.append({
        "id": "metrics", "title": "Metrics", "sheet": "Metrics",
        "intro": "What each run reports. The formula (LaTeX, without $) and the ideal value are shown on the "
                 "platform next to the results.",
        "columns": [_col("Output", False), _col("Name", required=True), _col("Unit", required=True),
                    _col("Quantity kind"), _col("Type", required=True),
                    _col("Description", wide=True), _col("Formula", wide=True), _col("Ideal value"),
                    _col("Check", False)],
        "rows": [{"cells": [m["key"], text(m.get("semantic_name")), text(m.get("unit")),
                            _qk_short(m.get("quantityKind")), str(m.get("datatype", "")).removeprefix("schema:"),
                            text(m.get("explanation")), text((pm.get(m["key"]) or {}).get("formula")),
                            text((pm.get(m["key"]) or {}).get("ideal_value")),
                            _check(min(filter(None, [m.get("confidence"), metric_ai.get("confidence")]), default=None),
                                   threshold, f"metric:{m['key']}" in reviewed)],
                  "choices": {"Type" + REQUIRED: DATATYPES}} for m in metrics]})

    # mapping
    if mapping and mapping.get("items"):
        in_code = _code_values(output_dir, record)
        configs = _configurations(benchmark)
        rows = []
        for it in mapping["items"].values():
            name = _input_name(it["ini"])
            code = in_code.get(name, "")
            gives, problem = _mapping_result(it.get("expression"), code, configs)
            check = _check(it.get("confidence"), threshold, f"mapping:{name}" in reviewed)
            rows.append({"cells": [name, code, text(it.get("expression")), gives,
                                   f"{problem} {check}".strip() if problem else check]})
        sections.append({
            "id": "mapping", "title": "Parameter mapping", "sheet": "Mapping",
            "intro": "How each input of this software follows from the benchmark's parameters ("
                     + ", ".join(mapping.get("reference_parameters") or [])
                     + "). {name} is a parameter, and Python arithmetic works: {cells_radial // 2}. "
                     "Empty: the input keeps its value from the code, the same in every configuration. "
                     "Gives: what the expression produces in each configuration ("
                     + ", ".join(str(c["id"]) for c in configs)
                     + "); ⚠ when it has a different number of values than the code -- a wrong expression.",
            "columns": [_col("Input", False), _col("In the code", False), _col("Expression", wide=True),
                        _col("Gives", False, wide=True), _col("Check", False)],
            "rows": rows})

    # MaRDI links
    links = _json(module_dir / LINKS_CACHE) or {}
    links = links if isinstance(links, dict) and not links.get("declined") else {}
    notes = []
    for a in links.get("alternatives") or []:
        m = a.get("model") or {}
        notes.append(f"Other match: {a['problem']['label']} -- {a['problem']['url']}"
                     + (f" (model: {m.get('label')} -- {m.get('url')})" if m else ""))
    sections.append({
        "id": "links", "title": "Research problem and mathematical model", "sheet": "MaRDI links",
        "intro": "Entries of the MaRDI portal (portal.mardi4nfdi.de) the benchmark links to. "
                 "An empty URL means no link (a local placeholder).",
        "notes": notes,
        "columns": [_col("Link", False), _col("Label"), _col("URL", wide=True)],
        "rows": [{"cells": ["research problem", text((links.get("problem") or {}).get("label")),
                            text((links.get("problem") or {}).get("url"))]},
                 {"cells": ["mathematical model", text((links.get("model") or {}).get("label")),
                            text((links.get("model") or {}).get("url"))]}]})

    # platform fields
    if block:
        sections += _platform_sections(block, schema, threshold)
    title = record.get("title") or text((block or {}).get("benchmark", {}).get("title")) or output_dir.name
    return {"title": title, "threshold": threshold, "output_dir": str(output_dir), "sections": sections,
            "platform": block is not None}


def _layer_rows(layer: dict[str, Any], specs: list[dict], threshold: float) -> list[dict[str, Any]]:
    rows = []
    for s in specs:
        if s["type"] == "table" or s.get("human_columns"):
            continue
        value = layer.get(s["key"])
        proposed = s["key"] in (layer.get("_ai") or {})
        if s["source"] not in platform.EDITABLE_SOURCES and not platform.is_placeholder(value) and not proposed:
            continue  # read from the run config or the code: in the notes
        ai = (layer.get("_ai") or {}).get(s["key"])
        reviewed = s["key"] in (layer.get("_reviewed") or [])
        check = _check(ai.get("confidence"), threshold, reviewed) if ai and not platform.is_placeholder(value) else ""
        found = (layer.get("_lookup") or {}).get(s["key"])
        if found and not reviewed and not platform.is_placeholder(value):
            check = _found_check(found)
        if platform.is_placeholder(value) and s.get("required"):
            check = "required"
        row: dict[str, Any] = {"cells": [s["label"] + (REQUIRED if s.get("required") else ""),
                                         _what_to_write(s), text(value), check]}
        if s.get("values"):
            row["choices"] = {"Value": list(s["values"])}
        if s["key"] == "geometry_figure" and isinstance(value, str) and not platform.is_placeholder(value) \
                and Path(value).suffix.lower() in PICTURE_SUFFIXES:
            row["picture"] = Path(value).name  # shown in the browser review, from the output folder
            credit = layer.get("geometry_image_credit")
            if credit and not platform.is_placeholder(credit):
                row["picture_credit"] = " · ".join(str(x) for x in (
                    credit, layer.get("geometry_image_author"), layer.get("geometry_image_license"))
                    if x and not platform.is_placeholder(x))
        rows.append(row)
    return rows


def _readonly_notes(layer: dict[str, Any], specs: list[dict]) -> list[str]:
    out = []
    for s in specs:
        if s["source"] in platform.EDITABLE_SOURCES or s.get("human_columns") or s["type"] == "table":
            continue
        if s["key"] in (layer.get("_ai") or {}):
            continue  # proposed by the LLM: a row of the table, to review
        v = layer.get(s["key"])
        if platform.is_placeholder(v):
            continue
        if isinstance(v, dict):
            v = v.get("label") or v.get("id") or json.dumps(v, ensure_ascii=False)
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            v = [x.get("name") or x.get("label") or json.dumps(x, ensure_ascii=False) for x in v]
        t = " ".join(text(v).split())
        where = (layer.get("_found") or {}).get(s["key"])
        source = f"from {where}" if where else f"from {_WHERE[s['source']]}"
        out.append(f"{s['label']}: {t[:200] + ('…' if len(t) > 200 else '')} ({source}; change it there)")
    return out


def _platform_sections(block: dict[str, Any], schema: dict[str, Any], threshold: float) -> list[dict[str, Any]]:
    out = []
    field_cols = [_col("Field", False), _col("What to write", False, wide=True), _col("Value", wide=True),
                  _col("Check", False)]
    b = block.get("benchmark") or {}
    bspecs = schema["layers"]["benchmark"]
    out.append({"id": "benchmark", "title": "Benchmark", "sheet": "Benchmark",
                "intro": "Shown on the model validation platform. Proposed by the LLM where Check has a percentage; "
                         "looked up on Wikipedia or the TIB Terminology Service where it says check.",
                "notes": _readonly_notes(b, bspecs), "columns": field_cols, "rows": _layer_rows(b, bspecs, threshold)})
    out += _table_sections("benchmark", b, bspecs, threshold)
    ispecs = schema["layers"]["implementation"]
    for name, impl in sorted((block.get("implementations") or {}).items()):
        label = text(impl.get("software_name")) or name
        out.append({"id": f"implementations.{name}", "title": f"Software: {label}",
                    "sheet": f"Software {label}"[:31],
                    "intro": f"How {label} solves the benchmark. Proposed by the LLM where Check has a value.",
                    "notes": _readonly_notes(impl, ispecs), "columns": field_cols,
                    "rows": _layer_rows(impl, ispecs, threshold)})
        out += _table_sections(f"implementations.{name}", impl, ispecs, threshold, f"{label} - ")
    return out


def _table_sections(prefix: str, layer: dict[str, Any], specs: list[dict], threshold: float,
                    title_prefix: str = "") -> list[dict[str, Any]]:
    """One editable table per table field a person or the LLM fills."""
    out = []
    for s in specs:
        if s["type"] != "table" or s["source"] not in platform.EDITABLE_SOURCES:
            continue
        value = layer.get(s["key"])
        rows = value if isinstance(value, list) else []
        ai = (layer.get("_ai") or {}).get(s["key"])
        note = ""
        if ai and rows and s["key"] not in (layer.get("_reviewed") or []):
            note = f" Proposed by the LLM ({_check(ai.get('confidence'), threshold)})."
        found = (layer.get("_lookup") or {}).get(s["key"])
        if found and rows and s["key"] not in (layer.get("_reviewed") or []):
            note += (f" Term, vocabulary and link from the {found.get('source', 'lookup')}"
                     + (f" ({found['matched']})" if found.get("matched") else "") + ": check them.")
        columns = s.get("columns") or ["name", "value"]
        title = title_prefix + s["label"]
        out.append({"id": f"{prefix}.{s['key']}", "title": title, "sheet": title[:31],
                    "intro": _sentence(s.get("help") or "One row each") + "Add or remove rows as needed." + note,
                    "add_rows": True,
                    "columns": [_col(c.replace("_", " ").capitalize(), wide=True) for c in columns],
                    "rows": [{"cells": [text(r.get(c)) for c in columns]} for r in rows]})
    return out


# ---------------------------------------------------------------------------
# applying a review: {table id: [{column: text}]} back into the files


def _unmark(tables: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """The tables with the required marks taken off column names and Field cells."""
    out = {}
    for tid, rows in tables.items():
        clean = []
        for r in rows:
            row = {_plain(k): v for k, v in r.items()}
            if "Field" in row:
                row["Field"] = _plain(row["Field"])
            clean.append(row)
        out[tid] = clean
    return out


def _edit_items(rows: list[dict[str, str]], items: list[dict], kind: str, problems: list[str]) -> bool:
    """Apply the Parameters / Metrics table to the cached LLM answers.
    Returns whether anything changed."""
    key_col = "Input" if kind == "parameter" else "Output"
    by_key = {(_input_name(i["ini"]) if kind == "parameter" else i["key"]): i for i in items}
    originals = [dict(i) for i in items]
    columns = {"Name": "semantic_name", "Unit": "unit", "Quantity kind": "quantityKind",
               "Type": "datatype", "Description": "explanation"}
    changed = False
    for row in rows:
        item = by_key.get(str(row.get(key_col, "")).strip())
        if item is None:
            problems.append(f"{kind} {row.get(key_col)!r}: not one of this benchmark's {kind}s (first column changed?)")
            continue
        for col, field in columns.items():
            if col not in row:
                continue
            new = str(row[col] or "").strip()
            old = item.get(field) or ""
            if field == "quantityKind":
                old = _qk_short(old)
                if not new and old:  # emptied: no quantity kind (a switch, a name)
                    item[field] = None
                    item["confidence"] = 1.0
                    changed = True
                    continue
            if field == "datatype":
                old = str(old).removeprefix("schema:")
                new = f"schema:{new}" if new and not new.startswith("schema:") else new
                old = f"schema:{old}" if old else old
            if new == (old or "") or not new:
                continue
            _, warning = ai_review._apply_field_edit(item, field, new)  # noqa: SLF001
            if warning:
                problems.append(f"{kind} {row.get(key_col)}: {warning}")
            changed = True
    if changed:
        corrections_store.append_corrections(ai_review._diff_corrections(originals, items, kind))  # noqa: SLF001
    for i in items:
        i.pop("_edited", None)
    return changed


def _write_cache(path: Path, items: list[dict]) -> None:
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def _platform_answers(tables: dict[str, list[dict[str, str]]], block: dict[str, Any],
                      schema: dict[str, Any]) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for prefix, layer, specs in platform._layers(block, schema):  # noqa: SLF001
        for r in tables.get(prefix) or []:
            name = str(r.get("Field", "")).strip()
            spec = next((s for s in specs if name in (s["label"], s["key"])), None)
            if spec is None:
                continue
            new = str(r.get("Value", "") or "").strip()
            if new != text(layer.get(spec["key"])):
                answers[f"{prefix}.{spec['key']}"] = new
        for spec in specs:
            tid = f"{prefix}.{spec['key']}"
            if spec["type"] == "table" and tid in tables:
                columns = spec.get("columns") or ["name", "value"]
                heads = [c.replace("_", " ").capitalize() for c in columns]
                rows_in = [{c: str(r.get(h, "") or "").strip() for c, h in zip(columns, heads)} for r in tables[tid]]
                rows_in = [r for r in rows_in if any(r.values())]
                old = layer.get(spec["key"])
                if rows_in != (old if isinstance(old, list) else []):
                    answers[tid] = rows_in
    return answers


def apply_tables(output_dir: Path, tables: dict[str, list[dict[str, Any]]], *,
                 rebuild: bool = True) -> tuple[int, list[str]]:
    """Write a review's tables into the files. Returns (exit code, messages)."""
    tables = _unmark(tables)
    record = load_run(output_dir)
    module_dir = Path(record["module_dir"])
    if not module_dir.is_dir():
        return 2, [f"The implementation folder {module_dir} is gone (a temporary clone?). Run workflow.py with "
                   "--keep-clone or a local folder, so the review has somewhere to go."]
    problems: list[str] = []
    messages: list[str] = []
    needs_rebuild = False
    reviewed = set(record.get("reviewed") or [])

    params = load_cache(module_dir) or []
    if "parameters" in tables and _edit_items(tables["parameters"], params, "parameter", problems):
        _write_cache(cache_path(module_dir), params)
        needs_rebuild = True
    reviewed |= {_input_name(p["ini"]) for p in params}
    metrics = load_metric_cache(module_dir) or []
    if "metrics" in tables and _edit_items(tables["metrics"], metrics, "metric", problems):
        _write_cache(metric_cache_path(module_dir), metrics)
        needs_rebuild = True
    reviewed |= {f"metric:{m['key']}" for m in metrics}

    mapping = _json(module_dir / MAPPING_CACHE)
    if mapping and "mapping" in tables:
        by_input = {_input_name(it["ini"]): it for it in mapping["items"].values()}
        mapping_changed = False
        for r in tables["mapping"]:
            it = by_input.get(str(r.get("Input", "")).strip())
            if it is None:
                problems.append(f"mapping {r.get('Input')!r}: not one of this software's inputs")
                continue
            new = str(r.get("Expression", "") or "").strip() or None
            if new != (it.get("expression") or None):
                it["expression"], it["confidence"] = new, 1.0
                mapping_changed = needs_rebuild = True
        if mapping_changed:
            (module_dir / MAPPING_CACHE).write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        reviewed |= {f"mapping:{k}" for k in by_input}

    if "links" in tables:
        links = _json(module_dir / LINKS_CACHE) or {}
        links = {} if links.get("declined") else links
        new_links = dict(links)
        for r in tables["links"]:
            which = {"research problem": "problem", "mathematical model": "model"}.get(str(r.get("Link", "")).strip())
            if not which:
                continue
            label, url = str(r.get("Label", "") or "").strip(), str(r.get("URL", "") or "").strip()
            new_links[which] = {"label": label, "url": url} if url else None
        if (new_links.get("problem") or {}) != (links.get("problem") or {}) or \
                (new_links.get("model") or {}) != (links.get("model") or {}):
            payload = new_links if new_links.get("problem") else {"declined": True}
            (module_dir / LINKS_CACHE).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            needs_rebuild = True

    dataset = output_dir / record["dataset"] if record.get("dataset") else None
    doc = _json(dataset) if dataset else None
    block = platform.read_block(doc) if doc else None
    if block is not None:
        schema = platform.load_schema()
        answers = _platform_answers(tables, block, schema)
        if "metrics" in tables:
            rows = [{"name": str(r.get("Output", "")), "formula": str(r.get("Formula", "") or "").strip(),
                     "ideal_value": str(r.get("Ideal value", "") or "").strip()} for r in tables["metrics"]]
            current = {r.get("name"): r for r in block["benchmark"].get("metrics") or [] if isinstance(r, dict)}
            if any(text(current.get(r["name"], {}).get(c)) != r[c] for r in rows for c in ("formula", "ideal_value")):
                answers["benchmark.metrics"] = rows
        problems += platform.apply(block, answers, schema)
        # everything in the review was in front of the reviewer
        platform.mark_reviewed(block, [f["path"] for f in platform.form(block, schema)["fields"]
                                       if f["editable"] and not f["needs_value"]], schema)
        platform.embed(doc, block)
        dataset.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        messages.append(f"Platform fields: {len(answers)} changed.")

    record["reviewed"] = sorted(reviewed)
    (output_dir / RUN_RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")

    messages += [f"Not applied: {p}" for p in problems]
    if needs_rebuild and rebuild:
        messages.append("Parameters, metrics, mapping or links changed: the JSON files were rebuilt (no LLM call).")
        code = rebuild_outputs(record)
        if code:
            messages.append(f"The rebuild failed (exit code {code}); your edits are saved. "
                            "See the terminal, fix it and save again.")
            return code, messages
    messages.append("Saved." + (" Some edits were not applied (see above)." if problems else ""))
    return (1 if problems else 0), messages


def rebuild_outputs(record: dict[str, Any]) -> int:
    """Run workflow.py again as recorded: the reviewed answers come from the
    caches, so nothing is asked and the LLM is not called."""
    import workflow

    argv = list(record["argv"]) + ["--skip-review", "--no-platform-ai", "--no-platform-lookup"]
    if record.get("scenario_params"):
        argv += ["--scenario-params", record["scenario_params"]]
    links = _json(Path(record["module_dir"]) / LINKS_CACHE) or {}
    for which, flag in (("problem", "research-problem"), ("model", "math-model")):
        link = links.get(which) or {}
        if link.get("url"):
            argv += [f"--{flag}-id", link["url"]]
        if link.get("label"):
            argv += [f"--{flag}-label", link["label"]]
    from ai.inference import NO_LLM_ENV

    cwd = os.getcwd()
    os.environ[REBUILD_ENV] = "1"
    os.environ[NO_LLM_ENV] = "1"
    try:
        os.chdir(record.get("cwd") or cwd)
        workflow.main(argv)
    except SystemExit as exc:
        return int(exc.code or 0) if not isinstance(exc.code, str) else 1
    finally:
        os.chdir(cwd)
        os.environ.pop(REBUILD_ENV, None)
        os.environ.pop(NO_LLM_ENV, None)
    return 0


def write_run_record(output_dir: Path, *, argv: list[str], stats: dict[str, Any], benchmark: Path,
                     dataset: Path | None, title: str | None = None,
                     threshold: float = LOW_CONFIDENCE) -> None:
    """What review_table.py needs to know about the run that wrote output_dir."""
    previous = _json(output_dir / RUN_RECORD) or {}
    if os.environ.get(REBUILD_ENV) and previous.get("argv") is not None:
        argv = previous["argv"]  # a rebuild after the review: keep the original command
    clean, skip = [], False
    for a in argv:  # a rebuild after the review must not ask the LLM again
        if skip:
            skip = False
            continue
        if a == "--clear-cache" or a.startswith("--scenario-params="):
            continue
        if a == "--scenario-params":
            skip = True
            continue
        clean.append(a)
    record = {
        "argv": clean,
        "cwd": str(Path.cwd()),
        "module_dir": stats.get("module_dir"),
        "scenario_params": stats.get("scenario_params"),
        "benchmark": benchmark.name,
        "dataset": dataset.name if dataset else None,
        "title": title,
        "threshold": threshold,
        "reviewed": previous.get("reviewed") or [],
    }
    (output_dir / RUN_RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Excel


IDS_SHEET = "_ids"
README_SHEET = "Read me"


def _openpyxl():
    try:
        import openpyxl
    except ImportError:  # pragma: no cover
        raise SystemExit("The Excel review needs openpyxl: pip install openpyxl") from None
    return openpyxl


def write_excel(output_dir: Path, review: dict[str, Any] | None = None) -> Path:
    """review.xlsx: a 'Read me' sheet, then one sheet per table."""
    openpyxl = _openpyxl()
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    review = review or build_review(output_dir)
    path = output_dir / "review.xlsx"
    wb = openpyxl.Workbook()
    grey = PatternFill("solid", fgColor="F2F2F2")
    head = PatternFill("solid", fgColor="DDE7F3")
    warn = PatternFill("solid", fgColor="FFE8A3")
    need = PatternFill("solid", fgColor="F9D3D3")
    wrap = Alignment(wrap_text=True, vertical="top")

    ws = wb.active
    ws.title = README_SHEET
    ws.column_dimensions["A"].width = 120
    lines = [(f"Review: {review['title']}", Font(bold=True, size=14)),
             ("", None),
             ("Each sheet is one table. Change any white cell that is not right; grey cells are for information.", None),
             ("* marks a required field or column. Yellow (⚠): the LLM was less sure than "
              f"{review['threshold']:.0%} -- look at these first. Red: required and still empty.", None),
             ("Keep the first column of each sheet as it is: it says which entry a row belongs to. "
              "In Boundary conditions and Derived quantities, rows can be added and removed.", None),
             ("When done, save and run:", None),
             (f"    python3 review_table.py apply {Path(review['output_dir']) / 'review.xlsx'}", Font(name="Menlo")),
             ("", None)]
    for s in review["sections"]:
        lines.append((s["title"] + (f"  (sheet '{s['sheet']}')" if s["sheet"] != s["title"] else ""), Font(bold=True)))
        lines.append((s.get("intro", ""), None))
        for n in s.get("notes") or []:
            lines.append(("  • " + n, None))
        lines.append(("", None))
    for i, (line, font) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=line)
        c.alignment = wrap
        if font:
            c.font = font

    ids = wb.create_sheet(IDS_SHEET)
    ids.sheet_state = "hidden"
    used: set[str] = set()
    for s in review["sections"]:
        name = s["sheet"][:31]
        while name in used:
            name = name[:29] + "_" + str(len(used))
        used.add(name)
        ws = wb.create_sheet(name)
        ids.append([name, s["id"] or ""])
        names = [c["name"] for c in s["columns"]]
        ws.append(names)
        for j, c in enumerate(s["columns"], 1):
            cell = ws.cell(row=1, column=j)
            cell.font = Font(bold=True)
            cell.fill = head
            cell.alignment = wrap
            width = 60 if c["wide"] else max(14, min(30, len(c["name"]) + 4))
            ws.column_dimensions[cell.column_letter].width = width
        ws.freeze_panes = "B2"
        extra = 20 if s.get("add_rows") else 0
        for i, r in enumerate(s["rows"], 2):
            for j, value in enumerate(r["cells"], 1):
                cell = ws.cell(row=i, column=j, value=value)
                cell.alignment = wrap
                col = s["columns"][j - 1]
                if not col["edit"] or s["id"] is None:
                    cell.fill = grey
                if col["name"] == "Check" and str(value).startswith("⚠"):
                    cell.fill = warn
                if col["name"] == "Check" and value == "required":
                    cell.fill = need
            for col_name, choices in (r.get("choices") or {}).items():
                if col_name in names:
                    j = names.index(col_name) + 1
                    dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True,
                                        showErrorMessage=False)
                    ws.add_data_validation(dv)
                    dv.add(ws.cell(row=i, column=j))
        for i in range(len(s["rows"]) + 2, len(s["rows"]) + 2 + extra):
            for j in range(1, len(names) + 1):
                ws.cell(row=i, column=j).alignment = wrap
    wb.save(path)
    return path


def read_excel(path: Path) -> dict[str, list[dict[str, str]]]:
    openpyxl = _openpyxl()
    wb = openpyxl.load_workbook(path, data_only=True)
    if IDS_SHEET not in wb.sheetnames:
        raise SystemExit(f"Error: {path} is not a benchmantic review (no '{IDS_SHEET}' sheet).")
    tables: dict[str, list[dict[str, str]]] = {}
    for name, table_id in wb[IDS_SHEET].iter_rows(values_only=True):
        if not table_id or name not in wb.sheetnames:
            continue
        rows = list(wb[name].iter_rows(values_only=True))
        if not rows:
            continue
        headers = [str(h or "") for h in rows[0]]
        out = []
        for r in rows[1:]:
            cells = ["" if v is None else str(v) for v in r]
            if any(c.strip() for c in cells):
                out.append(dict(zip(headers, cells)))
        tables[table_id] = out
    return tables


# ---------------------------------------------------------------------------
# command line


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    o = sub.add_parser("open", help="Review in the browser (a page served from this computer only).")
    o.add_argument("output_dir", type=Path, help="e.g. outputs/dumux")
    o.add_argument("--port", type=int, default=0, help="Default: a free port.")
    o.add_argument("--no-browser", action="store_true", help="Only print the address.")
    x = sub.add_parser("excel", help="Write review.xlsx.")
    x.add_argument("output_dir", type=Path)
    a = sub.add_parser("apply", help="Apply an edited review.xlsx.")
    a.add_argument("review", type=Path)
    a.add_argument("--no-rebuild", action="store_true", help="Only save the edits; rebuild later.")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.command == "open":
        import review_server
        review_server.serve(args.output_dir, port=args.port, open_browser=not args.no_browser)
        return
    if args.command == "excel":
        print(write_excel(args.output_dir))
        return
    review = args.review
    if review.suffix != ".xlsx":
        sys.exit("Error: apply takes the review.xlsx (in the browser, Save applies the changes).")
    code, messages = apply_tables(review.parent, read_excel(review), rebuild=not args.no_rebuild)
    write_excel(review.parent)
    print("\n".join(messages))
    print(f"{review} now shows the result.")
    sys.exit(code)


if __name__ == "__main__":
    main()
