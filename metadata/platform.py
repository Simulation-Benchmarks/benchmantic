# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
metadata.platform

Writes and checks the platform metadata: everything the model validation
platform (benchmark-dashboard) shows about a benchmark and its software
implementations, beyond what the semantic-benchmark description holds.

It is stored in <name>_dataset.jsonld, as the property "platformMetadata" of
the root data entity ("./"): one JSON value (JSON-LD "@type": "@json"), so the
RO-Crate and the benchmark description stay as they are, and the dashboard
reads it as plain JSON.

Which fields exist, and where each comes from, is platform_schema.yaml next to
this file. This module only knows how to *read* a source (the EXTRACTORS
below); it has no per-field logic. To add a field, edit the schema; to add a
new kind of source value, add one extractor.

The file is never the only copy of anything benchmantic already writes: it
reads benchmark.jsonld / dataset.jsonld / the run config, and adds the fields
a person or the LLM has to supply (as "‹label›" placeholders until they do).
Regenerating it refreshes what is read from those files and keeps what a
person or the LLM wrote.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from metadata.graph import node_id

SCHEMA_PATH = Path(__file__).with_name("platform_schema.yaml")
SCHEMA_URL = ("https://github.com/Simulation-Benchmarks/benchmantic/blob/ui_metadata/"
              "metadata/platform_schema.yaml")

#: The property on the dataset file's root entity, and its context entry.
PROPERTY = "platformMetadata"
CONTEXT_ENTRY = {"@id": SCHEMA_URL + "#platformMetadata", "@type": "@json"}

#: Sources whose values are re-read on every run; everything else is kept
#: once it is no longer a placeholder.
AUTO_SOURCES = {"description", "dataset", "config"}

_PLACEHOLDER = re.compile(r"^‹.*›$", re.S)


# --------------------------------------------------------------------------
# schema


def load_schema(path: Path | None = None) -> dict[str, Any]:
    schema = yaml.safe_load((path or SCHEMA_PATH).read_text(encoding="utf-8"))
    for layer, fields in schema["layers"].items():
        keys = [f["key"] for f in fields]
        dupes = {k for k in keys if keys.count(k) > 1}
        if dupes:
            raise ValueError(f"platform schema: duplicate keys in layer {layer!r}: {sorted(dupes)}")
        for f in fields:
            if f["source"] in AUTO_SOURCES and "from" not in f:
                raise ValueError(f"platform schema: {layer}.{f['key']} has source {f['source']!r} but no 'from'")
    return schema


def placeholder(spec: dict[str, Any]) -> str:
    return f"‹{spec['label']}›"


def is_placeholder(value: Any) -> bool:
    return value is None or (isinstance(value, str) and bool(_PLACEHOLDER.match(value.strip())))


# --------------------------------------------------------------------------
# what the extractors read


@dataclass
class Sources:
    """The files one benchmantic run produced, plus its run config."""
    benchmark: dict[str, dict[str, Any]]                 # @id -> node of <name>_benchmark.jsonld
    dataset: dict[str, dict[str, Any]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    benchmark_file: str = ""
    mapping_file: str | None = None
    software_dir: str = "software"
    #: the implementation's folder (its environment files: Dockerfile, conda, ...)
    implementation_dir: Path | None = None
    #: where a value was found, when that is worth showing: {key: "docker/Dockerfile line 12"}
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def root(self) -> dict[str, Any]:
        return self.benchmark.get("./", {})

    @property
    def bench(self) -> dict[str, Any]:
        for node in self.benchmark.values():
            t = node.get("@type")
            if t == "m4i:Benchmark" or (isinstance(t, list) and "m4i:Benchmark" in t):
                return node
        return {}

    def node(self, ref: Any) -> dict[str, Any]:
        return self.benchmark.get(node_id(ref) or "", {})


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _short_iri(ref: Any) -> str | None:
    iri = node_id(ref)
    return iri if iri else None


def _variable_value(node: dict[str, Any]) -> Any:
    if "has numerical value" in node:
        return node["has numerical value"]
    return node.get("has string value")


def _variable_row(node: dict[str, Any]) -> dict[str, Any]:
    row = {
        "name": node.get("label"),
        "unit": _short_iri(node.get("has unit")),
        "quantity_kind": _short_iri(node.get("has quantity kind")),
        "description": node.get("dcterms:description"),
    }
    return {k: v for k, v in row.items() if v is not None}


def _parameter_table(src: Sources) -> tuple[list[dict], list[dict]]:
    """Split the parameters of all configurations into those with one value
    in every configuration (model parameters) and those that vary
    (numerical parameters, e.g. the mesh resolution)."""
    sets = [src.node(ref) for ref in _as_list(src.bench.get("has parameter set"))]
    by_name: dict[str, dict[str, Any]] = {}
    values: dict[str, list[Any]] = {}
    for pset in sets:
        for part in _as_list(pset.get("has part")):
            node = src.node(part)
            name = node.get("label")
            if not name:
                continue
            by_name.setdefault(name, node)
            values.setdefault(name, []).append(_variable_value(node))
    constant, varying = [], []
    for name, node in by_name.items():
        vals = values[name]
        distinct = list(dict.fromkeys(json.dumps(v) for v in vals))
        row = _variable_row(node)
        if len(distinct) <= 1:
            row["value"] = vals[0] if vals else None
            constant.append(row)
        else:
            row["values"] = [json.loads(v) for v in distinct]
            varying.append(row)
    return constant, varying


def _metrics(src: Sources) -> list[dict[str, Any]]:
    rows = []
    for ref in _as_list(src.bench.get("evaluates")):
        node = src.node(ref)
        if node:
            row = _variable_row(node)
            if node.get("schema:alternateName"):
                row["alternate_name"] = node["schema:alternateName"]
            rows.append(row)
    return rows


def _labelled_ref(node: dict[str, Any]) -> dict[str, Any] | None:
    if not node:
        return None
    iri = node.get("@id", "")
    out = {"label": node.get("label") or node.get("name")}
    # local:… ids are made up by benchmantic; only real (MaRDI) IRIs are worth keeping
    if iri and not iri.startswith("local:"):
        out["id"] = iri
    return out


def _clean_doxygen(text: str) -> str:
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith(("\\ingroup", "\\file"))]
    text = "\n".join(lines).replace("\\brief", "").strip()
    text = re.sub(r"[ \t]+", " ", text)                       # continuation-line indentation
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\\f\$(.*?)\\f\$", r"$\1$", text)


def _parse_author(text: Any) -> dict[str, Any]:
    """'Given Family; ORCID; affiliation' -- create_benchmark_repo.py's format."""
    if isinstance(text, dict):
        return text
    parts = [p.strip() for p in str(text).split(";")] + ["", ""]
    orcid = parts[1] and (parts[1] if parts[1].startswith("http") else f"https://orcid.org/{parts[1]}")
    return {k: v for k, v in {"name": parts[0], "orcid": orcid, "affiliation": parts[2]}.items() if v}


def _config_get(config: dict[str, Any], dotted: str) -> Any:
    value: Any = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


#: name used in the schema's `from:` / `fallback:` -> how to read it
EXTRACTORS: dict[str, Callable[[Sources], Any]] = {
    "title": lambda s: s.root.get("name") or s.bench.get("label"),
    "version": lambda s: s.bench.get("schema:version"),
    "description": lambda s: _clean_doxygen(s.bench.get("dcterms:description") or s.root.get("description") or "") or None,
    "summary_from_description": lambda s: (_clean_doxygen(s.root.get("description") or "").split("\n\n")[0] or None),
    "research_problem": lambda s: _labelled_ref(s.node(s.bench.get("investigates"))),
    "mathematical_model": lambda s: _labelled_ref(s.node(s.bench.get("uses"))),
    "publication": lambda s: _labelled_ref(s.node(s.bench.get("describedAsDocumentedBy"))),
    "constant_parameters": lambda s: _parameter_table(s)[0],
    "varying_parameters": lambda s: _parameter_table(s)[1],
    "configurations": lambda s: [
        {"id": n.get("identifier"), "label": n.get("label")}
        for n in (s.node(r) for r in _as_list(s.bench.get("has parameter set"))) if n
    ],
    "metrics": _metrics,
    "plot_defaults": lambda s: {
        "x_options": [r["name"] for r in _parameter_table(s)[1]
                      if all(isinstance(v, (int, float)) for v in r["values"])],
        "y_options": [r["name"] for r in _metrics(s)],
        "x_scale": "log",
        "y_scale": "log",
    },
    "license": lambda s: (s.node(s.root.get("license")).get("name") or _short_iri(s.root.get("license"))),
    "software": lambda s: next((n.get("label") for n in s.benchmark.values() if n.get("@type") == "tool"), None),
    "environment_version": lambda s: _environment_version(s),
    "workflow": lambda s: f"Snakemake · {s.software_dir}/Snakefile",
    "mapping_file": lambda s: s.mapping_file,
    "dependencies": lambda s: (s.dataset.get("./") or {}).get("schema:softwareRequirements") or None,
    "dataset_authors": lambda s: [
        {"name": s.dataset.get(node_id(a) or "", {}).get("name")}
        for a in _as_list((s.dataset.get("./") or {}).get("author"))
        if s.dataset.get(node_id(a) or "", {}).get("name")
    ] or None,
    "repository_url_from_name": lambda s: (
        f"https://github.com/{_config_get(s.config, 'repository.org') or 'Simulation-Benchmarks'}/"
        f"{_config_get(s.config, 'repository.name')}"
        if _config_get(s.config, "repository.name") else None
    ),
}


def _environment_version(src: Sources) -> str | None:
    """The software's version from its environment files (no LLM)."""
    from metadata.environment import version_of

    software = (_config_get(src.config, "software") or EXTRACTORS["software"](src) or src.software_dir)
    found = version_of(str(software), src.implementation_dir)
    if found is None:
        return None
    src.notes["software_version"] = found.where()
    return found.version


def _read(spec: dict[str, Any], src: Sources) -> Any:
    """The value of one auto-sourced field, or None."""
    name = spec["from"]
    if spec["source"] == "config":
        value = _config_get(src.config, name)
        if isinstance(value, str):  # YAML folded/indented text: one space between words
            value = re.sub(r"[ \t]+", " ", value).strip()
        if spec["key"] == "authors" and value:
            value = [_parse_author(a) for a in _as_list(value)]
    else:
        if name not in EXTRACTORS:
            raise KeyError(f"platform schema: no extractor named {name!r} (field {spec['key']!r})")
        value = EXTRACTORS[name](src)
    return None if value == [] else value


def _read_fallback(spec: dict[str, Any], src: Sources) -> Any:
    if not spec.get("fallback"):
        return None
    value = EXTRACTORS[spec["fallback"]](src)
    return None if value == [] else value


# --------------------------------------------------------------------------
# building and merging


def source_hash(src: Sources) -> str:
    """Fingerprint of what the platform file depends on in benchmark.jsonld:
    parameter and metric names and units, and the configuration ids. CI
    compares it to tell a stale platform file."""
    constant, varying = _parameter_table(src)
    payload = {
        "parameters": sorted((r["name"], r.get("unit")) for r in constant + varying),
        "metrics": sorted((r["name"], r.get("unit")) for r in _metrics(src)),
        "configurations": sorted(str(c["id"]) for c in EXTRACTORS["configurations"](src)),
    }
    return "sha256:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _merge_table_rows(new: list[dict], old: Any, keep: list[str]) -> list[dict]:
    """New rows from the description, with the human-written columns of the
    old row of the same name kept."""
    old_by_name = {r.get("name"): r for r in old} if isinstance(old, list) else {}
    out = []
    for row in new:
        prev = old_by_name.get(row.get("name"), {})
        for col in keep:
            row[col] = prev.get(col) if not is_placeholder(prev.get(col)) else f"‹{col.replace('_', ' ')}›"
        out.append(row)
    return out


def _build_layer(fields: list[dict], src: Sources, old: dict[str, Any]) -> tuple[dict, list[str]]:
    layer: dict[str, Any] = {}
    sources: dict[str, str] = {}
    changed: list[str] = []
    found: dict[str, str] = {}
    for spec in fields:
        key, source = spec["key"], spec["source"]
        previous = old.get(key)
        if source in AUTO_SOURCES:
            value = _read(spec, src)
            if value is None:
                # nothing to read: keep the value from an earlier run (or a
                # person), else try the fallback, else a placeholder
                if not is_placeholder(previous):
                    value = previous
                else:
                    value = _read_fallback(spec, src)
                    value = placeholder(spec) if value is None else value
                    if key in src.notes and not is_placeholder(value):
                        found[key] = src.notes[key]
            elif spec.get("human_columns") and isinstance(value, list):
                value = _merge_table_rows(value, previous, spec["human_columns"])
            if previous is not None and not is_placeholder(previous) and previous != value:
                changed.append(key)
        else:  # llm / human: never overwritten here
            value = previous if previous is not None else placeholder(spec)
        layer[key] = value
        sources[key] = source
    layer["_sources"] = sources
    if found:
        layer["_found"] = found
    for meta in ("_ai", "_lookup", "_reviewed"):  # the LLM's notes, what was looked up, what a person confirmed
        kept = {k: v for k, v in (old.get(meta) or {}).items() if k in layer} if meta != "_reviewed" else \
            [k for k in (old.get(meta) or []) if k in layer]
        if kept:
            layer[meta] = kept
    return layer, changed


def build(src: Sources, existing: dict[str, Any] | None = None,
          schema: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[str]]:
    """The platform metadata for `src`, merged into `existing` (the block as
    it was, or None). Returns the block and the fields whose value changed,
    as 'benchmark.title' / 'implementations.dumux.solver'."""
    schema = schema or load_schema()
    existing = existing or {}
    old_impls = existing.get("implementations") or {}

    benchmark, changed_b = _build_layer(schema["layers"]["benchmark"], src, existing.get("benchmark") or {})
    impl, changed_i = _build_layer(schema["layers"]["implementation"], src, old_impls.get(src.software_dir) or {})

    implementations = dict(old_impls)
    implementations[src.software_dir] = impl
    block = {
        "schemaVersion": schema["schema_version"],
        "schema": SCHEMA_URL,
        "isBasedOn": {"benchmark": src.benchmark_file, "sourceHash": source_hash(src)},
        "benchmark": benchmark,
        "implementations": dict(sorted(implementations.items())),
        # filled per run by CI, in the run's RO-Crate -- listed so consumers know what to expect
        "runFields": [f["key"] for f in schema["layers"].get("run", [])],
    }
    changed = [f"benchmark.{k}" for k in changed_b] + [f"implementations.{src.software_dir}.{k}" for k in changed_i]
    return block, changed


# --------------------------------------------------------------------------
# the dataset file


def _root(doc: dict[str, Any]) -> dict[str, Any] | None:
    for node in doc.get("@graph") or []:
        if node.get("@id") == "./":
            return node
    return None


def read_block(dataset_doc: dict[str, Any] | None) -> dict[str, Any] | None:
    """The platform metadata stored in a dataset document, or None."""
    root = _root(dataset_doc or {})
    block = (root or {}).get(PROPERTY)
    return block if isinstance(block, dict) else None


def embed(dataset_doc: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """Store `block` in the dataset document (in place; also returned)."""
    root = _root(dataset_doc)
    if root is None:
        raise ValueError("the dataset file has no root data entity ('./')")
    ctx = dataset_doc.get("@context")
    if isinstance(ctx, dict):
        ctx[PROPERTY] = CONTEXT_ENTRY
    elif isinstance(ctx, list):
        if not any(isinstance(c, dict) and PROPERTY in c for c in ctx):
            ctx.append({PROPERTY: CONTEXT_ENTRY})
    else:
        dataset_doc["@context"] = {PROPERTY: CONTEXT_ENTRY}
    root[PROPERTY] = block
    return dataset_doc


def dataset_path_for(benchmark_path: Path) -> Path:
    name = benchmark_path.name
    if name.endswith("_benchmark.jsonld"):
        return benchmark_path.with_name(name[: -len("_benchmark.jsonld")] + "_dataset.jsonld")
    return benchmark_path.with_name(Path(name).stem + "_dataset.jsonld")


def sources_from_files(benchmark_path: Path, *, dataset_path: Path | None = None,
                       mapping_path: Path | None = None, config: dict[str, Any] | None = None,
                       software_dir: str | None = None, implementation_dir: Path | None = None) -> Sources:
    from metadata.graph import load_graph

    by_id = load_graph(benchmark_path)
    if dataset_path is None:
        guess = dataset_path_for(benchmark_path)
        dataset_path = guess if guess.exists() else None
    if mapping_path is None:
        guess = benchmark_path.with_name(benchmark_path.name.replace("_benchmark.jsonld", "_mapping.json"))
        mapping_path = guess if guess.exists() and guess != benchmark_path else None
    config = dict(config or {})
    if software_dir is None:
        software_dir = (config.get("software-name") or config.get("software_name")
                        or str(config.get("software") or "software")).lower()
    return Sources(
        benchmark=by_id,
        dataset=load_graph(dataset_path) if dataset_path else {},
        config=config,
        benchmark_file=benchmark_path.name,
        mapping_file=mapping_path.name if mapping_path else None,
        software_dir=software_dir,
        implementation_dir=Path(implementation_dir) if implementation_dir else None,
    )


# --------------------------------------------------------------------------
# checking (CI)


def check(block: dict[str, Any], schema: dict[str, Any] | None = None, *,
          benchmark_src: Sources | None = None, strict: bool = False) -> list[tuple[str, str]]:
    """Problems in a platform metadata block, as (level, message) with level
    'error' or 'warning'. With `strict`, unfilled required fields are
    errors. With `benchmark_src`, a changed benchmark.jsonld is an error."""
    schema = schema or load_schema()
    out: list[tuple[str, str]] = []
    doc = block

    major = str(schema["schema_version"]).split(".")[0]
    if str(doc.get("schemaVersion", "")).split(".")[0] != major:
        out.append(("error", f"schemaVersion {doc.get('schemaVersion')!r} does not match schema {schema['schema_version']}"))

    def check_layer(where: str, layer: dict[str, Any], fields: list[dict]) -> None:
        if not isinstance(layer, dict):
            out.append(("error", f"{where}: missing"))
            return
        known = {f["key"] for f in fields} | {"_sources", "_ai", "_lookup", "_reviewed", "_found"}
        for extra in sorted(set(layer) - known):
            out.append(("warning", f"{where}.{extra}: not in the schema"))
        for spec in fields:
            key = f"{where}.{spec['key']}"
            if spec["key"] not in layer:
                # an optional field added to the schema after the file was written
                out.append(("error" if spec.get("required") else "warning",
                            f"{key}: missing" + ("" if spec.get("required") else " (new in the schema; run generate)")))
                continue
            value = layer[spec["key"]]
            if is_placeholder(value):
                if spec.get("required"):
                    out.append(("error" if strict else "warning", f"{key}: not filled in yet ({spec['source']})"))
                continue
            t = spec["type"]
            if t in ("list", "table") and not isinstance(value, list):
                out.append(("error", f"{key}: expected a list"))
            elif t == "table" and not all(isinstance(r, dict) for r in value):
                out.append(("error", f"{key}: expected a list of rows (objects)"))
            elif t == "enum" and value not in spec.get("values", []):
                out.append(("error", f"{key}: {value!r} is not one of {spec.get('values')}"))
            elif t == "object" and not isinstance(value, dict):
                out.append(("error", f"{key}: expected an object"))

    # scope: "benchmark" (the general file, benchmark/<version>/), "implementation"
    # (one software's file, in its folder), or neither (everything in one block)
    scope = doc.get("scope")
    if scope != "implementation":
        check_layer("benchmark", doc.get("benchmark"), schema["layers"]["benchmark"])
    impls = doc.get("implementations")
    if scope == "benchmark":
        impls = {}
    elif not isinstance(impls, dict) or not impls:
        out.append(("error", "implementations: none"))
    else:
        for name, impl in impls.items():
            check_layer(f"implementations.{name}", impl, schema["layers"]["implementation"])

    run_keys = {f["key"] for f in schema["layers"].get("run", [])}
    for where, layer in [("benchmark", doc.get("benchmark") or {})] + [
            (f"implementations.{n}", i) for n, i in (impls or {}).items() if isinstance(i, dict)]:
        for k in sorted(run_keys & set(layer)):
            out.append(("error", f"{where}.{k}: a run field; it belongs in the run's RO-Crate"))

    if benchmark_src is not None and scope != "implementation":
        recorded = (doc.get("isBasedOn") or {}).get("sourceHash")
        if recorded != source_hash(benchmark_src):
            out.append(("error", "stale: the parameters, metrics or configurations in "
                                 f"{benchmark_src.benchmark_file} changed since this file was generated; "
                                 "run `platform_metadata.py generate` again"))
    return out


# --------------------------------------------------------------------------
# filling in: the same field list for the terminal review and a web form


EDITABLE_SOURCES = {"llm", "human", "lookup"}


def _layers(block: dict[str, Any], schema: dict[str, Any]):
    """(path prefix, layer dict, field specs) for the benchmark and each implementation."""
    yield "benchmark", block.get("benchmark") or {}, schema["layers"]["benchmark"]
    for name, impl in sorted((block.get("implementations") or {}).items()):
        yield f"implementations.{name}", impl, schema["layers"]["implementation"]


def _unfilled(spec: dict[str, Any], value: Any) -> bool:
    if spec.get("human_columns") and isinstance(value, list):
        return any(is_placeholder(r.get(c)) for r in value for c in spec["human_columns"])
    return is_placeholder(value)


def form(block: dict[str, Any], schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every field of the block, with what a form needs to show or edit it:
    path, label, type, source, required, choices/columns, current value,
    whether it may be edited here and whether it still needs a value. A web
    page renders this and sends the edited values back to apply()."""
    schema = schema or load_schema()
    fields = []
    for prefix, layer, specs in _layers(block, schema):
        for spec in specs:
            value = layer.get(spec["key"])
            editable_cols = spec.get("human_columns") or []
            entry = {
                "path": f"{prefix}.{spec['key']}",
                "label": spec["label"],
                "type": spec["type"],
                "source": spec["source"],
                "required": bool(spec.get("required")),
                # read from the config or code, but empty there: a person may fill it in
                "editable": spec["source"] in EDITABLE_SOURCES or bool(editable_cols)
                            or (spec["type"] != "table" and is_placeholder(value)),
                "needs_value": _unfilled(spec, value),
                "value": None if is_placeholder(value) else value,
            }
            ai = (layer.get("_ai") or {}).get(spec["key"])
            if ai:
                entry["ai"] = ai  # {confidence, explanation}
            found = (layer.get("_lookup") or {}).get(spec["key"])
            if found:
                entry["lookup"] = found  # {source, file / title, ...}
            entry["needs_review"] = bool(ai or found) and spec["key"] not in (layer.get("_reviewed") or [])
            for opt in ("help", "values", "columns"):
                if spec.get(opt):
                    entry[opt] = spec[opt]
            if editable_cols:
                entry["editable_columns"] = editable_cols
            fields.append(entry)
    return {"schemaVersion": block.get("schemaVersion"), "fields": fields}


def _spec_at(block: dict[str, Any], schema: dict[str, Any], path: str) -> tuple[dict, dict] | None:
    for prefix, layer, specs in _layers(block, schema):
        if path.startswith(prefix + "."):
            key = path[len(prefix) + 1:]
            spec = next((s for s in specs if s["key"] == key), None)
            return (layer, spec) if spec else None
    return None


def _mark_reviewed(layer: dict[str, Any], key: str) -> None:
    reviewed = layer.setdefault("_reviewed", [])
    if key not in reviewed:
        reviewed.append(key)


def mark_reviewed(block: dict[str, Any], paths: list[str], schema: dict[str, Any] | None = None) -> None:
    """Record that a person accepted these fields as they are."""
    schema = schema or load_schema()
    for path in paths:
        found = _spec_at(block, schema, path)
        if found:
            _mark_reviewed(found[0], found[1]["key"])


def apply(block: dict[str, Any], answers: dict[str, Any],
          schema: dict[str, Any] | None = None, *, by: str = "person") -> list[str]:
    """Write `answers` ({path: value}, as form() names the paths) into the
    block, in place. An empty value turns a field back into a placeholder.
    by="person" (the review, a web form) also marks the fields reviewed.
    Returns the problems; answers with a problem are not applied."""
    schema = schema or load_schema()
    problems = []
    for path, value in answers.items():
        found = _spec_at(block, schema, path)
        if found is None:
            problems.append(f"{path}: no such field")
            continue
        layer, spec = found
        cols = spec.get("human_columns")
        proposed = spec["key"] in (layer.get("_ai") or {})
        if spec["source"] not in EDITABLE_SOURCES and not cols and not is_placeholder(layer.get(spec["key"])) \
                and not proposed:
            problems.append(f"{path}: read from the {spec['source']}; change it there")
            continue
        if cols:  # e.g. metrics: only the formula / ideal value columns, matched by row name
            if not isinstance(value, list):
                problems.append(f"{path}: expected rows")
                continue
            if isinstance(value, dict):  # {"<name>": {formula, ideal_value}} instead of rows
                value = [{"name": k, **v} for k, v in value.items() if isinstance(v, dict)]
            by_name = {}
            for r in value:
                if isinstance(r, dict):
                    name = next((r.get(k) for k in ("name", "row", "metric", "key", "output") if r.get(k)), None)
                    by_name[name] = r
            for row in layer.get(spec["key"]) or []:
                for c in cols:
                    new = (by_name.get(row.get("name")) or {}).get(c, row.get(c))
                    row[c] = new if new not in (None, "") else f"‹{c.replace('_', ' ')}›"
            if by == "person":
                _mark_reviewed(layer, spec["key"])
            continue
        if value in (None, "", []):
            layer[spec["key"]] = placeholder(spec)
            continue
        t = spec["type"]
        if t == "list" and isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]
        if t == "enum" and value not in spec.get("values", []):
            problems.append(f"{path}: {value!r} is not one of {spec.get('values')}")
            continue
        if t == "object" and isinstance(value, str):  # edited as JSON text in the review
            try:
                value = json.loads(value)
            except ValueError as exc:
                problems.append(f"{path}: not valid JSON ({exc})")
                continue
        if t == "object" and not isinstance(value, dict):
            problems.append(f"{path}: expected an object")
            continue
        if t == "table" and not (isinstance(value, list) and all(isinstance(r, dict) for r in value)):
            problems.append(f"{path}: expected a list of rows (objects)")
            continue
        layer[spec["key"]] = value
        if by == "person":
            _mark_reviewed(layer, spec["key"])
    return problems


# --------------------------------------------------------------------------
# what the LLM is asked for, and what it answered


def ai_targets(block: dict[str, Any], schema: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The form fields the LLM should propose: editable, still (partly)
    placeholders, and not marked `ai: false` in the schema."""
    schema = schema or load_schema()
    no_ai = {(prefix, s["key"]) for prefix, _, specs in _layers(block, schema) for s in specs if s.get("ai") is False}
    targets = []
    for f in form(block, schema)["fields"]:
        prefix, key = f["path"].rsplit(".", 1)
        # also fields normally read from the run config but missing there
        # (e.g. the software version: the LLM reads the environment files)
        if not f["editable"] or not f["needs_value"] or (prefix, key) in no_ai:
            continue
        if f.get("editable_columns"):
            f["rows"] = [r.get("name") for r in f["value"] or []
                         if any(is_placeholder(r.get(c)) for c in f["editable_columns"])]
        targets.append(f)
    return targets


def llm_context(block: dict[str, Any], software_dir: str | None = None) -> dict[str, Any]:
    """What the LLM is told about the benchmark: the filled-in fields of the
    benchmark and of the implementation it is asked about."""
    def filled(layer: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in layer.items() if not k.startswith("_") and not is_placeholder(v)}
    impls = block.get("implementations") or {}
    names = [software_dir] if software_dir in impls else list(impls)
    return {"benchmark": filled(block.get("benchmark") or {}),
            "implementations": {n: filled(impls[n]) for n in names}}


def apply_proposals(block: dict[str, Any], proposals: list[dict[str, Any]],
                    schema: dict[str, Any] | None = None) -> list[str]:
    """Write the LLM's proposals into the placeholders, with their
    confidence and explanation (under _ai), not marked reviewed. A field
    filled in meanwhile is left alone. Returns the paths filled."""
    schema = schema or load_schema()
    targets = {t["path"] for t in ai_targets(block, schema)}
    filled = []
    for p in proposals:
        path, value = p.get("path"), p.get("value")
        if path not in targets or value in (None, "", []):
            continue
        layer, spec = _spec_at(block, schema, path)
        before = json.dumps(layer.get(spec["key"]), sort_keys=True, ensure_ascii=False)
        if apply(block, {path: value}, schema, by="llm"):
            continue  # did not fit the schema: stays a placeholder
        if json.dumps(layer.get(spec["key"]), sort_keys=True, ensure_ascii=False) == before:
            continue  # nothing usable in it
        layer.setdefault("_ai", {})[spec["key"]] = {
            "confidence": p.get("confidence"), "explanation": p.get("explanation", "")}
        filled.append(path)
    return filled
