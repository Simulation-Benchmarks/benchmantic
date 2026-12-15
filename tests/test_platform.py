# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""platform_metadata.py / metadata.platform: the extra file for the model
validation platform. Run with: python3 -m pytest tests"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import platform_metadata  # noqa: E402
from metadata import platform  # noqa: E402


def _param(pid, label, value, unit="unit:M"):
    key = "has numerical value" if isinstance(value, (int, float)) else "has string value"
    return {"@id": pid, "@type": "numerical parameter", "label": label, key: value, "has unit": {"@id": unit}}


def _benchmark_graph(metric_unit="unit:M"):
    return {"@context": {}, "@graph": [
        {"@id": "./", "@type": "schema:Dataset", "name": "plate with hole", "description": "\\brief A plate.\n\nMore.",
         "license": {"@id": "https://spdx.org/licenses/MIT.html"}},
        {"@id": "https://spdx.org/licenses/MIT.html", "name": "MIT"},
        {"@id": "local:bm", "@type": "m4i:Benchmark", "label": "plate with hole", "schema:version": "1.1.0",
         "evaluates": [{"@id": "local:m1"}], "has parameter set": [{"@id": "local:c1"}, {"@id": "local:c2"}],
         "investigates": {"@id": "https://portal.mardi4nfdi.de/entity/Q1"}},
        {"@id": "https://portal.mardi4nfdi.de/entity/Q1", "label": "Kirsch problem"},
        {"@id": "local:m1", "@type": "numerical variable", "label": "l2_error", "has unit": {"@id": metric_unit}},
        _param("local:r", "radius", 0.33), _param("local:h1", "element_size", 0.1), _param("local:h2", "element_size", 0.05),
        {"@id": "local:c1", "@type": "m4i:ParameterSet", "identifier": "h0.1", "has part": [{"@id": "local:r"}, {"@id": "local:h1"}]},
        {"@id": "local:c2", "@type": "m4i:ParameterSet", "identifier": "h0.05", "has part": [{"@id": "local:r"}, {"@id": "local:h2"}]},
        {"@id": "local:software", "@type": "tool", "label": "FEniCS"},
    ]}


CONFIG = {"software": "FEniCS", "container": "img:1",
          "repository": {"name": "plate-with-hole", "title": "Linear-elastic plate with hole",
                         "software_version": "0.9.0", "authors": ["Ada Lovelace; 0000-0002-1825-0097; Uni"]}}


DATASET = {"@context": {"schema": "http://schema.org/"}, "@graph": [
    {"@id": "./", "@type": "schema:Dataset", "name": "plate with hole",
     "schema:softwareRequirements": ["dolfinx@abc123"]}]}


def _write(tmp_path, graph, name="plate_benchmark.jsonld"):
    path = tmp_path / name
    path.write_text(json.dumps(graph))
    if name.endswith("_benchmark.jsonld"):
        (tmp_path / name.replace("_benchmark", "_dataset")).write_text(json.dumps(DATASET))
    return path


def _block(dataset_path):
    return platform_metadata.read_block(dataset_path)


def test_reads_description_and_config(tmp_path):
    bench = _write(tmp_path, _benchmark_graph())
    out = platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    stored = json.loads(out.read_text())
    assert out.name == "plate_dataset.jsonld"
    assert stored["@context"]["platformMetadata"]["@type"] == "@json"
    assert stored["@context"]["schema"] == "http://schema.org/"  # the rest of the file is untouched
    doc = _block(out)
    b = doc["benchmark"]
    assert b["title"] == "Linear-elastic plate with hole"
    assert b["version"] == "1.1.0" and "license" not in b and "authors" not in b
    assert b["research_problem"] == {"label": "Kirsch problem", "id": "https://portal.mardi4nfdi.de/entity/Q1"}
    assert [r["name"] for r in b["model_parameters"]] == ["radius"]
    assert b["numerical_parameters"][0]["values"] == [0.1, 0.05]
    assert b["plot_defaults"]["x_options"] == ["element_size"]
    assert b["metrics"][0]["formula"] == "‹formula›"
    assert platform.is_placeholder(b["vv_type"])
    impl = doc["implementations"]["fenics"]
    assert impl["software_version"] == "0.9.0" and impl["workflow"] == "Snakemake · fenics/Snakefile"
    assert impl["license"] == "MIT"  # authors and license belong to an implementation
    assert impl["authors"][0]["orcid"] == "https://orcid.org/0000-0002-1825-0097"
    assert impl["dependencies"] == ["dolfinx@abc123"]


def test_regenerating_keeps_what_people_wrote(tmp_path):
    bench = _write(tmp_path, _benchmark_graph())
    out = platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    stored = json.loads(out.read_text())
    doc = platform.read_block(stored)
    doc["benchmark"]["vv_type"] = "verification"
    doc["benchmark"]["metrics"][0]["formula"] = "||u_h - u||"
    doc["implementations"]["fenics"]["solver"] = "direct LU"
    out.write_text(json.dumps(stored))

    platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    platform_metadata.generate(bench, config={}, software_name="kratos", quiet=True)
    doc = _block(out)
    assert doc["benchmark"]["vv_type"] == "verification"
    assert doc["benchmark"]["metrics"][0]["formula"] == "||u_h - u||"
    assert doc["benchmark"]["title"] == "Linear-elastic plate with hole"  # not replaced by the fallback
    assert doc["implementations"]["fenics"]["solver"] == "direct LU"
    assert set(doc["implementations"]) == {"fenics", "kratos"}


def test_rewritten_dataset_file_gets_previous_values_back(tmp_path):
    """describe_benchmark rewrites the dataset file; workflow.py passes the
    block from before as `previous`."""
    bench = _write(tmp_path, _benchmark_graph())
    out = platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    stored = json.loads(out.read_text())
    platform.read_block(stored)["benchmark"]["domain"] = "quarter plate"
    previous = platform.read_block(stored)

    out.write_text(json.dumps(DATASET))  # as describe_benchmark leaves it
    platform_metadata.generate(bench, config=CONFIG, software_name="fenics", previous=previous, quiet=True)
    assert _block(out)["benchmark"]["domain"] == "quarter plate"


def test_check(tmp_path):
    bench = _write(tmp_path, _benchmark_graph())
    out = platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    doc = _block(out)
    src = platform.sources_from_files(bench)

    assert not [m for lvl, m in platform.check(doc, benchmark_src=src) if lvl == "error"]
    assert any("vv_type" in m for lvl, m in platform.check(doc, strict=True) if lvl == "error")

    doc["benchmark"]["vv_type"] = "maybe"
    doc["benchmark"]["published"] = "2026-10-16"
    errors = [m for lvl, m in platform.check(doc) if lvl == "error"]
    assert any("vv_type" in m and "not one of" in m for m in errors)
    assert any("run field" in m for m in errors)

    changed = _write(tmp_path / "..", _benchmark_graph(metric_unit="unit:MilliM"), "changed_benchmark.jsonld")
    stale = platform.check(_block(out), benchmark_src=platform.sources_from_files(changed))
    assert any("stale" in m for _, m in stale)


def test_schema_sources_are_readable():
    schema = platform.load_schema()
    for fields in schema["layers"].values():
        for spec in fields:
            if spec["source"] in ("description", "dataset"):
                assert spec["from"] in platform.EXTRACTORS, spec["key"]
            if spec.get("fallback"):
                assert spec["fallback"] in platform.EXTRACTORS, spec["key"]


def test_form_and_apply(tmp_path):
    bench = _write(tmp_path, _benchmark_graph())
    out = platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    block = _block(out)
    fields = {f["path"]: f for f in platform.form(block)["fields"]}
    assert fields["benchmark.vv_type"]["editable"] and fields["benchmark.vv_type"]["needs_value"]
    assert not fields["benchmark.title"]["editable"]
    assert fields["benchmark.metrics"]["editable_columns"] == ["formula", "ideal_value"]
    assert "implementations.fenics.solver" in fields

    problems = platform.apply(block, {
        "benchmark.vv_type": "verification",
        "benchmark.regime": "Static, Linear",
        "benchmark.metrics": [{"name": "l2_error", "formula": "||u_h - u||", "unit": "ignored"}],
        "benchmark.dimension": "4D",
        "benchmark.title": "no",
    })
    assert len(problems) == 2 and any("4D" in p for p in problems) and any("title" in p for p in problems)
    assert block["benchmark"]["vv_type"] == "verification"
    assert block["benchmark"]["regime"] == ["Static", "Linear"]
    assert block["benchmark"]["metrics"][0]["formula"] == "||u_h - u||"
    assert block["benchmark"]["metrics"][0]["unit"] == "unit:M"  # read-only columns untouched

    platform.apply(block, {"benchmark.vv_type": ""})
    assert platform.is_placeholder(block["benchmark"]["vv_type"])


def test_llm_proposals(tmp_path, monkeypatch):
    """The LLM fills the placeholders it may (not the DOI or the figure);
    its answers are checked against the schema, kept with their confidence,
    and count as reviewed only once a person has seen them."""
    from ai import platform_inference

    bench = _write(tmp_path, _benchmark_graph())
    out = platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    targets = platform.ai_targets(_block(out))
    paths = {t["path"] for t in targets}
    assert "benchmark.vv_type" in paths and "benchmark.metrics" in paths
    assert "benchmark.doi" not in paths and "benchmark.geometry_figure" not in paths

    seen = {}

    def fake_query(**kw):
        seen["prompt"] = kw["prompt"]
        return kw["validator"]([
            {"path": "benchmark.vv_type", "value": "verification", "confidence": 0.95, "explanation": "exact solution"},
            {"path": "benchmark.dimension", "value": "5D", "confidence": 0.9},          # not allowed: dropped
            {"path": "benchmark.regime", "value": ["Static"], "confidence": 0.5},
            {"path": "benchmark.metrics", "value": [{"name": "l2_error", "formula": "||u_h-u||", "ideal_value": "0"}],
             "confidence": 0.8},
            {"path": "implementations.fenics.solver", "value": "direct LU", "confidence": 0.6},
            {"path": "benchmark.doi", "value": "10.1234/made-up", "confidence": 0.9},   # not asked: dropped
        ])
    monkeypatch.setattr(platform_inference, "_query_llm_json_array", fake_query)
    impl = tmp_path / "impl"
    impl.mkdir()
    (impl / "demo.py").write_text("solver = 'lu'\n")
    filled = platform_metadata.fill_with_ai(out, implementation=impl, provider="groq", quiet=True)
    assert "demo.py" in seen["prompt"] and "solver = 'lu'" in seen["prompt"]
    assert set(filled) == {"benchmark.vv_type", "benchmark.regime", "benchmark.metrics", "implementations.fenics.solver"}

    b = _block(out)
    assert b["benchmark"]["vv_type"] == "verification" and platform.is_placeholder(b["benchmark"]["dimension"])
    assert platform.is_placeholder(b["benchmark"]["doi"])
    assert b["benchmark"]["_ai"]["vv_type"]["confidence"] == 0.95
    fields = {f["path"]: f for f in platform.form(b)["fields"]}
    assert fields["benchmark.vv_type"]["needs_review"] and not fields["benchmark.vv_type"]["needs_value"]

    # a person's answer (the review / a web form) replaces a proposal and counts as reviewed
    block = _block(out)
    platform.apply(block, {"implementations.fenics.solver": "iterative CG"})
    platform.mark_reviewed(block, ["benchmark.regime"])
    stored = json.loads(out.read_text())
    platform.embed(stored, block)
    out.write_text(json.dumps(stored))
    b = _block(out)
    assert b["implementations"]["fenics"]["solver"] == "iterative CG"
    assert "solver" in b["implementations"]["fenics"]["_reviewed"]
    assert "regime" in b["benchmark"]["_reviewed"] and "vv_type" not in b["benchmark"]["_reviewed"]

    # regenerating keeps proposals and reviews
    platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    b = _block(out)
    assert b["benchmark"]["_ai"]["vv_type"]["confidence"] == 0.95 and "regime" in b["benchmark"]["_reviewed"]
    assert b["benchmark"]["metrics"][0]["formula"] == "||u_h-u||"


def test_software_version_from_environment_files(tmp_path):
    """Missing in the run config: read from the Dockerfile / conda / dune.module
    (no LLM), and the review says where it was found."""
    from metadata import environment

    impl = tmp_path / "impl" / "code"
    impl.mkdir(parents=True)
    (tmp_path / "impl" / "Dockerfile").write_text(
        "FROM ubuntu:22.04\nRUN git clone -b releases/3.9 https://git.iws.uni-stuttgart.de/dumux-repositories/dumux.git\n")
    found = environment.version_of("DuMux", impl)
    assert found.version == "3.9" and found.where() == "../Dockerfile line 2"
    (impl / "environment.yml").write_text("dependencies:\n  - fenics-dolfinx=0.9.0\n")
    assert environment.version_of("FEniCS", impl).version == "0.9.0"

    bench = _write(tmp_path, _benchmark_graph())
    config = {**CONFIG, "software": "DuMux", "repository": {k: v for k, v in CONFIG["repository"].items()
                                                            if k != "software_version"}}
    out = platform_metadata.generate(bench, config=config, software_name="dumux", implementation=impl, quiet=True)
    impl_block = _block(out)["implementations"]["dumux"]
    assert impl_block["software_version"] == "3.9"
    assert impl_block["_found"]["software_version"] == "../Dockerfile line 2"


def test_new_platform_fields_are_asked(tmp_path):
    """The fields the dashboard needs and the RO-Crates lacked (geometry
    caption, main dimensions, tag meanings, configuration notes, solvers,
    stopping rule, tool-specific settings) are in the block and the LLM is
    asked for them; the caption is for a person to write but the LLM may
    propose it too."""
    bench = _write(tmp_path, _benchmark_graph())
    out = platform_metadata.generate(bench, config=CONFIG, software_name="fenics", quiet=True)
    block = _block(out)
    paths = {t["path"] for t in platform.ai_targets(block)}
    for path in ("benchmark.domain_quantities", "benchmark.tag_meanings",
                 "benchmark.configuration_notes", "benchmark.geometry_caption"):
        assert path in paths, path
    impl = next(iter(block["implementations"]))
    for key in ("nonlinear_solver", "linear_solver", "stopping_rule", "settings"):
        assert f"implementations.{impl}.{key}" in paths, key
