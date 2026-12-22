# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""review_table.py / review_server.py: the one review of a run -- in the
browser or in review.xlsx -- and its way back into the JSON files.
Run with: python3 -m pytest tests"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import review_table  # noqa: E402
from metadata import platform  # noqa: E402

EXAMPLE = ROOT / "examples" / "taylor-couette-flow"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """The Taylor-Couette example, run in a copy (its stored LLM answers: no LLM call)."""
    example = tmp_path / "taylor-couette-flow"
    shutil.copytree(EXAMPLE, example)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "")
    import workflow
    with pytest.raises(SystemExit) as exc:
        workflow.main(["--config", str(example / "benchmantic.yaml"), "--no-mardi-lookup", "--platform",
                       "--no-platform-ai", "--no-platform-lookup", "--skip-check"])
    assert exc.value.code in (0, None)
    return tmp_path / "outputs" / "dumux", example / "container" / "taylorcouette"


def _tables(review: dict) -> dict:
    """The review as the page sends it back: {table id: [{column: text}]}."""
    out = {}
    for s in review["sections"]:
        if s["id"]:
            names = [c["name"] for c in s["columns"]]
            out[s["id"]] = [dict(zip(names, r["cells"])) for r in s["rows"]]
    return out


def _plain(tables: dict) -> dict:
    """Without the required marks, for editing by name (the apply accepts both)."""
    return review_table._unmark(tables)


def _edit(tables: dict) -> None:
    for row in tables["parameters"]:
        if row["Input"] == "Grid.Cells0":
            row["Name"] = "radial_cells"
    for row in tables["benchmark"]:
        if row["Field"] == "Verification or validation":
            row["Value"] = "verification"
        if row["Field"] == "Dimension":
            row["Value"] = "4D"
    tables["benchmark.boundary_conditions"] = [{"Boundary": "inner cylinder", "Condition": "Dirichlet",
                                                "Value": "u = Ω R"}]
    for row in tables["implementations.dumux"]:
        if row["Field"] == "Solver":
            row["Value"] = "Newton"


def _assert_applied(out: Path, implementation: Path) -> None:
    bench = (out / "taylor_couette_problem_benchmark.jsonld").read_text()
    assert '"radial_cells"' in bench and '"cells_radial"' not in bench
    assert "radial_cells" in (out / "Snakefile").read_text()
    cache = json.loads((implementation / ".parameter_metadata_cache.json").read_text())
    assert any(c["semantic_name"] == "radial_cells" for c in cache)
    block = platform.read_block(json.loads((out / "taylor_couette_problem_dataset.jsonld").read_text()))
    assert block["benchmark"]["vv_type"] == "verification"
    assert platform.is_placeholder(block["benchmark"]["dimension"])  # 4D refused
    assert block["benchmark"]["boundary_conditions"] == [
        {"boundary": "inner cylinder", "condition": "Dirichlet", "value": "u = Ω R"}]
    assert block["implementations"]["dumux"]["solver"] == "Newton"


def test_the_review_names_and_explains_every_field(run):
    out, _ = run
    review = review_table.build_review(out)
    ids = [s["id"] for s in review["sections"]]
    for tid in ("parameters", "metrics", "links", "benchmark", "benchmark.boundary_conditions",
                "implementations.dumux"):
        assert tid in ids
    bench = next(s for s in review["sections"] if s["id"] == "benchmark")
    assert [c["name"] for c in bench["columns"]] == ["Field", "What to write", "Value", "Check"]
    vv = next(r for r in bench["rows"] if r["cells"][0] == "Verification or validation *")
    assert vv["cells"][1].startswith("verification: results are compared")
    assert vv["choices"]["Value"] == ["verification", "validation"]
    assert (out / "review.xlsx").exists() and not (out / "review.md").exists()
    assert (out / "description.md").exists()


def test_excel_review_goes_back_into_the_json_files(run):
    out, implementation = run
    import openpyxl

    xlsx = out / "review.xlsx"
    wb = openpyxl.load_workbook(xlsx)
    assert "Read me" in wb.sheetnames and wb["_ids"].sheet_state == "hidden"
    tables = _plain(_tables(review_table.build_review(out)))
    _edit(tables)
    # write the edits into the sheets, as a person would in Excel
    ids = {tid: name for name, tid in wb["_ids"].iter_rows(values_only=True)}
    for tid, rows in tables.items():
        ws = wb[ids[tid]]
        headers = [review_table._plain(c.value) for c in ws[1]]
        ws.delete_rows(2, ws.max_row)
        for r in rows:
            ws.append([r.get(h, "") for h in headers])
    wb.save(xlsx)

    code, messages = review_table.apply_tables(out, review_table.read_excel(xlsx))
    assert code == 1 and any("4D" in m for m in messages)  # the rest applied
    _assert_applied(out, implementation)

    # applying the unchanged review again changes nothing
    review_table.write_excel(out)
    before = (out / "taylor_couette_problem_benchmark.jsonld").read_text()
    assert review_table.apply_tables(out, review_table.read_excel(xlsx))[0] == 0
    assert (out / "taylor_couette_problem_benchmark.jsonld").read_text() == before


def test_browser_review_saves_through_the_server(run):
    import review_server
    from http.server import ThreadingHTTPServer

    out, implementation = run
    ref: dict = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), review_server.make_handler(out, "secret", ref))
    ref["server"] = server
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError):  # no token, no review
            urllib.request.urlopen(base + "/review.json")
        get = urllib.request.Request(base + "/review.json", headers={"X-Review-Token": "secret"})
        tables = _plain(_tables(json.load(urllib.request.urlopen(get))))
        _edit(tables)
        post = urllib.request.Request(base + "/save", data=json.dumps({"tables": tables}).encode(), method="POST",
                                      headers={"X-Review-Token": "secret", "Content-Type": "application/json"})
        answer = json.load(urllib.request.urlopen(post, timeout=600))
        assert not answer["ok"] and any("4D" in m for m in answer["messages"])
        _assert_applied(out, implementation)
        page = urllib.request.urlopen(base + "/?t=secret").read().decode()
        assert "<title>benchmantic review</title>" in page
    finally:
        server.shutdown()


def test_mapping_shows_what_an_expression_gives():
    """The rotating-cylinders case: DuMux's Cells0 is two values ('40 40'),
    so '{cells_radial}' is wrong and '{cells_radial // 2} {cells_radial // 2}' right."""
    configs = [{"id": c, "values": {"cells_radial": c, "inner_radius": 1.0, "outer_radius": 2.0}}
               for c in (20, 40, 80)]
    assert review_table._mapping_result("{cells_radial}", "40 40", configs) == (
        "20 / 40 / 80", "⚠ gives 1 value(s), the code has 2")
    assert review_table._mapping_result("{cells_radial // 2} {cells_radial // 2}", "40 40", configs) == (
        "10 10 / 20 20 / 40 40", "")
    assert review_table._mapping_result("{inner_radius} {outer_radius}", "1.0 1.5 2.0", configs)[1] == \
        "⚠ gives 2 value(s), the code has 3"
    # the rotating-cylinders case: code '80 80' is none of the configurations -- no ⚠
    assert not review_table._mapping_result("{cells_radial // 2} {cells_radial - cells_radial // 2}",
                                            "80 80", configs)[1].startswith("⚠")
    assert review_table._mapping_result(None, "1.0", configs) == ("", "")


def test_required_fields_are_marked_and_still_applied(run):
    out, _ = run
    review = review_table.build_review(out)
    params = next(s for s in review["sections"] if s["id"] == "parameters")
    assert [c["name"] for c in params["columns"]][:3] == ["Input", "Name *", "Unit *"]
    bench = next(s for s in review["sections"] if s["id"] == "benchmark")
    assert any(r["cells"][0] == "Verification or validation *" for r in bench["rows"])
    tables = _tables(review)
    for row in tables["benchmark"]:
        if row["Field"] == "Verification or validation *":
            row["Value"] = "validation"
    review_table.apply_tables(out, tables)
    block = platform.read_block(json.loads((out / "taylor_couette_problem_dataset.jsonld").read_text()))
    assert block["benchmark"]["vv_type"] == "validation"


def test_saving_never_asks_the_llm(run, monkeypatch):
    """A rebuild after the review uses the stored answers: clear-cache in the run
    config is ignored, and a missing answer stops it instead of asking the LLM."""
    out, implementation = run
    record = review_table.load_run(out)
    record["argv"] = record["argv"] + ["--clear-cache"]  # as if the run config said clear-cache: true
    (out / review_table.RUN_RECORD).write_text(json.dumps(record))
    assert review_table.rebuild_outputs(record) == 0
    assert (implementation / ".parameter_metadata_cache.json").exists()

    (implementation / ".parameter_metadata_cache.json").unlink()  # an answer the review does not have
    assert review_table.rebuild_outputs(record) != 0


def test_a_config_field_filled_by_the_llm_is_reviewed_in_the_table(run):
    """The software version, missing in the run config, proposed by the LLM:
    a row of the table (not 'change it in the run config'), and editable."""
    out, _ = run
    ds = out / "taylor_couette_problem_dataset.jsonld"
    doc = json.loads(ds.read_text())
    block = platform.read_block(doc)
    block["implementations"]["dumux"]["software_version"] = "3.11"
    block["implementations"]["dumux"]["_ai"] = {"software_version": {"confidence": 0.5, "explanation": "guess"}}
    platform.embed(doc, block)
    ds.write_text(json.dumps(doc))
    sw = next(s for s in review_table.build_review(out)["sections"] if s["id"] == "implementations.dumux")
    row = next(r for r in sw["rows"] if r["cells"][0].startswith("Version"))
    assert row["cells"][2] == "3.11" and row["cells"][3].startswith("⚠ 50%")
    assert not any(n.startswith("Version:") for n in sw.get("notes") or [])
    tables = _plain(_tables(review_table.build_review(out)))
    for r in tables["implementations.dumux"]:
        if r["Field"] == "Version":
            r["Value"] = "3.9"
    review_table.apply_tables(out, tables)
    assert platform.read_block(json.loads(ds.read_text()))["implementations"]["dumux"]["software_version"] == "3.9"


def test_the_review_shows_the_geometry_picture(run):
    import review_server
    from http.server import ThreadingHTTPServer

    out, _ = run
    dataset = next(out.glob("*_dataset.jsonld"))
    doc = json.loads(dataset.read_text())
    block = platform.read_block(doc)
    block["benchmark"].update(geometry_figure="rc_geometry.svg", geometry_image_credit="Drawn by benchmantic",
                              geometry_image_license="MIT")
    platform.embed(doc, block)
    dataset.write_text(json.dumps(doc))
    (out / "rc_geometry.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    (out / "secret.txt").write_text("not a picture")

    rows = [r for s in review_table.build_review(out)["sections"] for r in s.get("rows", []) if r.get("picture")]
    assert [(r["picture"], r["picture_credit"]) for r in rows] == [("rc_geometry.svg", "Drawn by benchmantic · MIT")]

    ref: dict = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), review_server.make_handler(out, "secret", ref))
    ref["server"] = server
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        answer = urllib.request.urlopen(base + "/picture?name=rc_geometry.svg&t=secret")
        assert answer.headers["Content-Type"] == "image/svg+xml" and answer.read().startswith(b"<svg")
        assert "default-src 'none'" in answer.headers["Content-Security-Policy"]
        for bad in ("secret.txt", "../../etc/passwd", "rc_geometry.svg&t=wrong"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + "/picture?name=" + bad + ("" if "&t=" in bad else "&t=secret"))
    finally:
        server.shutdown()
