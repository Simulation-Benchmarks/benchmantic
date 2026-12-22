# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""Which geometry picture wins: the authors' own, then the benchmark
repository or the source code, the cited paper, a drawing, Wikipedia; a
better source replaces a worse one, also in the repository's general
metadata; a 2D problem gets 2D pictures. Run with: python3 -m pytest tests"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_drawing as D  # noqa: E402
import test_lookup as T  # noqa: E402
from metadata import geometry, lookup  # noqa: E402

PNG = T.PNG
SVG = T.SVG


def _no_web(*a, **k):
    pytest.fail("asked the web")


def _with_wikimedia_picture(tmp_path, **extra):
    bench = T._bench(**extra)
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("wikimedia",), fetch=T.FakeWeb(),
                           fetch_bytes=T._bytes_web(), log=lambda m: None)
    assert bench["geometry_image_source"] == "wikimedia"
    return bench


def _code_tree(tmp_path):
    code = tmp_path / "openfoam-case"
    (code / "doc").mkdir(parents=True)
    (code / "images").mkdir()
    (code / "results").mkdir()
    (code / "images" / "annulus-setup.png").write_bytes(PNG)
    (code / "images" / "convergence.png").write_bytes(PNG)
    (code / "results" / "geometry_plot.png").write_bytes(PNG)        # in a results folder: ignored
    (code / "doc" / "case.md").write_text("# The case\n\nThe 2D cross-section:\n\n"
                                         "![2D cross-section of the domain](../images/annulus-setup.png)\n\n"
                                         "![Mesh convergence of the error](../images/convergence.png)\n")
    return code


def test_ranks():
    assert lookup.rank_of("user") < lookup.rank_of("code") == lookup.rank_of("repository") < lookup.rank_of("paper") \
        < lookup.rank_of("drawing") < lookup.rank_of("wikimedia")
    assert lookup.rank_of("drawing", checked=False) < lookup.rank_of("wikimedia")  # checked or not


def test_a_picture_in_the_source_code_is_found(tmp_path):
    code = _code_tree(tmp_path)
    found = geometry.repository_candidates(None, code_root=code, code_license="GPL-3.0-or-later", two_d=True)
    assert [c["file"] for c in found][0] == "images/annulus-setup.png"
    assert found[0]["source"] == "code" and found[0]["credit"] == "images/annulus-setup.png in the source code (openfoam-case)"
    assert all("results/" not in c["file"] and "convergence" not in c["file"] for c in found)


def test_latex_figures_without_a_suffix(tmp_path):
    code = tmp_path / "case"
    (code / "tex").mkdir(parents=True)
    (code / "tex" / "sketch.pdf").write_bytes(b"%PDF")
    (code / "tex" / "domain.svg").write_bytes(SVG)
    (code / "tex" / "report.tex").write_text("\\begin{figure}\\includegraphics[width=5cm]{domain}"
                                            "\\caption{Computational domain}\\end{figure}")
    found = geometry.repository_candidates(None, code_root=code)
    assert found[0]["file"] == "tex/domain.svg" and found[0]["description"] == "Computational domain"


def test_a_better_source_replaces_a_lower_one(tmp_path):
    bench = _with_wikimedia_picture(tmp_path)
    code = _code_tree(tmp_path)
    written = lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", implementation=code, fetch=_no_web,
                                     log=lambda m: None)
    assert bench["geometry_image_source"] == "code" and "geometry_figure" in written
    assert (tmp_path / "rc_geometry.png").exists() and not (tmp_path / "rc_geometry.svg").exists()
    # and nothing replaces it from a lower source now: Wikipedia is not even asked
    assert lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", fetch=_no_web, log=lambda m: None) == []


def test_a_person_s_own_picture_is_never_replaced(tmp_path):
    bench = T._bench(geometry_figure="my_annulus.svg")
    code = _code_tree(tmp_path)
    assert lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", implementation=code, fetch=_no_web,
                                  log=lambda m: None) == []
    assert bench["geometry_figure"] == "my_annulus.svg"


def test_the_run_config_s_picture_is_top_priority(tmp_path):
    bench = _with_wikimedia_picture(tmp_path)
    mine = tmp_path / "annulus.svg"
    mine.write_bytes(SVG)
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", fetch=_no_web, log=lambda m: None,
                           user_picture={"path": str(mine), "credit": "Sketch by the authors", "license": "CC-BY-4.0"})
    assert bench["geometry_image_source"] == "user"
    assert bench["geometry_image_credit"] == "Sketch by the authors" and bench["geometry_image_license"] == "CC-BY-4.0"
    assert lookup.picture_rank(bench) == 0
    assert lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", implementation=_code_tree(tmp_path),
                                  fetch=_no_web, log=lambda m: None) == []


def test_a_2d_problem_takes_no_3d_picture_from_wikipedia(tmp_path):
    msgs = []
    bench = T._bench(dimension="2D")
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("wikimedia",), fetch=T.FakeWeb(),
                           fetch_bytes=T._bytes_web(), log=msgs.append)
    assert "geometry_image_source" not in bench or bench["geometry_image_source"] != "wikimedia"
    assert any("not 2D" in m for m in msgs)
    flat = T._imageinfo("File:Annulus cross-section.svg", desc="2D cross-section of the gap")
    bench = T._bench(dimension="2D")
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("wikimedia",),
                           fetch=T.FakeWeb(lead=None, images=[flat]), fetch_bytes=T._bytes_web(), log=lambda m: None)
    assert bench["geometry_image_credit"].startswith("File:Annulus cross-section.svg")


def test_the_drawing_replaces_a_wikipedia_picture(tmp_path):
    bench = _with_wikimedia_picture(tmp_path)
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing", "wikimedia"),
                           drawer=D._plate_drawer, fetch=_no_web, log=lambda m: None)
    assert bench["geometry_image_source"] == "drawing"   # this benchmark's own domain, even unchecked


def test_the_repository_keeps_or_takes_the_picture_by_rank(tmp_path):
    import prepare_repository
    from metadata import platform

    plan = prepare_repository.Plan(out=tmp_path / "out", version="1.0.0")

    def block(source, credit):
        b = T._bench(geometry_figure="rc_geometry.svg", geometry_image_source=source, geometry_image_credit=credit,
                     _lookup={"geometry_figure": {"source": source}})
        return {"scope": "benchmark", "benchmark": b}

    old = block("wikimedia", "File:X.svg on Wikimedia Commons")
    new = block("code", "images/setup.png in the source code (case)")
    doc = {"@graph": [{"@id": "./"}]}
    platform.embed(doc, old)
    _, _, general = prepare_repository._update_general(("benchmark/1.0.0/rc_metadata.jsonld", doc, old),
                                                       new, {}, plan, on_conflict=lambda *a: "existing")
    assert general["benchmark"]["geometry_image_source"] == "code"
    assert any("geometry picture replaced" in n for n in plan.notes)

    plan = prepare_repository.Plan(out=tmp_path / "out", version="1.0.0")
    _, _, general = prepare_repository._update_general(("benchmark/1.0.0/rc_metadata.jsonld", doc, new),
                                                       old, {}, plan, on_conflict=lambda *a: pytest.fail("asked"))
    assert general["benchmark"]["geometry_image_source"] == "code"


def test_benchmantic_s_own_copy_is_not_a_repository_picture(tmp_path):
    repo = tmp_path / "rotating-cylinders"
    (repo / "benchmark" / "1.0.0").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "benchmark" / "1.0.0" / "rotating_cylinders_geometry.svg").write_bytes(SVG)  # the Wikipedia copy
    assert geometry.repository_candidates(repo) == []
    # an earlier run that took it for the repository's own: looked up again, replaced by the drawing
    bench = T._bench(geometry_figure="rotating_cylinders_geometry.svg", geometry_image_source="repository",
                     _lookup={"geometry_figure": {"source": "benchmark repository",
                                                  "file": "benchmark/1.0.0/rotating_cylinders_geometry.svg"}})
    assert lookup.picture_rank(bench) == float("inf")
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", repository=repo, sources=("repository", "drawing"),
                           drawer=D._plate_drawer, fetch=_no_web, log=lambda m: None)
    assert bench["geometry_image_source"] == "drawing"
