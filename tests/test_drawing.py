# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""metadata.drawing and the drawing step of the lookup: a drawing
description is checked against the metadata and drawn as SVG.
Run with: python3 -m pytest tests"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from metadata import drawing, lookup, platform  # noqa: E402

EXAMPLE = ROOT / "examples" / "taylor-couette-flow"
DOCS = (EXAMPLE / "documentation.md").read_text(encoding="utf-8")

ANNULUS = {"title": "Annulus between two concentric cylinders", "elements": [
    {"type": "region", "shape": "ring", "center": [0, 0], "r_inner": 1, "r_outer": 2, "material": "fluid"},
    {"type": "region", "shape": "circle", "center": [0, 0], "r": 1, "material": "solid"},
    {"type": "radius", "center": [0, 0], "r": 1, "angle": -25, "label": "R_1"},
    {"type": "radius", "center": [0, 0], "r": 2, "angle": -70, "label": "R_2"},
    {"type": "rotation", "center": [0, 0], "r": 1, "angle": 70, "direction": "ccw", "label": "\\Omega_1"},
]}


def test_tokens_and_values_from_the_documentation():
    assert drawing.token("\\Omega_{1}") == drawing.token("Ω₁") == drawing.token("$\\Omega_1$") == "omega1"
    values = drawing.known_values([], DOCS)
    assert values["R1"] == 1.0 and values["R2"] == 2.0 and values["Omega1"] == 100.0
    rows = [{"name": "Inner radius $R_1$", "value": "1", "unit": "m"}, {"name": "Outer radius", "value": "x"}]
    assert drawing.known_values(rows) == {"R1": 1.0}


def test_the_annulus_is_drawn():
    clean, svg = drawing.draw(ANNULUS, context=DOCS, values=drawing.known_values([], DOCS))
    assert svg.startswith("<svg") and "<title>Annulus between two concentric cylinders</title>" in svg
    assert 'fill-rule="evenodd"' in svg                     # the ring has a hole
    assert ">R<tspan" in svg and ">Ω<tspan" in svg          # R_1 and \Omega_1 as symbols with subscripts
    assert "<script" not in svg
    assert clean["elements"][0]["material"] == "fluid"


def test_labels_the_metadata_does_not_name_and_wrong_lengths_are_refused():
    bad = copy.deepcopy(ANNULUS)
    bad["elements"][3]["r"] = 3                              # R_2 is 2 in the documentation
    bad["elements"][4]["label"] = "\\omega_7"
    with pytest.raises(drawing.DrawingError) as err:
        drawing.draw(bad, context=DOCS, values=drawing.known_values([], DOCS))
    assert "R_2 is drawn 3 long, but the metadata says 2" in str(err.value)
    assert "'\\\\omega_7' is not something the metadata names" in str(err.value)


@pytest.mark.parametrize("spec, problem", [
    ({"elements": []}, "1 to 60 elements"),
    ({"elements": [{"type": "photo"}]}, "unknown type"),
    ({"elements": [{"type": "region", "shape": "ring", "center": [0, 0], "r_inner": 2, "r_outer": 1}]}, "r_inner < r_outer"),
    ({"elements": [{"type": "region", "shape": "circle", "center": [0, "x"], "r": 1}]}, "not a number"),
    ({"elements": [{"type": "dimension", "from": [0, 0], "to": [0, 0]}]}, "same point"),
    ({"elements": [{"type": "region", "shape": "circle", "center": [0, 0], "r": 1, "label": "x" * 50}]}, "short text"),
])
def test_descriptions_that_cannot_be_drawn(spec, problem):
    with pytest.raises(drawing.DrawingError, match=problem):
        drawing.check(spec)


def test_text_in_labels_and_titles_is_escaped():
    spec = {"title": "<script>alert(1)</script>", "elements": [
        {"type": "region", "shape": "rectangle", "corner": [0, 0], "width": 2, "height": 1, "label": "<b>"}]}
    svg = drawing.render(drawing.check(spec))
    assert "<script>" not in svg and "&lt;script&gt;" in svg and "&lt;b&gt;" in svg


def test_drawing_inputs_find_the_documentation_and_the_mesh_parameters():
    docs, code = lookup.drawing_inputs(None, EXAMPLE / "container" / "taylorcouette")
    assert "Taylor-Couette Flow" in docs
    assert "Radial0 = 1.0 2.0" in code
    assert code.count("params.input") == 1                    # one of each name


def _bench(**extra):
    b = {"title": "Rotating cylinders", "summary": "Flow between two rotating cylinders, R_1 and R_2."}
    for spec in platform.load_schema()["layers"]["benchmark"]:
        b.setdefault(spec["key"], platform.placeholder(spec))
    b.update(extra)
    return b


def test_the_llm_describes_the_drawing_and_benchmantic_draws_it(tmp_path):
    asked = []

    def drawer(bench, *, docs="", code=""):
        asked.append((docs, code))
        from ai.drawing_inference import context_text, values_of
        clean, svg = drawing.draw(ANNULUS, context=context_text(bench, docs) + code, values=values_of(bench, docs))
        return {"drawing": clean, "svg": svg, "confidence": 0.8, "explanation": "from params.input"}

    bench = _bench()
    written = lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing", "wikimedia"),
                                     implementation=EXAMPLE / "container" / "taylorcouette", drawer=drawer,
                                     fetch=lambda *a: pytest.fail("Wikipedia asked"), log=lambda m: None)
    assert "Radial0" in asked[0][1]
    assert bench["geometry_figure"] == "rc_geometry.svg"
    assert (tmp_path / "rc_geometry.svg").read_text().startswith("<svg")
    assert bench["geometry_image_source"] == "drawing"
    assert bench["geometry_image_credit"] == "Drawn by benchmantic from the benchmark's metadata"
    assert bench["geometry_drawing"]["title"] == "Annulus between two concentric cylinders"
    assert bench["_ai"]["geometry_drawing"]["confidence"] == 0.8
    assert {"geometry_drawing", "geometry_figure"} <= set(written)

    # edited in the review, then redrawn without the LLM
    bench["geometry_drawing"]["elements"][0]["material"] = "domain"
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing",), refresh=True,
                           implementation=EXAMPLE / "container" / "taylorcouette", drawer=None, log=lambda m: None)
    assert COLOR_DOMAIN in (tmp_path / "rc_geometry.svg").read_text()


COLOR_DOMAIN = drawing.COLORS["domain"]


def test_an_edited_description_that_does_not_fit_is_not_drawn(tmp_path):
    bad = copy.deepcopy(ANNULUS)
    bad["elements"][3]["r"] = 5
    msgs = []
    bench = _bench(geometry_drawing=bad)
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing",),
                           implementation=EXAMPLE / "container" / "taylorcouette", log=msgs.append)
    assert any("does not fit the metadata" in m and "R_2 is drawn 5 long" in m for m in msgs)
    assert not (tmp_path / "rc_geometry.svg").exists()


def test_without_an_llm_the_next_source_follows(tmp_path):
    import test_lookup as T
    msgs = []
    bench = T._bench()
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing", "wikimedia"), fetch=T.FakeWeb(),
                           fetch_bytes=T._bytes_web(), log=msgs.append)
    assert bench["geometry_image_source"] == "wikimedia"
    assert any("no LLM to describe the geometry" in m for m in msgs)


def test_the_llm_is_asked_again_when_its_drawing_does_not_fit(monkeypatch):
    from ai import drawing_inference

    bad = copy.deepcopy(ANNULUS)
    bad["elements"][3]["r"] = 4

    def fake_query(**kw):
        with pytest.raises(ValueError, match="does not fit the metadata"):
            kw["validator"]([{"drawing": bad, "confidence": 0.9}])
        return kw["validator"]([{"drawing": ANNULUS, "confidence": 0.9, "explanation": "ok"}])

    monkeypatch.setattr(drawing_inference, "_query_llm_json_array", fake_query)
    result = drawing_inference.propose(_bench(), docs=DOCS, code="", provider="groq")
    assert result["svg"].startswith("<svg") and result["confidence"] == 0.9


PLATE = {"title": "Quarter of a plate with a hole", "elements": [
    {"type": "region", "shape": "rectangle", "corner": [0, 0], "width": 4, "height": 4, "material": "solid"},
    {"type": "region", "shape": "circle", "center": [0, 0], "r": 1, "material": "empty"},
    {"type": "radius", "center": [0, 0], "r": 1, "angle": 45, "label": "a"},
    {"type": "dimension", "from": [0, 0], "to": [4, 0], "offset": -0.5, "label": "L"}]}


def _plate_drawer(bench, *, docs="", code=""):
    clean, svg = drawing.draw(PLATE)
    return {"drawing": clean, "svg": svg, "confidence": 0.6, "explanation": ""}


def test_checked_lengths():
    values = drawing.known_values([], DOCS)
    assert drawing.checked_lengths(ANNULUS, values) == ["R_1", "R_2"]
    assert drawing.checked_lengths(PLATE, values) == []


def test_a_drawing_comes_before_wikipedia_even_with_no_checked_length(tmp_path):
    import test_lookup as T
    bench = T._bench()
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing", "wikimedia"), drawer=_plate_drawer,
                           fetch=lambda *a: pytest.fail("Wikipedia asked"), fetch_bytes=T._bytes_web(),
                           log=lambda m: None)
    assert bench["geometry_image_source"] == "drawing"
    assert bench["_lookup"]["geometry_figure"]["checked"] == "no length checked"  # said in the review


def test_without_an_llm_wikipedia_is_the_last_resort(tmp_path):
    import test_lookup as T
    bench = T._bench()
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="ph", sources=("drawing", "wikimedia"), drawer=None,
                           fetch=T.FakeWeb(), fetch_bytes=T._bytes_web(), log=lambda m: None)
    assert bench["geometry_image_source"] == "wikimedia"


def test_a_checked_drawing_comes_before_wikipedia_and_says_what_was_checked(tmp_path):
    def drawer(bench, *, docs="", code=""):
        clean, svg = drawing.draw(ANNULUS, context=DOCS, values=drawing.known_values([], DOCS))
        return {"drawing": clean, "svg": svg, "confidence": 0.8, "explanation": ""}
    bench = _bench()
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing", "wikimedia"), drawer=drawer,
                           implementation=EXAMPLE / "container" / "taylorcouette",
                           fetch=lambda *a: pytest.fail("Wikipedia asked"), log=lambda m: None)
    assert bench["_lookup"]["geometry_figure"]["checked"] == "R_1, R_2"
    import review_table
    assert review_table._found_check(bench["_lookup"]["geometry_figure"]).endswith("sizes: R_1, R_2)")


YOUR_METADATA = ("Annulus between the inner cylinder r = 1 m and the outer cylinder r = 2 m. "
                 "Computational domain: 2D annular cross-section between two concentric cylinders (r0 = 1 m, r1 = 2 m). "
                 "Inner cylinder: rigid rotation with omega = 100 rad/s. Outer cylinder: omega = 0 rad/s.")


def test_case_matters_r1_is_not_R_1():
    values = {"r1": 2.0}                       # your outer radius
    clean, _ = drawing.draw({"elements": [{"type": "radius", "center": [0, 0], "r": 1, "label": "R_1"}]},
                            values=values)   # R_1 = 1 is not your r1 = 2: no false refusal
    with pytest.raises(drawing.DrawingError, match="r_1 is drawn 1 long, but the metadata says 2"):
        drawing.draw({"elements": [{"type": "radius", "center": [0, 0], "r": 1, "label": "r_1"}]}, values=values)


def test_the_llm_gets_your_symbols_and_the_reason_it_was_refused(monkeypatch):
    from ai import drawing_inference

    asked = []
    wrong = {"elements": [{"type": "radius", "center": [0, 0], "r": 1, "label": "r_{in}"}]}
    right = {"elements": [{"type": "region", "shape": "ring", "center": [0, 0], "r_inner": 1, "r_outer": 2,
                           "material": "fluid"},
                          {"type": "radius", "center": [0, 0], "r": 1, "label": "r0"},
                          {"type": "radius", "center": [0, 0], "r": 2, "angle": -60, "label": "r1"}]}

    def fake_query(**kw):
        asked.append(kw["prompt"])
        answer = wrong if len(asked) == 1 else right
        try:
            return kw["validator"]([{"drawing": answer, "confidence": 0.7}])
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc

    monkeypatch.setattr(drawing_inference, "_query_llm_json_array", fake_query)
    result = drawing_inference.propose({"title": "Rotating cylinders", "domain": YOUR_METADATA}, provider="claude-code")
    assert "Label with these symbols only" in asked[0] and "r0, r1, omega" in asked[0]
    assert "r_{in}' is not something the metadata names" in asked[1]       # the second try knows why
    assert [e.get("label") for e in result["drawing"]["elements"]] == [None, "r0", "r1"]


def test_a_3d_wikipedia_picture_is_dropped_for_a_2d_problem(tmp_path):
    import test_lookup as T
    bench = T._bench()
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("wikimedia",), fetch=T.FakeWeb(),
                           fetch_bytes=T._bytes_web(), log=lambda m: None)
    assert bench["geometry_image_source"] == "wikimedia"            # taken while the problem was not known as 2D
    bench["dimension"] = "2D"
    assert lookup.picture_rejected(bench) == "a Wikipedia picture that is not 2D, for a 2D problem"
    msgs = []
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing",), drawer=None,
                           fetch=lambda *a: pytest.fail("asked"), log=msgs.append)
    assert platform.is_placeholder(bench["geometry_figure"]) and platform.is_placeholder(bench["geometry_image"])
    assert any("geometry stays empty" in m for m in msgs)
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing",), drawer=_plate_drawer,
                           log=lambda m: None)
    assert bench["geometry_image_source"] == "drawing"


def test_tags_lose_their_quotes():
    bench = _bench(keywords=['"Navier-Stokes"', "“mesh convergence”"])
    assert ("keywords", "Navier-Stokes") in lookup.benchmark_tags(bench)
    assert ("keywords", "mesh convergence") in lookup.benchmark_tags(bench)


def test_labels_carry_values_and_the_drawing_looks_like_the_example():
    context = ("domain: 2D annulus between two concentric cylinders, r0 = 1 m, r1 = 2 m. "
               "The inner cylinder rotates with angular velocity $\\omega_1$ and the outer cylinder with $\\omega_2$. "
               "boundary_conditions: inner wall and outer wall, no-slip; a viscous fluid. "
               'domain_quantities: [{"name": "angular_velocity_inner_cylinder", "unit": "rad/s", "value": 100}, '
               '{"name": "angular_velocity_outer_cylinder", "unit": "rad/s", "value": 0}]\n'
               '"Problem.Omega1": 100.0, "Problem.Omega2": 0.0')
    values = drawing.known_values([], context)
    assert drawing.value_for(values, "\\omega_1") == 100.0 and drawing.value_for(values, "\\omega_2") == 0.0
    spec = {"elements": [
        {"type": "region", "shape": "ring", "center": [0, 0], "r_inner": 1, "r_outer": 2, "material": "fluid",
         "label": "fluid"},
        {"type": "region", "shape": "circle", "center": [0, 0], "r": 1, "material": "solid"},
        {"type": "mesh", "center": [0, 0], "r_inner": 1, "r_outer": 2, "radial": 8, "angular": 8},
        {"type": "radius", "center": [0, 0], "r": 1, "angle": 215, "label": "r0 = 1 m"},
        {"type": "radius", "center": [0, 0], "r": 2, "angle": 35, "label": "r1 = 2 m"},
        {"type": "rotation", "center": [0, 0], "r": 1, "label": "\\omega_1 = 100 rad/s"},
        {"type": "note", "at": [0, -0.3], "text": "inner wall, no-slip"},
        {"type": "note", "at": [0, -2.3], "text": "outer wall, \\omega_2 = 0 rad/s, no-slip"}]}
    _, svg = drawing.draw(spec, context=context, values=values)
    assert ">ω</tspan>" not in svg and "ω" in svg and ">1</tspan>" in svg and "100 rad/s" in svg
    assert "inner wall, no-slip" in svg and 'stroke-dasharray="6 5"' in svg

    def refused(label=None, text=None, r=1):
        el = ({"type": "note", "at": [0, 0], "text": text} if text else
              {"type": "rotation", "center": [0, 0], "r": r, "label": label})
        with pytest.raises(drawing.DrawingError) as exc:
            drawing.draw({"elements": [spec["elements"][0], el]}, context=context, values=values)
        return str(exc.value)

    assert "metadata says 100" in refused("\\omega_1 = 50 rad/s")          # a wrong value
    assert "no value 7" in refused("\\omega_3 = 7 rad/s") or "not something" in refused("\\omega_3 = 7 rad/s")
    assert "unit 'rpm'" in refused("\\omega_1 = 100 rpm")
    assert "spins" in refused(text="inner cylinder spins")                    # words the metadata lacks
    with pytest.raises(drawing.DrawingError, match="r1 = 3 is drawn 2 long"):
        drawing.draw({"elements": [{"type": "radius", "center": [0, 0], "r": 2, "label": "r1 = 3 m"}]},
                     context=context)


def test_qudt_units_are_written_as_symbols():
    from ai.drawing_inference import readable_units
    assert readable_units('"unit": "unit:RAD-PER-SEC", "unit": "unit:M"') == '"unit": "rad/s", "unit": "m"'


def test_an_earlier_drawing_is_drawn_again(tmp_path):
    bench = _bench(dimension="2D")
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing",), drawer=_plate_drawer,
                           log=lambda m: None)
    first = (tmp_path / bench["geometry_figure"]).read_text()
    bench["geometry_drawing"] = {"title": "changed in the review", "elements": [
        {"type": "region", "shape": "rectangle", "corner": [0, 0], "width": 2, "height": 1, "material": "solid"}]}
    msgs = []
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("drawing",), drawer=None, log=msgs.append)
    assert "changed in the review" in (tmp_path / bench["geometry_figure"]).read_text() != first


def test_no_x_y_axes_for_a_problem_in_polar_coordinates():
    axes = {"type": "axes", "origin": [-2, -2], "length": 1, "labels": ["x", "y"]}
    ring = {"type": "region", "shape": "ring", "center": [0, 0], "r_inner": 1, "r_outer": 2, "material": "fluid"}
    polar = "2D annulus, x and y; mesh: cells_radial 20, cells_angular 80"
    clean, svg = drawing.draw({"elements": [ring, axes]}, context=polar)
    assert [e["type"] for e in clean["elements"]] == ["region"] and ">x<" not in svg
    clean, _ = drawing.draw({"elements": [ring, axes]}, context="a 2D channel in x and y")
    assert [e["type"] for e in clean["elements"]] == ["region", "axes"]
    with pytest.raises(drawing.DrawingError, match="not coordinates the metadata names"):
        drawing.draw({"elements": [ring, dict(axes, labels=["ξ", "η"])]}, context="a 2D channel in x and y")


def test_texts_do_not_cover_each_other():
    import re as _re
    spec = {"elements": [
        {"type": "region", "shape": "ring", "center": [0, 0], "r_inner": 1, "r_outer": 2, "material": "fluid",
         "label": "fluid"},
        {"type": "radius", "center": [0, 0], "r": 1, "angle": 270, "label": "r_0 = 1 m"},
        {"type": "rotation", "center": [0, 0], "r": 1, "label": "\\omega_1 = 100 rad/s"},
        {"type": "note", "at": [0, 0.0], "text": "inner cylinder, no-slip"}]}   # the AI put it on the label
    _, svg = drawing.draw(spec)
    ys = [float(y) for y in _re.findall(r'<text x="[^"]+" y="([^"]+)"', svg)]
    sizes = [float(z) for z in _re.findall(r'<text [^>]*font-size="([^"]+)"', svg)]
    inner = sorted(zip(ys, sizes))[:3]
    for (y1, s1), (y2, s2) in zip(inner, inner[1:]):
        assert y2 - y1 >= (s1 + s2) * 0.55   # one text height apart at least
