# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""metadata.lookup: the geometry picture from Wikipedia / Wikimedia Commons
and the tags' terms from the TIB Terminology Service. The outside sources
are replaced by recorded-style answers. Run with: python3 -m pytest tests"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metadata import lookup, platform  # noqa: E402

ARTICLE = "Taylor–Couette flow"


def _imageinfo(title, *, repo="shared", license="CC BY-SA 4.0", width=800, desc="", artist="<a href='x'>Jane Doe</a>",
               nonfree=None):
    code = {"CC BY-SA 4.0": "cc-by-sa-4.0", "Public domain": "pd"}.get(license, license.lower())
    meta = {"License": {"value": code}, "LicenseShortName": {"value": license}, "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0"},
            "Artist": {"value": artist}, "ImageDescription": {"value": desc}}
    if nonfree:
        meta["NonFree"] = {"value": "true"}
    name = title.split(":", 1)[1].replace(" ", "_")
    return {"title": title, "imagerepository": repo, "imageinfo": [{
        "url": f"https://upload.wikimedia.org/wikipedia/commons/a/ab/{name}",
        "thumburl": f"https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/{name}/800px-{name}.png",
        "descriptionurl": f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}",
        "width": width, "height": 600, "mime": "image/svg+xml", "extmetadata": meta}]}


class FakeWeb:
    """Answers the Wikipedia, Commons and TIB API calls lookup.py makes."""

    def __init__(self, *, tib=None, images=None, lead="Couette-Taylor_flow_setup.svg"):
        self.calls = []
        self.tib = tib or {}
        self.lead = lead
        self.images = images if images is not None else [
            _imageinfo("File:Couette-Taylor flow setup.svg", desc="<p>Sketch of the set-up: two coaxial cylinders.</p>"),
            _imageinfo("File:Commons-logo.svg"),
            _imageinfo("File:G. I. Taylor portrait.jpg", desc="Portrait photograph of G. I. Taylor"),
            _imageinfo("File:Local plot.png", repo="local", license="Fair use"),
        ]

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        if "terminology.tib.eu" in url:
            return {"response": {"docs": self.tib.get(params["q"], [])}}
        if params.get("list") == "search":
            return {"query": {"search": [{"title": ARTICLE}] if "couette" in params["srsearch"].lower() else []}}
        if params.get("prop") == "info":
            titles = params["titles"].split("|")
            pages, redirects = [], []
            for t in titles:
                if t in ("Circular Couette flow", ARTICLE):
                    if t != ARTICLE:
                        redirects.append({"from": t, "to": ARTICLE})
                    pages.append({"title": ARTICLE, "fullurl": "https://en.wikipedia.org/wiki/Taylor%E2%80%93Couette_flow"})
                else:
                    pages.append({"title": t, "missing": True})
            return {"query": {"pages": pages, "redirects": redirects}}
        if "pageimages" in str(params.get("prop")):
            return {"query": {"pages": [{"title": ARTICLE, "pageimage": self.lead,
                                         "images": [{"ns": 6, "title": i["title"]} for i in self.images]}]}}
        if str(params.get("prop")).startswith("imageinfo"):
            wanted = params["titles"].split("|")
            return {"query": {"pages": [i for i in self.images if i["title"] in wanted]}}
        raise AssertionError(f"unexpected call {url} {params}")


def _bench(**extra):
    b = {"title": "Rotating cylinders", "alternative_names": ["Circular Couette flow"],
         "vv_type": "verification", "research_field": "Fluid mechanics",
         "governing_equations": "Incompressible Navier-Stokes equations", "regime": ["Laminar", "Steady state"],
         "study_type": ["Mesh convergence"], "keywords": ["REUSE", "laminar flow"],
         "tag_meanings": "‹Meaning of the tags›", "geometry_caption": "‹Geometry caption›"}
    for spec in platform.load_schema()["layers"]["benchmark"]:
        b.setdefault(spec["key"], platform.placeholder(spec))
    b.update(extra)
    return b


TIB = {
    "Fluid mechanics": [
        {"label": "Mechanics", "ontology_name": "dfgfo2024", "ontology_prefix": "DFGFO2024", "iri": "https://w3id.org/dfgfo/2024/412-02"},
        {"label": "Fluid Mechanics", "ontology_name": "dfgfo2024", "ontology_prefix": "DFGFO2024", "iri": "https://w3id.org/dfgfo/2024/422-03"},
    ],
    "laminar flow": [
        {"label": "laminar flow", "ontology_name": "sweet", "ontology_prefix": "SWEET", "iri": "http://sweetontology.net/phenFluidDynamics/LaminarFlow"},
    ],
    "Laminar": [
        {"label": "laminar", "ontology_name": "sweet", "ontology_prefix": "SWEET", "iri": "http://sweetontology.net/stateFluid/Laminar"},
        {"label": "Laminar flows", "ontology_name": "physh", "ontology_prefix": "PhySH", "iri": "https://doi.org/10.29172/0ade"},
    ],
    "Incompressible Navier-Stokes equations": [
        {"label": "incompressible Navier-Stokes equations", "ontology_name": "mathmoddb", "ontology_prefix": "MathModDB",
         "iri": "https://portal.mardi4nfdi.de/entity/Q1", "description": ["Navier-Stokes equations for a fluid of constant density. More."]},
        {"label": "Navier-Stokes equation", "ontology_name": "physh", "ontology_prefix": "PhySH", "iri": "https://doi.org/10.29172/a3ff"},
    ],
}


SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>'
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


def _bytes_web(extra=None):
    """Downloads: every web address gives a small picture (or what `extra` says)."""
    got = []

    def fetch_bytes(url):
        got.append(url)
        if extra and url in extra:
            return extra[url], ""
        return (SVG if url.endswith(".svg") else PNG), ""
    fetch_bytes.got = got
    return fetch_bytes


def _wiki(bench, web, tmp_path, **kw):
    return lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("wikimedia",), fetch=web,
                                  fetch_bytes=_bytes_web(), log=lambda m: None, **kw)


def test_geometry_from_the_article_of_an_other_name(tmp_path):
    bench, web = _bench(), FakeWeb()
    written = _wiki(bench, web, tmp_path)
    assert bench["wikipedia_article"].endswith("Taylor%E2%80%93Couette_flow")
    assert bench["geometry_figure"] == "rc_geometry.svg"           # a copy, not a link
    assert (tmp_path / "rc_geometry.svg").read_bytes() == SVG
    assert bench["geometry_image"].endswith("/Couette-Taylor_flow_setup.svg")
    assert bench["geometry_image_page"] == "https://commons.wikimedia.org/wiki/File:Couette-Taylor_flow_setup.svg"
    assert bench["geometry_image_author"] == "Jane Doe"
    assert bench["geometry_image_license"] == "CC BY-SA 4.0"
    assert bench["geometry_image_source"] == "wikimedia"
    assert bench["geometry_image_credit"] == "File:Couette-Taylor flow setup.svg on Wikimedia Commons"
    assert bench["geometry_caption"] == "Sketch of the set-up: two coaxial cylinders."
    assert {"wikipedia_article", "geometry_figure", "geometry_image", "geometry_caption"} <= set(written)
    assert bench["_lookup"]["geometry_figure"]["source"] == "Wikimedia Commons"


def test_only_free_commons_pictures_and_no_logos_or_portraits():
    web = FakeWeb(lead=None, images=[
        _imageinfo("File:Commons-logo.svg"),
        _imageinfo("File:Taylor portrait.jpg", desc="Portrait of Taylor"),
        _imageinfo("File:Local plot.png", repo="local"),
        _imageinfo("File:Nonfree.svg", nonfree=True),
        _imageinfo("File:Tiny.svg", width=40),
        _imageinfo("File:Couette diagram.svg", desc="Diagram of the flow"),
    ])
    found = lookup.image_candidates(ARTICLE, fetch=web)
    assert [c["file"] for c in found] == ["File:Couette diagram.svg", "File:Taylor portrait.jpg"]


def test_public_domain_only_where_it_holds_worldwide():
    ok = lookup.commons_license_ok
    assert ok("cc-by-sa-4.0", "CC BY-SA 4.0", [])[0]
    assert ok("cc0", "CC0", [])[0]
    assert ok("pd", "Public domain", ["Template:PD-old-70"])[0]
    assert ok("pd", "Public domain", ["Template:PD-self"])[0]
    assert ok("pd", "Public domain", ["Template:PD-US-expired"]) == (False, "public domain in the United States only")
    assert not ok("pd", "Public domain", [])[0]
    assert not ok("cc-by-nc-4.0", "CC BY-NC 4.0", [])[0]
    assert not ok("gfdl", "GFDL", [])[0]


def test_us_only_public_domain_picture_is_skipped(tmp_path):
    us = _imageinfo("File:Old sketch.svg", license="Public domain", desc="Sketch of the set-up")
    us["imageinfo"][0]["extmetadata"]["License"] = {"value": "pd"}
    us["templates"] = [{"title": "Template:PD-US-expired"}]
    ok = _imageinfo("File:New sketch.svg", desc="Sketch of the set-up")
    ok["imageinfo"][0]["extmetadata"]["License"] = {"value": "cc-by-sa-4.0"}
    bench = _bench()
    _wiki(bench, FakeWeb(lead="Old_sketch.svg", images=[us, ok]), tmp_path)
    assert bench["geometry_image_credit"].startswith("File:New sketch.svg")


def test_a_person_s_picture_is_kept_and_refresh_replaces_only_lookups(tmp_path):
    bench = _bench(geometry_figure="my_drawing.svg", _reviewed=["geometry_figure"])
    assert _wiki(bench, FakeWeb(), tmp_path) == []
    assert bench["geometry_figure"] == "my_drawing.svg"
    bench2 = _bench()
    _wiki(bench2, FakeWeb(), tmp_path)
    other = FakeWeb(lead="Other.svg", images=[_imageinfo("File:Other.svg", desc="Another sketch")])
    _wiki(bench2, other, tmp_path)  # no refresh: kept
    assert "Couette-Taylor" in bench2["geometry_image"]
    _wiki(bench2, other, tmp_path, refresh=True)
    assert "Other.svg" in bench2["geometry_image"]


def test_no_article_leaves_everything_as_it_is(tmp_path):
    bench = _bench(title="Plate", alternative_names=["Infinite plate"])
    assert _wiki(bench, FakeWeb(), tmp_path) == []
    assert platform.is_placeholder(bench["geometry_figure"])


def _repo_with_docs(tmp_path):
    repo = tmp_path / "rotating-cylinders"
    (repo / "benchmark").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "docs").mkdir()
    (repo / "docs" / "domain-sketch.svg").write_bytes(SVG)
    (repo / "docs" / "convergence.png").write_bytes(PNG)
    (repo / "docs" / "nfdi4ing-logo.png").write_bytes(PNG)
    (repo / "README.md").write_text(
        "# Rotating cylinders\n[![CI](https://img.shields.io/badge/ci-passing-green.svg)](x)\n"
        "![NFDI4Ing](docs/nfdi4ing-logo.png)\n\nThe set-up:\n\n![Sketch of the computational domain](docs/domain-sketch.svg)\n\n"
        "Results: ![Mesh convergence of the error](docs/convergence.png)\n")
    (repo / "REUSE.toml").write_text('version = 1\n[[annotations]]\npath = "**"\nSPDX-License-Identifier = "CC-BY-4.0"\n')
    return repo


def test_the_repository_s_own_sketch_comes_first(tmp_path):
    repo = _repo_with_docs(tmp_path)
    bench = _bench(repository="https://github.com/Simulation-Benchmarks/rotating-cylinders")
    web = FakeWeb()
    written = lookup.lookup_geometry(bench, out_dir=tmp_path / "out", stem="rc", repository=repo, fetch=web,
                                     fetch_bytes=_bytes_web(), log=lambda m: None)
    assert bench["geometry_image_source"] == "repository"
    assert bench["geometry_image_credit"] == ("docs/domain-sketch.svg in the benchmark repository "
                                              "(Simulation-Benchmarks/rotating-cylinders)")
    assert bench["geometry_image_license"] == "CC-BY-4.0"
    assert bench["geometry_image_page"].endswith("/blob/HEAD/docs/domain-sketch.svg")
    assert bench["geometry_caption"] == "Sketch of the computational domain"
    assert (tmp_path / "out" / "rc_geometry.svg").read_bytes() == SVG
    assert not web.calls  # neither the paper nor Wikipedia asked
    assert "geometry_figure" in written


def test_repository_on_github_without_a_checkout(tmp_path):
    def gh(url, params):
        if url.endswith("/git/trees/main"):
            return {"tree": [{"path": "README.md", "type": "blob"}, {"path": "docs/geometry.png", "type": "blob"},
                             {"path": "docs/logo.png", "type": "blob"}, {"path": "dumux/run.py", "type": "blob"}]}
        if "api.github.com/repos/" in url:
            return {"default_branch": "main", "license": {"spdx_id": "MIT"}}
        raise AssertionError(url)
    readme = "![Geometry of the problem](docs/geometry.png)".encode()
    raw = "https://raw.githubusercontent.com/Simulation-Benchmarks/rc/main/"
    fb = _bytes_web({raw + "README.md": readme})
    bench = _bench(repository="https://github.com/Simulation-Benchmarks/rc")
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("repository",), fetch=gh, fetch_bytes=fb,
                           log=lambda m: None)
    assert bench["geometry_image"] == raw + "docs/geometry.png"
    assert bench["geometry_image_license"] == "MIT" and bench["geometry_figure"] == "rc_geometry.png"


def _paper_pdf(caption="Fig. 1. Sketch of the geometry: two concentric cylinders."):
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 40, 550, 120), "Body text " * 40, fontsize=9)
    page.draw_circle((300, 250), 80)
    page.draw_circle((300, 250), 40)
    page.insert_textbox(fitz.Rect(50, 345, 550, 380), caption, fontsize=9)
    page.insert_textbox(fitz.Rect(50, 400, 550, 480), "More text " * 40, fontsize=9)
    page2 = doc.new_page()
    page2.draw_line((100, 300), (400, 150))
    page2.insert_textbox(fitz.Rect(50, 345, 550, 380), "Fig. 2. Convergence of the error.", fontsize=9)
    return doc.tobytes()


def _paper_web(license_code="cc-by", license_url="https://creativecommons.org/licenses/by/4.0/"):
    def fetch(url, params):
        if url.startswith("https://api.crossref.org/works/"):
            return {"message": {"title": ["Stability of a viscous liquid between rotating cylinders"],
                                "author": [{"given": "A.", "family": "Smith"}, {"given": "B.", "family": "Lee"},
                                           {"given": "C.", "family": "Wu"}],
                                "issued": {"date-parts": [[2021]]}, "container-title": ["J. Open Fluids"],
                                "license": [{"URL": license_url}]}}
        if url.startswith("https://api.unpaywall.org/"):
            return {"best_oa_location": {"url_for_pdf": "https://example.org/paper.pdf", "license": license_code,
                                         "url_for_landing_page": "https://example.org/paper"}}
        raise AssertionError(url)
    return fetch


def test_a_figure_from_an_openly_licensed_paper(tmp_path):
    pytest.importorskip("fitz")
    fb = _bytes_web({"https://example.org/paper.pdf": _paper_pdf()})
    bench = _bench(publication={"label": "Smith 2021", "id": "https://doi.org/10.1234/open.2021"})
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("paper",), email="me@example.org",
                           fetch=_paper_web(), fetch_bytes=fb, log=lambda m: None)
    assert bench["geometry_image_source"] == "paper"
    assert bench["geometry_image_credit"] == ("Fig. 1 in Smith et al. (2021), Stability of a viscous liquid "
                                              "between rotating cylinders, J. Open Fluids")
    assert bench["geometry_image_license"] == "CC BY 4.0"
    assert bench["geometry_image_author"] == "A. Smith, B. Lee, C. Wu"
    assert bench["geometry_image"] == "https://doi.org/10.1234/open.2021"
    assert bench["geometry_caption"].startswith("Sketch of the geometry")
    assert (tmp_path / "rc_geometry.png").read_bytes().startswith(b"\x89PNG")


def test_a_closed_paper_is_not_used_and_wikipedia_follows(tmp_path):
    msgs = []
    web = _paper_web(license_code="cc-by-nc-nd", license_url="https://creativecommons.org/licenses/by-nc-nd/4.0/")
    fake_wiki = FakeWeb()

    def both(url, params):
        return web(url, params) if ("crossref" in url or "unpaywall" in url) else fake_wiki(url, params)
    bench = _bench(publication={"label": "x", "id": "https://doi.org/10.1234/closed"})
    lookup.lookup_geometry(bench, out_dir=tmp_path, stem="rc", sources=("paper", "wikimedia"), email="me@x.org",
                           fetch=both, fetch_bytes=_bytes_web(), log=msgs.append)
    assert bench["geometry_image_source"] == "wikimedia"
    assert any("no open-access copy under an open license" in m for m in msgs)


def test_open_licenses():
    g = __import__("metadata.geometry", fromlist=["x"])
    assert g.open_license("https://creativecommons.org/licenses/by/4.0/") == (
        "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    assert g.open_license("cc-by-sa")[0] == "CC BY-SA"
    assert g.open_license("https://creativecommons.org/publicdomain/zero/1.0/")[0] == "CC0 1.0"
    assert g.open_license("cc-by-nc") is None and g.open_license("implied-oa") is None
    assert g.open_license("https://www.elsevier.com/tdm/userlicense/1.0/") is None


def test_tags_matched_to_tib_terms():
    bench = _bench()
    assert lookup.lookup_tags(bench, fetch=FakeWeb(tib=TIB), log=lambda m: None) == ["tag_meanings"]
    rows = {r["tag"]: r for r in bench["tag_meanings"]}
    assert set(rows) == {"verification", "Fluid mechanics", "Incompressible Navier-Stokes equations",
                         "Laminar", "Steady state", "Mesh convergence", "laminar flow"}  # not "REUSE"
    assert rows["Fluid mechanics"]["term"] == "Fluid Mechanics"  # not the broader "Mechanics"
    assert rows["Fluid mechanics"]["vocabulary"] == "DFGFO2024"
    assert rows["Fluid mechanics"]["link"] == ("https://terminology.tib.eu/ts/ontologies/dfgfo2024/terms?iri="
                                               "https%3A%2F%2Fw3id.org%2Fdfgfo%2F2024%2F422-03")
    assert rows["Laminar"]["iri"] == "http://sweetontology.net/stateFluid/Laminar"
    nse = rows["Incompressible Navier-Stokes equations"]
    assert nse["vocabulary"] == "MathModDB" and nse["meaning"] == "Navier-Stokes equations for a fluid of constant density."
    assert rows["Steady state"]["link"] == ""  # nothing close enough: no link rather than a wrong one
    assert bench["_lookup"]["tag_meanings"]["matched"] == "4 of 8 tags"


def test_tags_keep_the_llm_meaning_and_ask_the_right_vocabularies():
    bench = _bench(tag_meanings=[{"tag": "Laminar", "meaning": "Smooth, layered flow", "link": ""}])
    web = FakeWeb(tib=TIB)
    lookup.lookup_tags(bench, fetch=web, log=lambda m: None)
    laminar = next(r for r in bench["tag_meanings"] if r["tag"] == "Laminar")
    assert laminar["meaning"] == "Smooth, layered flow" and laminar["term"] == "laminar"
    asked = {p["q"]: p["ontology"] for u, p in web.calls}
    assert asked["Fluid mechanics"].startswith("dfgfo2024")
    assert asked["Incompressible Navier-Stokes equations"].startswith("mathmoddb")
    # a second run asks only for the tags still without a link
    web2 = FakeWeb(tib=TIB)
    lookup.lookup_tags(bench, fetch=web2, log=lambda m: None)
    assert "Laminar" not in {p["q"] for u, p in web2.calls}


def test_unreachable_source_is_reported_not_fatal():
    def down(url, params):
        raise lookup.LookupError_("offline")
    block = {"benchmark": _bench()}
    msgs = []
    assert lookup.run(block, fetch=down, log=msgs.append) == []
    assert any("could not be reached" in m for m in msgs)


def test_lookup_fields_survive_regeneration_and_show_in_the_review(tmp_path):
    import review_table
    bench = _bench()
    lookup.run({"benchmark": bench}, fetch=FakeWeb(tib=TIB), fetch_bytes=_bytes_web(), out_dir=tmp_path,
               sources=("wikimedia",), log=lambda m: None)
    specs = [f for f in platform.load_schema()["layers"]["benchmark"] if f["source"] not in platform.AUTO_SOURCES]
    layer, _ = platform._build_layer(specs, None, bench)  # what generate keeps of a person's / lookup's fields
    assert layer["geometry_image"] == bench["geometry_image"]
    assert "geometry_image" in layer["_lookup"]
    rows = review_table._layer_rows(layer, specs, 0.7)
    checks = {r["cells"][0]: r["cells"][3] for r in rows}
    assert checks["Geometry picture: original"].startswith("⚠ check (Wikimedia Commons")


def test_similarity_ignores_case_plurals_and_dashes():
    assert lookup.similarity("Navier–Stokes equations", "navier-stokes equation") == 1.0
    assert lookup.similarity("Fluid mechanics", "Mechanics") < lookup.MATCH_THRESHOLD
