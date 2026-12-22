# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
Fills platform fields from outside sources, for problems that are well known:

* the geometry picture, best source first (metadata/geometry.py): a picture
  in the benchmark repository's README or documentation; a figure of the
  cited paper if an open copy is openly licensed; a free picture on Wikimedia
  Commons that the problem's Wikipedia article shows. A copy is kept next to
  the dataset file (geometry_figure), with author, license and source, which
  the dashboard shows next to it;
* the tags: each tag (verification/validation, research field, governing
  equations, regime, study type) and keyword matched to a term of the TIB
  Terminology Service (terminology.tib.eu), with its vocabulary and a link.

Only fields that are still placeholders are filled (refresh=True also
replaces what was looked up before, never what a person confirmed). What was
found is noted under "_lookup" and shown in the review, like the LLM's
proposals, until a person confirms it.

Network access goes through one function, `fetch_json`, so tests (and other
mirrors) can pass their own.
"""

from __future__ import annotations

import difflib
import math
import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from metadata import platform

USER_AGENT = "benchmantic/0.1 (https://github.com/Simulation-Benchmarks/benchmantic)"
TIB_API = "https://api.terminology.tib.eu/api/search"
TIB_TERM_PAGE = "https://terminology.tib.eu/ts/ontologies/{ontology}/terms?iri={iri}"

#: Vocabularies of the TIB Terminology Service, best first, per kind of tag.
#: physh: Physics Subject Headings; mathmoddb: MaRDI mathematical models;
#: dfgfo2024: DFG subject areas; euroscivoc: European Science Vocabulary;
#: sweet: NASA SWEET (fluid dynamics phenomena); cso: Computer Science Ontology.
VOCABULARIES: dict[str, list[str]] = {
    "vv_type": ["physh", "euroscivoc", "cso"],
    "research_field": ["dfgfo2024", "euroscivoc", "physh"],
    "governing_equations": ["mathmoddb", "physh", "sweet"],
    "regime": ["physh", "sweet"],
    "study_type": ["physh", "mathmoddb", "cso", "euroscivoc"],
    "keywords": ["physh", "mathmoddb", "sweet", "euroscivoc", "cso"],
}
#: How close a term's label must be to the tag (1 = the same words).
MATCH_THRESHOLD = 0.8

_JUNK_FILE = re.compile(
    r"(logo|icon|symbol|wiki|commons|edit[-_ ]?clear|flag[-_ ]|stub|question|portal|ambox|padlock|"
    r"nuvola|crystal|disambig|openlink|lock[-_]|folder|people|audio|speaker|sound)", re.I)
_DIAGRAM_WORDS = re.compile(
    r"(schemat|diagram|sketch|geometr|set-?up|scheme|configuration|domain|cross[- ]section|"
    r"illustrat|drawing|principle|definition|coordinates)", re.I)
_PHOTO_WORDS = re.compile(r"(photo|portrait|bust|grave|statue|signature)", re.I)
_IMAGE_EXT = re.compile(r"\.(svg|png|jpe?g|gif)$", re.I)

Fetch = Callable[[str, dict[str, Any]], Any]


class LookupError_(RuntimeError):
    """An outside source could not be reached or answered nonsense."""


def fetch_json(url: str, params: dict[str, Any], *, timeout: float = 20.0) -> Any:
    query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    req = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": USER_AGENT,
                                                             "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise LookupError_(f"{url}: {exc}") from exc


# --------------------------------------------------------------------------
# small helpers


def plain(value: Any) -> str:
    """Text without HTML tags and entities, on one line."""
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return " ".join(html.unescape(text).split())


def first_sentence(text: str, limit: int = 200) -> str:
    text = plain(text)
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    out = m.group(1) if m else text
    return out if len(out) <= limit else out[: limit - 1].rstrip() + "…"


def _norm(text: str) -> str:
    text = str(text).lower().replace("–", " ").replace("—", " ").replace("-", " ").replace("_", " ")
    words = re.findall(r"[a-z0-9]+", text)
    # equations / equation, flows / flow
    return " ".join(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words)


def similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("label") or value.get("name") or value.get("value") or ""
    return plain(value)


def _filled(value: Any) -> bool:
    return value not in (None, "", []) and not platform.is_placeholder(value)


def _note(layer: dict[str, Any], key: str, **info: Any) -> None:
    layer.setdefault("_lookup", {})[key] = {k: v for k, v in info.items() if v not in (None, "")}


def _may_write(layer: dict[str, Any], key: str, refresh: bool) -> bool:
    """Placeholders always; with refresh also earlier lookups, never what a person confirmed."""
    if not _filled(layer.get(key)):
        return True
    if key in (layer.get("_reviewed") or []):
        return False
    return refresh and key in (layer.get("_lookup") or {})


# --------------------------------------------------------------------------
# Wikipedia and Wikimedia Commons


def _wiki_api(lang: str) -> str:
    return f"https://{lang}.wikipedia.org/w/api.php"


def _title_from_url(url: str) -> str | None:
    m = re.search(r"wikipedia\.org/wiki/([^?#]+)", url or "")
    return urllib.parse.unquote(m.group(1)).replace("_", " ") if m else None


def find_article(names: list[str], *, lang: str = "en", fetch: Fetch = fetch_json) -> dict[str, str] | None:
    """The Wikipedia article about the problem: the first name that is an
    article (or redirects to one), else the first search hit of the first name
    that has one. Returns {title, url} or None."""
    names = [n for n in dict.fromkeys(n.strip() for n in names if n and str(n).strip())]
    if not names:
        return None
    api = _wiki_api(lang)
    data = fetch(api, {"action": "query", "format": "json", "formatversion": 2, "redirects": 1,
                       "prop": "info", "inprop": "url", "titles": "|".join(names[:50])})
    pages = {p.get("title"): p for p in (data.get("query") or {}).get("pages") or [] if not p.get("missing")
             and not p.get("invalid")}
    # follow redirects/normalisation back to the name asked for, to keep the order of `names`
    alias: dict[str, str] = {}
    for step in ((data.get("query") or {}).get("normalized") or []) + ((data.get("query") or {}).get("redirects") or []):
        alias[step.get("from")] = step.get("to")
    for name in names:
        title = name
        for _ in range(3):
            title = alias.get(title, title)
        page = pages.get(title)
        if page and not page.get("pageprops", {}).get("disambiguation"):
            return {"title": page["title"], "url": page.get("fullurl") or _article_url(page["title"], lang)}
    for name in names:
        found = fetch(api, {"action": "query", "format": "json", "formatversion": 2, "list": "search",
                            "srsearch": name, "srlimit": 3, "srwhat": "text"})
        hits = (found.get("query") or {}).get("search") or []
        if hits:
            title = hits[0]["title"]
            return {"title": title, "url": _article_url(title, lang)}
    return None


def _article_url(title: str, lang: str) -> str:
    return f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))


#: Licenses on Commons we show (with the credit): Creative Commons BY / BY-SA,
#: CC0 and "attribution only"; public domain only where it holds worldwide.
_COMMONS_OK = re.compile(r"^(cc-by(-sa)?(-[\d.]+)?([-a-z]*)?|cc0|cc-zero|attribution|pd.*)$", re.I)
_PD_WORLDWIDE = ("pd-old", "pd-self", "pd-author", "pd-user", "pd-ineligible", "pd-shape", "pd-simple",
                 "pd-textlogo", "pd-chem", "pd-math", "pd-release", "cc-zero", "cc0", "pd-because")
_PD_US_ONLY = ("pd-us", "pd-1923", "pd-1996", "pd-usgov", "pd-us-")


def commons_license_ok(code: str, short: str, templates: list[str]) -> tuple[bool, str]:
    """May a Commons file with this license be shown on the platform (in
    Germany)? Returns (ok, why not)."""
    code = (code or "").strip().lower()
    if _NOT_FREE.search(code + " " + (short or "")):
        return False, "not a free license"
    if not code or not _COMMONS_OK.match(code):
        return False, f"license {short or code or 'unknown'} is not one the platform shows"
    if code.startswith("pd") or "public domain" in (short or "").lower():
        names = [t.lower().removeprefix("template:") for t in templates]
        if any(n.startswith(_PD_WORLDWIDE) for n in names):
            return True, ""
        if any(n.startswith(_PD_US_ONLY) for n in names) or not names:
            return False, "public domain in the United States only"
        return False, "public domain, but not shown to hold worldwide"
    return True, ""


_NOT_FREE = re.compile(r"(-nc|-nd|non-?commercial|no ?deriv|fair use|non-?free)", re.I)


def image_candidates(article: str, *, lang: str = "en", fetch: Fetch = fetch_json,
                     width: int = 800, log: Callable[[str], None] = lambda m: None) -> list[dict[str, Any]]:
    """The free pictures (on Wikimedia Commons) the article shows, best first,
    each with url, thumbnail, file page, author, license and description."""
    api = _wiki_api(lang)
    data = fetch(api, {"action": "query", "format": "json", "formatversion": 2, "redirects": 1,
                       "titles": article, "prop": "pageimages|images", "piprop": "name", "imlimit": "max"})
    pages = (data.get("query") or {}).get("pages") or []
    if not pages or pages[0].get("missing"):
        return []
    page = pages[0]
    lead = page.get("pageimage")
    files = [i["title"] for i in page.get("images") or [] if _IMAGE_EXT.search(i.get("title", ""))
             and not _JUNK_FILE.search(i["title"])]
    if lead:
        lead_title = "File:" + lead.replace("_", " ")
        files = [lead_title] + [f for f in files if f != lead_title]
    if not files:
        return []
    info = fetch(api, {"action": "query", "format": "json", "formatversion": 2, "titles": "|".join(files[:40]),
                       "prop": "imageinfo|templates", "tlnamespace": 10, "tllimit": "max",
                       "iiprop": "url|size|mime|extmetadata", "iiurlwidth": width,
                       "iiextmetadatafilter": "License|LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|NonFree|UsageTerms"})
    out = []
    title_words = {w for w in _norm(page.get("title", article)).split() if len(w) > 3}
    for p in (info.get("query") or {}).get("pages") or []:
        cand = _commons_candidate(p, lead=lead, title_words=title_words, log=log)
        if cand:
            out.append(cand)
    out.sort(key=lambda c: -c["score"])
    return out


def _commons_candidate(p: dict[str, Any], *, lead: str | None = None, title_words: set[str] = frozenset(),
                       log: Callable[[str], None] = lambda m: None, force: bool = False) -> dict[str, Any] | None:
    ii = (p.get("imageinfo") or [{}])[0]
    meta = {k: plain((v or {}).get("value")) for k, v in (ii.get("extmetadata") or {}).items()}
    name = p.get("title", "")
    if p.get("imagerepository") not in ("shared", None) and not force:  # not on Commons: may be non-free
        return None
    if meta.get("NonFree", "").lower() in ("true", "1", "yes"):
        return None
    ok, why = commons_license_ok(meta.get("License", ""), meta.get("LicenseShortName", ""),
                                 [t.get("title", "") for t in p.get("templates") or []])
    if not ok:
        log(f"  Wikimedia Commons: {name} skipped ({why})")
        return None
    if not force and ((ii.get("width") or 0) < 200 or (ii.get("height") or 0) < 120):
        return None
    described = name + " " + meta.get("ImageDescription", "")
    score = 0.0
    if lead and name.replace("_", " ") == "File:" + lead.replace("_", " "):
        score += 3
    if _DIAGRAM_WORDS.search(described):
        score += 2
    if name.lower().endswith(".svg"):
        score += 1
    if _PHOTO_WORDS.search(described):
        score -= 3
    score += 0.5 * len(set(title_words) & set(_norm(name).split()))
    original = ii.get("url")
    return {
        "source": "wikimedia", "file": name, "data": None,
        "url": original,
        # the original SVG, or a 800 px copy of a large photo
        "download": original if name.lower().endswith(".svg") else (ii.get("thumburl") or original),
        "thumbnail": ii.get("thumburl") or original,
        "page": ii.get("descriptionurl"),
        "author": meta.get("Artist") or meta.get("Credit") or "",
        "license": meta.get("LicenseShortName", ""),
        "license_url": meta.get("LicenseUrl", ""),
        "credit": f"{name} on Wikimedia Commons",
        "description": meta.get("ImageDescription", ""),
        "score": round(score, 2),
    }


def image_by_file(file: str, *, fetch: Fetch = fetch_json, width: int = 800,
                  log: Callable[[str], None] = print) -> dict[str, Any] | None:
    """One Commons file, as image_candidates gives it (for --image); its
    license is still checked."""
    file = file if file.lower().startswith("file:") else "File:" + file
    info = fetch("https://commons.wikimedia.org/w/api.php", {
        "action": "query", "format": "json", "formatversion": 2, "titles": file,
        "prop": "imageinfo|templates", "tlnamespace": 10, "tllimit": "max",
        "iiprop": "url|size|mime|extmetadata", "iiurlwidth": width,
        "iiextmetadatafilter": "License|LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|NonFree"})
    pages = (info.get("query") or {}).get("pages") or []
    if not pages or pages[0].get("missing") or not pages[0].get("imageinfo"):
        return None
    return _commons_candidate(pages[0], log=log, force=True)


#: What the lookup writes about the chosen picture, from the candidate.
GEOMETRY_FIELDS = {"geometry_image": "url", "geometry_image_page": "page",
                   "geometry_image_author": "author", "geometry_image_license": "license",
                   "geometry_image_license_url": "license_url", "geometry_image_source": "source",
                   "geometry_image_credit": "credit"}
SOURCES = ("repository", "paper", "drawing", "wikimedia")  # "repository" covers the source code too


def _topic(bench: dict[str, Any]) -> set[str]:
    words = " ".join(_text(bench.get(k)) for k in ("title", "summary"))
    names = bench.get("alternative_names") if isinstance(bench.get("alternative_names"), list) else []
    words += " " + " ".join(_text(n) for n in names)
    return {w for w in re.findall(r"[a-z]{4,}", words.lower())
            if w not in {"benchmark", "flow", "with", "between", "solution", "compared", "problem"}}


def wikimedia_candidates(bench: dict[str, Any], *, lang: str, article: str | None, refresh: bool,
                         fetch: Fetch, log: Callable[[str], None]) -> tuple[list[dict[str, Any]], list[str]]:
    """Commons pictures of the problem's Wikipedia article; also fills the
    article field. Returns (candidates, keys written)."""
    written: list[str] = []
    found_article = None
    if article:
        title = _title_from_url(article) or article
        found_article = find_article([title], lang=lang, fetch=fetch)
        if not found_article:
            log(f"  Wikipedia: no article {title!r}")
    elif _filled(bench.get("wikipedia_article")):
        title = _title_from_url(str(bench["wikipedia_article"])) or str(bench["wikipedia_article"])
        found_article = find_article([title], lang=lang, fetch=fetch)
    if not found_article and not article:
        names = [_text(bench.get("title"))] if _filled(bench.get("title")) else []
        names += [str(n) for n in bench.get("alternative_names") or [] if _filled(n)] \
            if isinstance(bench.get("alternative_names"), list) else []
        # the other names first: the title is often the repository's name
        found_article = find_article(names[1:] + names[:1], lang=lang, fetch=fetch)
    if found_article and (article or _may_write(bench, "wikipedia_article", refresh)):
        if bench.get("wikipedia_article") != found_article["url"]:
            bench["wikipedia_article"] = found_article["url"]
            _note(bench, "wikipedia_article", source="Wikipedia", title=found_article["title"])
            written.append("wikipedia_article")
    if not found_article:
        log("  Wikipedia: no article about this problem found")
        return [], written
    cands = image_candidates(found_article["title"], lang=lang, fetch=fetch, log=log)
    for c in cands:
        c["article"] = found_article["title"]
    if not cands:
        log(f"  Wikipedia: “{found_article['title']}” shows no picture the platform may use")
    return cands, written


SOURCE_NAMES = {"user": "named by the benchmark's authors", "repository": "benchmark repository",
                "code": "source code", "paper": "cited paper", "drawing": "drawing from the metadata",
                "wikimedia": "Wikimedia Commons"}
_2D = re.compile(r"\b(2\s*-?\s*d|two[- ]dimensional|1\s*-?\s*d|one[- ]dimensional)\b", re.I)
_SHOWS_2D = re.compile(r"(\b2\s*-?\s*d\b|two[- ]dimensional|cross[- ]?section|\bsection\b|\bplane\b|planar|"
                       r"top view|plan view|in the plane)", re.I)
_SHOWS_3D = re.compile(r"(\b3\s*-?\s*d\b|three[- ]dimensional|perspective|isometric|vortices|vortex|photo)", re.I)


def is_2d(bench: dict[str, Any]) -> bool:
    """Is the benchmark a 1D or 2D problem (its dimension field)?"""
    return bool(_2D.search(_text(bench.get("dimension")))) if _filled(bench.get("dimension")) else False


def rank_of(source: str | None, *, checked: bool = True, two_d: bool = False) -> float:
    """How good a source of the geometry picture is, best first: the
    authors' own (0), the benchmark repository or the source code (1), an
    openly licensed cited paper (2), a drawing made from the metadata (3) --
    it shows this benchmark's own domain, in its dimension -- and Wikimedia
    Commons last (4), as it shows the problem in general (often in 3D).
    `checked` and `two_d` are kept for callers; they no longer change the rank."""
    if source == "user":
        return 0
    if source in ("repository", "code"):
        return 1
    if source == "paper":
        return 2
    if source == "drawing":
        return 3
    if source == "wikimedia":
        return 4
    return 6


def picture_rejected(bench: dict[str, Any]) -> str:
    """Why a picture an earlier run looked up is not one to keep ('' if it is):
    benchmantic's own copy taken for the repository's, or a Wikipedia picture
    that is not 2D for a 2D problem."""
    from metadata.geometry import OWN_COPY

    found = (bench.get("_lookup") or {}).get("geometry_figure")
    if not found or not _filled(bench.get("geometry_figure")):
        return ""
    source = _text(bench.get("geometry_image_source"))
    if source in ("repository", "code") and OWN_COPY.search(str(found.get("file") or "")):
        return "an earlier run took benchmantic's own copy for the repository's picture"
    if source == "wikimedia" and is_2d(bench):
        about = f"{found.get('file') or ''} {_text(bench.get('geometry_image_credit'))}"
        if not _SHOWS_2D.search(about) or _SHOWS_3D.search(about):
            return "a Wikipedia picture that is not 2D, for a 2D problem"
    return ""


def clear_picture(bench: dict[str, Any]) -> list[str]:
    """Empty the geometry picture's fields (and a caption the lookup wrote)."""
    keys = ["geometry_figure", *GEOMETRY_FIELDS] + (
        ["geometry_caption"] if "geometry_caption" in (bench.get("_lookup") or {}) else [])
    for key in keys:
        bench[key] = platform.placeholder(_spec(key))
        (bench.get("_lookup") or {}).pop(key, None)
        if key in (bench.get("_reviewed") or []):
            bench["_reviewed"].remove(key)
    return keys


def picture_rank(bench: dict[str, Any]) -> float:
    """The rank of the picture the benchmark has now; infinity without one.
    A picture a person named (geometry_figure not from the lookup) is 0."""
    if not _filled(bench.get("geometry_figure")):
        return math.inf
    found = (bench.get("_lookup") or {}).get("geometry_figure")
    if not found:
        return 0
    if picture_rejected(bench):
        return math.inf
    return rank_of(_text(bench.get("geometry_image_source")) or None,
                   checked=found.get("checked") != "no length checked", two_d=is_2d(bench))


def lookup_geometry(bench: dict[str, Any], *, out_dir: Path | None = None, stem: str = "benchmark",
                    sources: tuple[str, ...] = SOURCES, repository: Path | None = None,
                    implementation: Path | None = None, doi: str | None = None, email: str | None = None,
                    lang: str = "en", article: str | None = None, image: str | None = None,
                    user_picture: dict[str, Any] | None = None,
                    refresh: bool = False, fetch: Fetch = fetch_json, fetch_bytes=None,
                    drawer: Callable[..., dict[str, Any]] | None = None,
                    log: Callable[[str], None] = print) -> list[str]:
    """Find the geometry picture, best source first: one the authors name
    (user_picture: {"path" or "url", "credit", "license"}), the benchmark
    repository or the source code, the cited paper if openly licensed, a
    drawing made from the metadata, Wikipedia. A picture the benchmark
    already has is replaced only by one from a better source (refresh: also
    by the same rank; never a person's own). Keeps a copy as
    <stem>_geometry.<ext> in out_dir (named in geometry_figure) and notes
    where it is from. Returns the keys written."""
    from metadata import geometry as geo

    fetch_bytes = fetch_bytes or geo.fetch_bytes
    written: list[str] = []
    two_d = is_2d(bench)
    current = picture_rank(bench)
    forced = bool(image) or bool(user_picture)
    if not forced and current == 0:
        log("  geometry: a picture of your own is named in geometry_figure; nothing looked up")
        return written
    rejected = picture_rejected(bench)
    if rejected:
        log(f"  geometry: the picture it has is dropped -- {rejected}")
    better_than = math.inf if refresh else current  # a candidate must rank below this
    if current < math.inf and not refresh:
        log(f"  geometry: the benchmark has a picture from the {SOURCE_NAMES.get(_text(bench.get('geometry_image_source')), 'lookup')}; "
            "only a better source replaces it")
    topic = _topic(bench)
    pick = None
    fallback = None  # a picture ranked below a later source: used only if nothing better comes
    if user_picture:
        pick = _user_candidate(user_picture, repository=repository, implementation=implementation, log=log)
        if not pick:
            return written
    elif image:
        pick = image_by_file(image, fetch=fetch, log=log)
        if not pick:
            log(f"  Wikimedia Commons: no file {image!r} the platform may use")
            return written
    redraw = _text(bench.get("geometry_image_source")) == "drawing" and current < math.inf and not refresh

    def beaten(rank: float, source: str) -> bool:
        # a drawing is drawn again over the earlier drawing: its description may have changed
        return rank >= better_than and not (redraw and source == "drawing" and rank == better_than)

    for source in ([] if forced else sources):
        if beaten(rank_of(source, two_d=two_d), source):
            continue  # cannot be better than what the benchmark has
        try:
            if source == "repository":
                cands = []
                root = repository or _git_root(implementation)
                code_root = Path(implementation) if implementation else None
                if root or code_root:
                    cands = geo.repository_candidates(
                        root, repo_url=_text(bench.get("repository")) or None,
                        license=geo.repository_license(root) if root else None, topic=topic, two_d=two_d,
                        code_root=code_root, code_license=geo.repository_license(_git_root_any(code_root) or code_root)
                        if code_root else None)
                elif _filled(bench.get("repository")):
                    cands = geo.remote_repository_candidates(_text(bench["repository"]), fetch=fetch,
                                                             fetch_bytes=fetch_bytes, topic=topic)
                if not cands:
                    log("  repository and source code: no picture of the set-up in their documentation")
            elif source == "paper":
                pub = bench.get("publication") if isinstance(bench.get("publication"), dict) else {}
                cands = geo.paper_candidates(
                    doi or geo.find_doi(_text(pub.get("id"))) or geo.find_doi(_text(bench.get("source_description"))),
                    _text(pub.get("label")) or None, email=email or geo.default_email(), fetch=fetch,
                    fetch_bytes=fetch_bytes, topic=topic, two_d=two_d, log=log)
            elif source == "drawing":
                cands, w = drawing_candidates(bench, repository=repository or _git_root(implementation),
                                              implementation=implementation, drawer=drawer, refresh=refresh, log=log)
                written += w
            else:
                cands, w = wikimedia_candidates(bench, lang=lang, article=article, refresh=refresh,
                                                fetch=fetch, log=log)
                if two_d:
                    flat = [c for c in cands if _SHOWS_2D.search(f"{c['file']} {c.get('description', '')}")
                            and not _SHOWS_3D.search(f"{c['file']} {c.get('description', '')}")]
                    if cands and not flat:
                        log("  Wikimedia Commons: the article's pictures are not 2D, and this is a 2D problem")
                    cands = flat
                written += w
        except (LookupError_, geo.SourceError) as exc:
            log(f"  {source}: could not be reached ({exc})")
            continue
        for cand in cands:
            rank = rank_of(cand["source"], checked=bool(cand.get("checked", True)), two_d=two_d)
            if beaten(rank, cand["source"]):
                continue
            try:
                cand["bytes"], cand["suffix"] = geo.picture_bytes(cand, fetch_bytes=fetch_bytes)
            except (geo.SourceError, OSError) as exc:
                log(f"  {source}: {cand['file']} skipped ({exc})")
                continue
            later = [rank_of(s, two_d=two_d) for s in sources[sources.index(source) + 1:]]
            if any(r < rank for r in later):
                # e.g. a drawing none of whose sizes could be checked (3D problem): try the rest first
                log("  drawing: no length could be checked against a value of the metadata; trying Wikipedia first")
                fallback = fallback or cand
                break
            pick = cand
            break
        if pick:
            break
    if not pick and fallback is not None:
        pick = fallback
        log("  drawing: used, though its sizes are not checked against the metadata")
    if not pick:
        if rejected:
            written += clear_picture(bench)
            log("  geometry: no other picture found; the geometry stays empty (a placeholder on the platform)")
            return list(dict.fromkeys(written))
        log("  geometry: nothing better found; the picture stays as it is" if current < math.inf
            else "  geometry: no picture found; geometry_figure stays empty")
        return written
    if "bytes" not in pick:
        try:
            pick["bytes"], pick["suffix"] = geo.picture_bytes(pick, fetch_bytes=fetch_bytes)
        except (geo.SourceError, OSError) as exc:
            log(f"  geometry: {pick['file']} could not be read ({exc})")
            return written
    name = geo.save_picture(pick["bytes"], pick["suffix"], out_dir or Path("."), stem)
    info = {"source": SOURCE_NAMES[pick["source"]], "file": pick["file"],
            "article": pick.get("article"), "score": pick.get("score"),
            "checked": (", ".join(pick["checked"]) if pick.get("checked") else "no length checked")
            if pick["source"] == "drawing" else None}
    replaced = current < math.inf
    bench["geometry_figure"] = name
    _note(bench, "geometry_figure", **info)
    written.append("geometry_figure")
    reviewed = bench.get("_reviewed") or []
    for key, attr in GEOMETRY_FIELDS.items():
        value = pick.get(attr) or ""
        if bench.get(key) != value:
            bench[key] = value if value else platform.placeholder(_spec(key))
            written.append(key)
        _note(bench, key, **info)
        if key in reviewed:
            reviewed.remove(key)  # a new picture: to check again
    if "geometry_figure" in reviewed:
        reviewed.remove("geometry_figure")
    caption_from_lookup = "geometry_caption" in (bench.get("_lookup") or {})
    if pick.get("description") and (caption_from_lookup or not _filled(bench.get("geometry_caption"))):
        bench["geometry_caption"] = first_sentence(pick["description"])
        _note(bench, "geometry_caption", **info)
        written.append("geometry_caption")
    log(f"  geometry: {pick['credit']} ({pick.get('license') or 'license of the repository'}"
        + (f", {pick['author']}" if pick.get("author") else "") + f") -> {name}"
        + (" (replaces the earlier picture, from a lower-ranked source)" if replaced else ""))
    return list(dict.fromkeys(written))


def _user_candidate(spec: dict[str, Any], *, repository: Path | None, implementation: Path | None,
                    log: Callable[[str], None]) -> dict[str, Any] | None:
    """The picture the run config names (geometry_picture): a file or a web address."""
    from metadata import geometry as geo

    where = str(spec.get("path") or spec.get("url") or "").strip()
    if not where:
        return None
    root = repository or _git_root(implementation)
    license = spec.get("license") or (geo.repository_license(root) if root else None) or ""
    cand = {"source": "user", "file": Path(where).name if not where.startswith("http") else where,
            "url": where if where.startswith("http") else "", "page": spec.get("page") or (where if where.startswith("http") else ""),
            "author": spec.get("author") or "", "license": license, "license_url": spec.get("license_url") or "",
            "credit": spec.get("credit") or "Provided by the benchmark's authors",
            "description": spec.get("caption") or "", "score": None, "data": None}
    if not where.startswith("http"):
        path = Path(where).expanduser()
        if not path.is_file():
            log(f"  geometry: the picture named in the run config is not there: {path}")
            return None
        cand["path"] = path
    elif not where.startswith("https://"):
        log("  geometry: the picture named in the run config must be a file or an https address")
        return None
    return cand


def _git_root_any(path: Path | None) -> Path | None:
    p = Path(path).resolve() if path else None
    while p and p != p.parent:
        if (p / ".git").exists():
            return p
        p = p.parent
    return None


_MESH_WORDS = re.compile(r"(\[Grid\]|gmsh|blockMesh|mesh|Radial|Cells|Point\(|Circle\(|Rectangle|Polygon|"
                         r"UpperRight|LowerLeft|radius|Radius|length|Length|width|height)")


def drawing_inputs(repository: Path | None, implementation: Path | None,
                   *, max_docs: int = 12_000, max_code: int = 14_000) -> tuple[str, str]:
    """(documentation, code) for drawing the geometry: the Markdown next to
    the implementation and in the repository, and the files that build the
    mesh or set its sizes (one of each name)."""
    docs, seen = [], set()
    folders: list[Path] = []
    if implementation:
        p = Path(implementation).resolve()
        for _ in range(4):
            folders.append(p)
            if repository and p == Path(repository).resolve():
                break
            p = p.parent
    if repository:
        folders += [Path(repository), Path(repository) / "docs", Path(repository) / "doc"]
    for folder in folders:
        for f in sorted(folder.glob("*.md")) if folder.is_dir() else []:
            if f.resolve() in seen or f.name.upper().startswith(("LICENSE", "CHANGELOG", "CONTRIBUTING")):
                continue
            seen.add(f.resolve())
            docs.append(f"### {f.name}\n{f.read_text(encoding='utf-8', errors='replace')}")
    code, names = [], set()
    if implementation and Path(implementation).is_dir():
        files = [f for f in Path(implementation).rglob("*") if f.is_file() and f.stat().st_size < 100_000
                 and not any(part.startswith(".") for part in f.relative_to(implementation).parts)
                 and (f.suffix in (".geo", ".input", ".py", ".hh", ".cc", ".cpp", ".h", ".json", ".yaml", ".yml")
                      or f.name in ("blockMeshDict", "snappyHexMeshDict"))]
        for f in sorted(files, key=lambda f: (f.suffix not in (".geo", ".input") and f.name != "blockMeshDict",
                                              f.stat().st_size)):
            if f.name in names:
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
            if f.suffix in (".geo", ".input") or f.name == "blockMeshDict" or _MESH_WORDS.search(text):
                names.add(f.name)
                code.append(f"### {f.relative_to(implementation).as_posix()}\n{text}")
    return "\n".join(docs)[:max_docs], "\n".join(code)[:max_code]


def drawing_candidates(bench: dict[str, Any], *, repository: Path | None, implementation: Path | None,
                       drawer: Callable[..., dict[str, Any]] | None, refresh: bool,
                       log: Callable[[str], None]) -> tuple[list[dict[str, Any]], list[str]]:
    """A drawing of the geometry from its description in geometry_drawing --
    the one there (yours, or an earlier one), else one the LLM writes now.
    The description is checked against the metadata first."""
    from metadata import drawing, geometry as geo

    written: list[str] = []
    docs, code = drawing_inputs(repository, implementation)
    spec = bench.get("geometry_drawing") if isinstance(bench.get("geometry_drawing"), dict) else None
    from ai.drawing_inference import context_text, values_of
    values = values_of(bench, docs)
    if spec is not None:
        try:
            spec, svg = drawing.draw(spec, context=context_text(bench, docs) + "\n" + code, values=values)
        except drawing.DrawingError as exc:
            log(f"  drawing: the description in geometry_drawing does not fit the metadata ({exc})")
            if drawer is None or "geometry_drawing" in (bench.get("_reviewed") or []):
                return [], written  # yours: fix it in the review
            log("  drawing: asking the LLM for a new one")
            spec = None
    if spec is not None:
        pass
    elif drawer is None:
        log("  drawing: no LLM to describe the geometry (run with the LLM, or write geometry_drawing)")
        return [], written
    else:
        try:
            result = drawer(bench, docs=docs, code=code)
        except (RuntimeError, ValueError) as exc:
            log(f"  drawing: the LLM gave no drawing that fits the metadata ({exc})")
            return [], written
        spec, svg = result["drawing"], result["svg"]
        bench["geometry_drawing"] = spec
        bench.setdefault("_ai", {})["geometry_drawing"] = {
            "confidence": result.get("confidence"), "explanation": result.get("explanation", "")}
        written.append("geometry_drawing")
    root = repository
    checked = drawing.checked_lengths(spec, values)
    return [{"source": "drawing", "file": "a drawing from the metadata", "data": svg.encode("utf-8"),
             "checked": checked,
             "url": "", "page": "", "author": "", "license": (geo.repository_license(root) if root else "") or "",
             "license_url": "", "credit": "Drawn by benchmantic from the benchmark's metadata",
             "description": spec.get("title", ""), "score": 1.0}], written


def _spec(key: str) -> dict[str, Any]:
    return next((s for s in platform.load_schema()["layers"]["benchmark"] if s["key"] == key), {"label": key})


def _git_root(path: Path | None) -> Path | None:
    """The checkout `path` lies in, if it is a benchmark repository."""
    p = Path(path).resolve() if path else None
    while p and p != p.parent:
        if (p / ".git").exists():
            return p if (p / "benchmark").is_dir() else None
        p = p.parent
    return None


# --------------------------------------------------------------------------
# TIB Terminology Service


def term_page(ontology: str, iri: str) -> str:
    return TIB_TERM_PAGE.format(ontology=urllib.parse.quote(ontology), iri=urllib.parse.quote(iri, safe=""))


def match_term(term: str, vocabularies: list[str], *, fetch: Fetch = fetch_json,
               threshold: float = MATCH_THRESHOLD) -> dict[str, Any] | None:
    """The TIB Terminology Service term closest to `term` in these
    vocabularies (earlier ones win a tie), or None if none is close enough."""
    if not term or not vocabularies:
        return None
    data = fetch(TIB_API, {"q": term, "ontology": ",".join(vocabularies), "rows": 25,
                           "type": "class,individual", "obsoletes": "false"})
    best = None
    for doc in (data.get("response") or {}).get("docs") or []:
        labels = [doc.get("label")] + list(doc.get("synonym") or [])
        score = max(similarity(term, lbl) for lbl in labels if lbl) if any(labels) else 0.0
        onto = doc.get("ontology_name") or ""
        rank = vocabularies.index(onto) if onto in vocabularies else len(vocabularies)
        key = (score, -rank)
        if score >= threshold and (best is None or key > best[0]):
            best = (key, doc)
    if not best:
        return None
    score, doc = best[0][0], best[1]
    description = doc.get("description") or []
    description = description[0] if isinstance(description, list) and description else description or ""
    onto = doc.get("ontology_name") or ""
    return {"term": doc.get("label"), "vocabulary": (doc.get("ontology_prefix") or onto).strip(),
            "ontology": onto, "iri": doc.get("iri"), "link": term_page(onto, doc.get("iri", "")),
            "definition": first_sentence(description, 300) if description else "", "score": round(score, 2)}


def benchmark_tags(bench: dict[str, Any]) -> list[tuple[str, str]]:
    """(kind, tag) for every tag of the benchmark, as the dashboard shows them."""
    out: list[tuple[str, str]] = []
    for kind in ("vv_type", "research_field", "governing_equations", "regime", "study_type", "keywords"):
        value = bench.get(kind)
        values = value if isinstance(value, list) else [value]
        for v in values:
            if _filled(v):
                tag = _text(v).strip(" \"'“”‘’„")
                if tag:
                    out.append((kind, tag))
    return out


def lookup_tags(bench: dict[str, Any], *, refresh: bool = False, fetch: Fetch = fetch_json,
                vocabularies: dict[str, list[str]] | None = None,
                log: Callable[[str], None] = print) -> list[str]:
    """Match every tag to a TIB Terminology Service term and write term,
    vocabulary and link into tag_meanings (a row per tag; the meaning only
    where it is empty). Returns ["tag_meanings"] if anything changed."""
    vocabularies = vocabularies or VOCABULARIES
    rows = bench.get("tag_meanings") if isinstance(bench.get("tag_meanings"), list) else []
    rows = [dict(r) for r in rows if isinstance(r, dict)]
    by_tag = {str(r.get("tag", "")).strip().lower(): r for r in rows}
    changed = False
    matched = 0
    tags = benchmark_tags(bench)
    for kind, tag in tags:
        row = by_tag.get(tag.lower())
        has_link = row is not None and _filled(row.get("link")) and "terminology.tib.eu" in str(row.get("link"))
        if has_link and not refresh:
            matched += 1
            continue
        found = match_term(tag, vocabularies.get(kind, []), fetch=fetch)
        if row is None and (found or kind != "keywords"):  # a keyword only gets a row if it has a term
            row = {"tag": tag, "meaning": "", "term": "", "vocabulary": "", "link": "", "iri": ""}
            rows.append(row)
            by_tag[tag.lower()] = row
            changed = True
        if not found:
            log(f"  TIB: no close term for “{tag}”")
            continue
        matched += 1
        for col in ("term", "vocabulary", "link", "iri"):
            if row.get(col) != found[col]:
                row[col] = found[col]
                changed = True
        if found["definition"] and not _filled(row.get("meaning")):
            row["meaning"] = found["definition"]
            changed = True
    if changed:
        bench["tag_meanings"] = rows
        _note(bench, "tag_meanings", source="TIB Terminology Service",
              matched=f"{matched} of {len(tags)} tags")
    log(f"  tags: {matched} of {len(tags)} matched to a TIB Terminology Service term")
    return ["tag_meanings"] if changed else []


# --------------------------------------------------------------------------


def run(block: dict[str, Any], *, geometry: bool = True, tags: bool = True, lang: str = "en",
        article: str | None = None, image: str | None = None, refresh: bool = False,
        out_dir: Path | None = None, stem: str = "benchmark", sources: tuple[str, ...] = SOURCES,
        repository: Path | None = None, implementation: Path | None = None, doi: str | None = None,
        email: str | None = None, fetch: Fetch = fetch_json, fetch_bytes=None,
        drawer: Callable[..., dict[str, Any]] | None = None, user_picture: dict[str, Any] | None = None,
        log: Callable[[str], None] = print) -> list[str]:
    """Look up what can be looked up for the block's benchmark, in place.
    Returns the paths written ('benchmark.<key>'). An unreachable source is
    reported and skipped."""
    bench = block.setdefault("benchmark", {})
    written: list[str] = []
    if geometry:
        written += lookup_geometry(bench, out_dir=out_dir, stem=stem, sources=sources, repository=repository,
                                   implementation=implementation, doi=doi, email=email, lang=lang,
                                   article=article, image=image, refresh=refresh, fetch=fetch,
                                   fetch_bytes=fetch_bytes, drawer=drawer, user_picture=user_picture, log=log)
    if tags:
        try:
            written += lookup_tags(bench, refresh=refresh, fetch=fetch, log=log)
        except LookupError_ as exc:
            log(f"  The TIB Terminology Service could not be reached ({exc}); the tags stay as they are.")
    return [f"benchmark.{k}" for k in written]
