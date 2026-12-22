# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
Where the geometry picture of a benchmark can come from, best first:

1. the benchmark repository: a picture its README or documentation shows (or
   one in a docs/figures folder named like a sketch of the set-up). Made for
   this benchmark, under the repository's own license.
2. the paper the code cites: a figure of the set-up, only if an open-access
   copy is under an open license (CC BY, CC BY-SA, CC0). Found through
   Crossref (the license, the bibliographic data) and Unpaywall (the open
   copy; needs a contact e-mail in UNPAYWALL_EMAIL), cut out of the PDF.
3. Wikipedia / Wikimedia Commons (metadata/lookup.py): a free picture the
   problem's article shows; public domain only where it holds worldwide.

Each source gives candidates as dicts:

    source        "repository" | "paper" | "wikimedia"
    file          what it is, for people (a path, "Fig. 2", "File:...")
    url           where the picture is (downloaded from there)
    data          the picture itself, where it is not on the web (a PDF figure, a local file)
    page          the page to link for the credit
    author, license, license_url, credit, description, score

The chosen one is downloaded once and kept next to the general metadata, so
the RO-Crate carries it and nothing links to the source at view time.
"""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

MAX_BYTES = 8 * 1024 * 1024
PICTURE_SUFFIXES = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")

DIAGRAM_WORDS = re.compile(
    r"(schemat|diagram|sketch|geometr|set-?up|scheme|configuration|domain|cross[- ]section|"
    r"illustrat|drawing|principle|definition|coordinates|problem statement|computational)", re.I)
RESULT_WORDS = re.compile(r"(convergence|error|result|comparison|contour|profile|plot|residual|"
                          r"histogram|velocity field|pressure field|benchmark results|timing)", re.I)
JUNK = re.compile(r"(logo|icon|badge|shields\.io|favicon|banner|avatar|screenshot|nfdi4ing|github|"
                  r"orcid|zenodo|license|reuse|codecov|binder)", re.I)

FetchBytes = Callable[[str], tuple[bytes, str]]


class SourceError(RuntimeError):
    """A source could not be reached or answered nonsense."""


def fetch_bytes(url: str, *, timeout: float = 30.0, max_bytes: int = MAX_BYTES) -> tuple[bytes, str]:
    from metadata.lookup import USER_AGENT
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(max_bytes + 1)
            kind = resp.headers.get("Content-Type", "")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SourceError(f"{url}: {exc}") from exc
    if len(data) > max_bytes:
        raise SourceError(f"{url}: larger than {max_bytes // (1024 * 1024)} MB")
    return data, kind


def picture_kind(data: bytes) -> str | None:
    """The suffix for these bytes if they are a picture we keep, else None."""
    head = data[:512]
    if head.startswith(b"\x89PNG"):
        return ".png"
    if head.startswith(b"\xff\xd8"):
        return ".jpg"
    if head.startswith(b"GIF8"):
        return ".gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if b"<svg" in data[:4096].lower():
        return ".svg"
    return None


def _score_text(text: str, topic: set[str]) -> float:
    score = 0.0
    if DIAGRAM_WORDS.search(text):
        score += 2
    if RESULT_WORDS.search(text):
        score -= 2
    words = set(re.findall(r"[a-z]{4,}", text.lower()))
    score += 0.5 * len(words & topic)
    return score


# --------------------------------------------------------------------------
# 1. the benchmark repository

_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+\"([^\"]*)\")?\s*\)")
_HTML_IMAGE = re.compile(r"<img\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"'][^>]*>", re.I)
_HTML_ALT = re.compile(r"\balt\s*=\s*[\"']([^\"']*)[\"']", re.I)
_RST_IMAGE = re.compile(r"^\s*\.\.\s+(?:image|figure)::\s*(\S+)", re.M)
_TEX_IMAGE = re.compile(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
_TEX_CAPTION = re.compile(r"\\caption\s*\{([^}]*)\}")
_DOC_FOLDERS = ("docs", "doc", "documentation", "figures", "figs", "images", "img", "assets", "media", "pics")
_DOC_SUFFIXES = (".md", ".rst", ".txt", ".html", ".tex", ".markdown")
_SKIP_FOLDERS = {".git", "node_modules", "outputs", "output", "results", "result", "build", ".snakemake",
                 "__pycache__", ".venv", "venv", "processor0", "processor1", "postProcessing", "VTK", "logs",
                 ".ipynb_checkpoints", "dist", "site-packages"}
_SETUP_NAME = re.compile(r"geometr|set-?up|sketch|schemat|domain|configuration|problem|cylinders?|annulus", re.I)
MAX_DOC_FILES = 300
#: The copy of the chosen picture that prepare_repository keeps next to the general
#: metadata: never a picture of the repository's own, whatever it shows.
OWN_COPY = re.compile(r"(^|/)benchmark/[^/]+/[^/]*_geometry\.(svg|png|jpe?g|gif|webp)$", re.I)


def _walk(root: Path, suffixes: tuple[str, ...], limit: int) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_FOLDERS and not d.startswith(".")]
        for name in filenames:
            if name.lower().endswith(suffixes):
                out.append(Path(dirpath) / name)
                if len(out) >= limit:
                    return out
    return out


def _refs_in(text: str) -> list[tuple[str, str]]:
    """(target, alt text) of every picture a Markdown / HTML / reST / LaTeX text shows."""
    refs = [(m.group(2), (m.group(1) or "") + " " + (m.group(3) or "")) for m in _MD_IMAGE.finditer(text)]
    for m in _HTML_IMAGE.finditer(text):
        alt = _HTML_ALT.search(m.group(0))
        refs.append((m.group(1), alt.group(1) if alt else ""))
    refs += [(m.group(1), "") for m in _RST_IMAGE.finditer(text)]
    for m in _TEX_IMAGE.finditer(text):
        caption = _TEX_CAPTION.search(text, m.end(), m.end() + 600)
        refs.append((m.group(1).strip(), caption.group(1) if caption else ""))
    return refs


def _context(text: str, target: str, width: int = 120) -> str:
    i = text.find(target)
    return text[max(0, i - width): i + width] if i >= 0 else ""


def _resolve(base: Path, target: str) -> Path | None:
    path = base / urllib.parse.unquote(target.split("#")[0].split("?")[0])
    if path.suffix.lower() in PICTURE_SUFFIXES:
        return path
    for suffix in PICTURE_SUFFIXES:  # LaTeX leaves the suffix out
        if path.with_suffix(suffix).is_file():
            return path.with_suffix(suffix)
    return None


def repository_candidates(root: Path | None, *, repo_url: str | None = None, license: str | None = None,
                          topic: set[str] = frozenset(), two_d: bool = False, code_root: Path | None = None,
                          code_license: str | None = None, extra_roots: list[Path] = ()) -> list[dict[str, Any]]:
    """Pictures of the set-up in the benchmark repository (`root`) and in the
    source code (`code_root`, e.g. the OpenFOAM case): every picture their
    documentation shows -- README, docs, any Markdown, reST, HTML or LaTeX
    file -- and pictures named like a sketch of the set-up anywhere in them;
    not logos, badges or result plots. Best first."""
    found: dict[Path, dict[str, Any]] = {}
    places = []
    if root:
        places.append((Path(root).resolve(), "repository", license))
    for extra in [code_root, *extra_roots]:
        if extra and Path(extra).is_dir() and all(Path(extra).resolve() != p[0] for p in places):
            places.append((Path(extra).resolve(), "code", code_license if extra == code_root else license))

    def add(base: Path, kind: str, lic: str | None, path: Path | None, alt: str, shown: bool, context: str = "") -> None:
        if path is None:
            return
        try:
            path = path.resolve()
            rel = path.relative_to(base).as_posix()
        except (ValueError, OSError):
            return
        if path.suffix.lower() not in PICTURE_SUFFIXES or not path.is_file() or JUNK.search(rel + " " + alt):
            return
        if _SKIP_FOLDERS & set(Path(rel).parts) or path.stat().st_size > MAX_BYTES:
            return
        if OWN_COPY.search(rel):
            return  # benchmantic's own copy of the picture (prepare_repository): not the authors' own
        if RESULT_WORDS.search(f"{path.stem} {alt}") and not DIAGRAM_WORDS.search(f"{path.stem} {alt}"):
            return  # a result plot, by its own name or caption
        text = f"{rel} {alt} {context}"
        score = _score_text(text, set(topic)) + (1.5 if shown else 0) + (0.5 if path.suffix.lower() == ".svg" else 0)
        if re.search(r"geometr|set-?up|sketch|schemat|domain", rel + " " + alt, re.I):
            score += 2
        if two_d and re.search(r"\b3\s*-?d\b|three[- ]dimensional|perspective|isometric", text, re.I):
            score -= 3
        if two_d and re.search(r"\b2\s*-?d\b|two[- ]dimensional|cross[- ]?section", text, re.I):
            score += 1
        old = found.get(path)
        if old:  # the same picture again: the better score, and the caption if this one has it
            old["score"] = max(old["score"], round(score, 2))
            if alt.strip() and not old["description"]:
                old["description"] = alt.strip()
            return
        is_repo = kind == "repository"
        where = "the benchmark repository" + (f" ({_repo_name(repo_url)})" if repo_url else "") if is_repo \
            else f"the source code ({base.name})"
        found[path] = {
            "source": kind, "file": rel, "data": None, "path": path,
            "url": _blob_url(repo_url, rel, raw=True) if is_repo else "",
            "page": _blob_url(repo_url, rel) if is_repo else "",
            "author": "", "license": lic or "", "license_url": "",
            "credit": f"{rel} in {where}", "description": alt.strip(), "score": round(score, 2),
        }

    for base, kind, lic in places:
        for doc in _walk(base, _DOC_SUFFIXES, MAX_DOC_FILES):
            if doc.name.upper().startswith(("LICENSE", "CHANGELOG", "CONTRIBUTING", "CODE_OF_CONDUCT")):
                continue
            try:
                text = doc.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for target, alt in _refs_in(text):
                if re.match(r"^[a-z]+:", target, re.I):  # a web address: badges, other sites
                    continue
                add(base, kind, lic, _resolve(doc.parent, target), alt, True, _context(text, target))
        for pic in _walk(base, PICTURE_SUFFIXES, 2000):
            rel = pic.relative_to(base).as_posix()
            in_docs = bool(set(p.lower() for p in Path(rel).parts[:-1]) & set(_DOC_FOLDERS))
            if in_docs or _SETUP_NAME.search(pic.stem):
                add(base, kind, lic, pic, "", False)
    return sorted((c for c in found.values() if c["score"] > 1),
                  key=lambda c: (-c["score"], c["source"] != "repository"))


def remote_repository_candidates(repo_url: str, *, fetch, fetch_bytes: FetchBytes = fetch_bytes,
                                 topic: set[str] = frozenset()) -> list[dict[str, Any]]:
    """The same as repository_candidates for a repository on GitHub, read
    through its API (no checkout needed)."""
    name = _repo_name(repo_url)
    if "/" not in name or "github.com" not in (repo_url or ""):
        return []
    info = fetch(f"https://api.github.com/repos/{name}", {}) or {}
    branch = info.get("default_branch") or "main"
    license = ((info.get("license") or {}).get("spdx_id") or "").replace("NOASSERTION", "")
    tree = fetch(f"https://api.github.com/repos/{name}/git/trees/{branch}", {"recursive": 1}) or {}
    paths = [t["path"] for t in tree.get("tree") or [] if t.get("type") == "blob"]
    texts = [p for p in paths if re.match(r"(?i)^(readme[^/]*|(%s)/.*\.(md|rst|txt|html))$" % "|".join(_DOC_FOLDERS), p)]
    shown: dict[str, tuple[str, str]] = {}
    for doc in texts[:20]:
        try:
            text = fetch_bytes(f"https://raw.githubusercontent.com/{name}/{branch}/{urllib.parse.quote(doc)}")[0]
        except SourceError:
            continue
        text = text.decode("utf-8", errors="replace")
        for target, alt in _refs_in(text):
            if re.match(r"^[a-z]+:", target, re.I):
                continue
            rel = os.path.normpath(os.path.join(os.path.dirname(doc), urllib.parse.unquote(target.split("#")[0])))
            shown[rel.replace(os.sep, "/")] = (alt, _context(text, target))
    out = []
    for rel in paths:
        if Path(rel).suffix.lower() not in PICTURE_SUFFIXES or JUNK.search(rel) or _SKIP_FOLDERS & set(Path(rel).parts):
            continue
        in_docs = rel.split("/")[0].lower() in _DOC_FOLDERS
        if rel not in shown and not in_docs:
            continue
        alt, context = shown.get(rel, ("", ""))
        if JUNK.search(alt):
            continue
        score = _score_text(f"{rel} {alt} {context}", set(topic)) + (1.5 if rel in shown else 0) \
            + (0.5 if rel.lower().endswith(".svg") else 0)
        if re.search(r"geometr|set-?up|sketch|schemat|domain", rel + " " + alt, re.I):
            score += 2
        if score <= 1:
            continue
        out.append({"source": "repository", "file": rel, "data": None,
                    "url": _blob_url(repo_url, rel, raw=True, ref=branch), "page": _blob_url(repo_url, rel, ref=branch),
                    "author": "", "license": license, "license_url": "",
                    "credit": f"{rel} in the benchmark repository ({name})", "description": alt.strip(),
                    "score": round(score, 2)})
    return sorted(out, key=lambda c: -c["score"])


def _repo_name(repo_url: str | None) -> str:
    m = re.search(r"github\.com/([^/]+/[^/#?]+)", repo_url or "")
    return m.group(1).removesuffix(".git") if m else (repo_url or "")


def _blob_url(repo_url: str | None, rel: str, *, raw: bool = False, ref: str = "HEAD") -> str:
    name = _repo_name(repo_url)
    if not name or "/" not in name:
        return ""
    if raw:
        return f"https://raw.githubusercontent.com/{name}/{ref}/{urllib.parse.quote(rel)}"
    return f"https://github.com/{name}/blob/{ref}/{urllib.parse.quote(rel)}"


def repository_license(root: Path) -> str | None:
    """The SPDX identifier of the repository's license, as far as it can be read."""
    reuse = root / "REUSE.toml"
    if reuse.is_file():
        m = re.search(r'SPDX-License-Identifier\s*=\s*"([^"]+)"', reuse.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
    for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"):
        p = root / name
        if p.is_file():
            head = p.read_text(encoding="utf-8", errors="replace")[:600]
            for pattern, spdx in ((r"MIT License", "MIT"), (r"Apache License,?\s+Version 2", "Apache-2.0"),
                                  (r"GNU GENERAL PUBLIC LICENSE\s+Version 3", "GPL-3.0-or-later"),
                                  (r"BSD 3-Clause", "BSD-3-Clause"), (r"Attribution 4\.0", "CC-BY-4.0"),
                                  (r"CC0", "CC0-1.0")):
                if re.search(pattern, head, re.I):
                    return spdx
    licenses = root / "LICENSES"
    if licenses.is_dir():
        names = sorted(p.stem for p in licenses.glob("*.txt"))
        if len(names) == 1:
            return names[0]
    return None


# --------------------------------------------------------------------------
# 2. the cited paper, if openly licensed

OPEN_LICENSES = (  # (pattern in a license URL or Unpaywall code, shown as, SPDX)
    (r"publicdomain/zero|\bcc0\b", "CC0 1.0", "CC0-1.0"),
    (r"licenses/by-sa/([\d.]+)|\bcc-by-sa\b", "CC BY-SA", "CC-BY-SA"),
    (r"licenses/by/([\d.]+)|\bcc-by\b(?!-n)", "CC BY", "CC-BY"),
)
_NOT_OPEN = re.compile(r"(-nc|-nd|/by-nc|/by-nd|noncommercial|noderiv)", re.I)


def open_license(text: str | None) -> tuple[str, str] | None:
    """(name, link) if `text` (a license URL or an Unpaywall code such as
    "cc-by") is a license that allows showing the figure, else None."""
    if not text or _NOT_OPEN.search(text):
        return None
    for pattern, name, _ in OPEN_LICENSES:
        m = re.search(pattern, text, re.I)
        if m:
            version = m.group(1) if m.groups() and m.group(1) else ""
            url = text if text.startswith("http") else ""
            return (f"{name} {version}".strip(), url)
    return None


def find_doi(text: str) -> str | None:
    m = re.search(r"(10\.\d{4,9}/[^\s\"<>]+)", text or "")
    return m.group(1).rstrip(".,;)") if m else None


def paper_record(doi: str, *, fetch) -> dict[str, Any] | None:
    """Crossref's record: title, authors, year, journal, licenses."""
    data = fetch(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}", {})
    msg = (data or {}).get("message") or {}
    if not msg:
        return None
    authors = [" ".join(x for x in (a.get("given"), a.get("family")) if x) for a in msg.get("author") or []]
    year = ((msg.get("issued") or {}).get("date-parts") or [[None]])[0][0]
    return {"doi": doi, "title": (msg.get("title") or [""])[0], "authors": [a for a in authors if a],
            "year": year, "journal": (msg.get("container-title") or [""])[0],
            "licenses": [lic.get("URL", "") for lic in msg.get("license") or []]}


def find_paper(citation: str, *, fetch) -> str | None:
    """The DOI of a cited paper given only as text, if Crossref is sure of it."""
    if not citation or len(citation) < 20:
        return None
    data = fetch("https://api.crossref.org/works", {"query.bibliographic": citation, "rows": 1})
    items = ((data or {}).get("message") or {}).get("items") or []
    if not items:
        return None
    title = (items[0].get("title") or [""])[0].lower()
    words = set(re.findall(r"[a-z]{4,}", title))
    cited = set(re.findall(r"[a-z]{4,}", citation.lower()))
    return items[0].get("DOI") if words and len(words & cited) / len(words) >= 0.6 else None


def short_citation(rec: dict[str, Any]) -> str:
    authors = rec.get("authors") or []
    who = (authors[0].split()[-1] + (" et al." if len(authors) > 2 else f" and {authors[1].split()[-1]}"
                                     if len(authors) == 2 else "")) if authors else ""
    parts = [p for p in (f"{who} ({rec['year']})" if who and rec.get("year") else who,
                         rec.get("title"), rec.get("journal")) if p]
    return ", ".join(parts)


def open_copy(doi: str, *, email: str | None, fetch) -> dict[str, str] | None:
    """An open-access PDF of the paper under an open license (Unpaywall)."""
    if not email:
        return None
    data = fetch(f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}", {"email": email})
    locations = [(data or {}).get("best_oa_location")] + list((data or {}).get("oa_locations") or [])
    for loc in locations:
        if not loc or not loc.get("url_for_pdf"):
            continue
        lic = open_license(loc.get("license"))
        if lic:
            return {"pdf": loc["url_for_pdf"], "license": lic[0], "license_url": lic[1],
                    "page": loc.get("url_for_landing_page") or loc.get("url") or f"https://doi.org/{doi}"}
    return None


_CAPTION = re.compile(r"^\s*(fig\.?|figure)\s*(\d+)\s*[.:|]?", re.I)


def pdf_figures(pdf: bytes, *, max_pages: int = 30, dpi: int = 160) -> list[dict[str, Any]]:
    """Every captioned figure of a PDF: number, caption and a PNG of the area
    above the caption (where the figure is), on pages that have drawings or
    pictures there."""
    import fitz  # PyMuPDF

    out = []
    doc = fitz.open(stream=pdf, filetype="pdf")
    for page_no, page in enumerate(doc):
        if page_no >= max_pages:
            break
        width = page.rect.width
        blocks = [b for b in page.get_text("dict")["blocks"]]
        text_blocks = []
        for b in blocks:
            if b.get("type") != 0:
                continue
            t = " ".join(span["text"] for line in b["lines"] for span in line["spans"]).strip()
            text_blocks.append((fitz.Rect(b["bbox"]), t))
        art = [fitz.Rect(b["bbox"]) for b in blocks if b.get("type") == 1]
        art += [d["rect"] for d in page.get_drawings() if d["rect"].width > 20 or d["rect"].height > 20]
        for rect, t in text_blocks:
            m = _CAPTION.match(t)
            if not m:
                continue
            narrow = rect.width < 0.55 * width
            x0, x1 = (0, width) if not narrow else ((0, width / 2) if rect.x0 < width / 2 else (width / 2, width))
            # the figure: from the body text above the caption down to the caption
            top = page.rect.y0 + 36
            for r, txt in text_blocks:
                if r.y1 <= rect.y0 - 2 and r.x0 < x1 and r.x1 > x0 and len(txt) > 200 and not _CAPTION.match(txt):
                    top = max(top, r.y1 + 2)
            area = fitz.Rect(x0 + 18, top, x1 - 18, rect.y0 - 2)
            if area.height < 60 or not any(a.intersects(area) for a in art):
                continue
            pix = page.get_pixmap(clip=area, dpi=dpi)
            out.append({"number": int(m.group(2)), "caption": t, "page": page_no + 1, "png": pix.tobytes("png")})
    return out


def paper_candidates(doi: str | None, citation: str | None, *, email: str | None, fetch,
                     fetch_bytes: FetchBytes = fetch_bytes, topic: set[str] = frozenset(), two_d: bool = False,
                     log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    doi = doi or find_paper(citation or "", fetch=fetch)
    if not doi:
        log("  paper: no DOI of a cited paper found (give one with --doi)")
        return []
    rec = paper_record(doi, fetch=fetch) or {"doi": doi, "authors": [], "licenses": []}
    copy = open_copy(doi, email=email, fetch=fetch)
    if copy is None:
        if not email:
            log("  paper: set UNPAYWALL_EMAIL (your e-mail) to look for an openly licensed copy")
        else:
            log(f"  paper: {doi} has no open-access copy under an open license; its figures are not used")
        return []
    import importlib.util
    if importlib.util.find_spec("fitz") is None:
        log("  paper: install PyMuPDF (pip install pymupdf) to take a figure out of the PDF")
        return []
    pdf, _ = fetch_bytes(copy["pdf"])
    if not pdf.startswith(b"%PDF"):
        log(f"  paper: {copy['pdf']} is not a PDF")
        return []
    for url in rec.get("licenses") or []:  # Crossref names the exact version
        exact = open_license(url)
        if exact and exact[0].split()[:2] == copy["license"].split()[:2]:
            copy["license"], copy["license_url"] = exact
            break
    cite = short_citation(rec) if rec.get("title") else f"doi:{doi}"
    out = []
    for fig in pdf_figures(pdf):
        score = _score_text(fig["caption"], set(topic)) + (0.6 if fig["number"] == 1 else 0.3 if fig["number"] == 2 else 0)
        if two_d and re.search(r"\b3\s*-?d\b|three[- ]dimensional|perspective", fig["caption"], re.I):
            score -= 3
        if score <= 1:
            continue
        out.append({"source": "paper", "file": f"Fig. {fig['number']}", "data": fig["png"],
                    "url": f"https://doi.org/{doi}", "page": copy["page"],
                    "author": ", ".join(rec.get("authors") or []), "license": copy["license"],
                    "license_url": copy["license_url"], "credit": f"Fig. {fig['number']} in {cite}",
                    "description": re.sub(_CAPTION, "", fig["caption"]).strip(), "score": round(score, 2)})
    if not out:
        log(f"  paper: no figure of the set-up found in {cite}")
    return sorted(out, key=lambda c: -c["score"])


# --------------------------------------------------------------------------
# keeping the chosen picture


def picture_bytes(pick: dict[str, Any], *, fetch_bytes: FetchBytes = fetch_bytes) -> tuple[bytes, str]:
    """The picture of a candidate, and its suffix."""
    if pick.get("data") is not None:
        data = pick["data"]
    elif pick.get("path"):
        data = Path(pick["path"]).read_bytes()
    else:
        data, _ = fetch_bytes(pick["download"] if pick.get("download") else pick["url"])
    if len(data) > MAX_BYTES:
        raise SourceError(f"{pick['file']}: larger than {MAX_BYTES // (1024 * 1024)} MB")
    kind = picture_kind(data)
    if not kind:
        raise SourceError(f"{pick['file']}: not a picture")
    return data, kind


def save_picture(data: bytes, suffix: str, folder: Path, stem: str) -> str:
    """Write the picture as <stem>_geometry<suffix> in `folder` (other
    suffixes of it removed); returns the file name."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{stem}_geometry.*"):
        if old.suffix.lower() in PICTURE_SUFFIXES and old.suffix.lower() != suffix:
            old.unlink()
    name = f"{stem}_geometry{suffix}"
    (folder / name).write_bytes(data)
    return name


def default_email() -> str | None:
    return os.environ.get("UNPAYWALL_EMAIL") or os.environ.get("BENCHMANTIC_EMAIL") or None
