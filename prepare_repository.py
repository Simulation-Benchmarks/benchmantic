#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
prepare_repository.py

Brings benchmantic's description of a benchmark into an existing benchmark
repository (e.g. Simulation-Benchmarks/rotating-cylinders), without touching
that repository: it writes a folder holding only the files to copy, each at
the path it belongs at in the repository, and COPY.md, which says what goes
where and why.

    # a new branch from main in the repository, with the changes committed (not pushed):
    python3 prepare_repository.py outputs/dumux --repository ../rotating-cylinders --branch

    # or only the files, and COPY.md:
    python3 prepare_repository.py outputs/dumux --repository ../rotating-cylinders
    # -> outputs/dumux/for-repository/
    #      COPY.md
    #      benchmark/1.0.1/<name>_benchmark.jsonld     the description, as this version
    #      benchmark/1.0.1/<name>_metadata.jsonld      general metadata (benchmark fields, authors, license)
    #      dumux/<name>_dumux_metadata.jsonld          DuMux's metadata (method, solver, dependencies, ...)
    #      openfoam/<name>_openfoam_metadata.jsonld    OpenFOAM's, if the repository has it already
    #      .github/workflows/....yml                   CI pointed at the new description

What it does:
  - keeps the benchmark's version: a benchmark version names its definition
    (configurations, parameters, units, values), so the description goes into
    the existing version folder with the same definition. Only a different
    definition is a new version -- then it stops and asks for --version. New
    metadata, CI or images are repository releases (CHANGELOG), not versions;
  - splits the platform metadata: the benchmark's fields next to the description,
    each software's in that software's folder -- merged with what the repository
    already has (other software, fields filled in there);
  - finds every text file in the repository that names the description CI uses
    now (benchmark/<version>/<file>) and writes it again naming the new one;
  - compares the configurations of the old and the new description -- their
    ids, parameter names, units and values -- because the repository's run
    scripts read them by name: if they are the same, nothing else needs to change;
  - checks that REUSE.toml (if any) licenses the new files.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from metadata import platform  # noqa: E402

TEXT_SUFFIXES = {".yml", ".yaml", ".md", ".py", ".cff", ".txt", ".toml", ".cfg", ".ini", ".sh", ".json"}
SKIP_DIRS = {".git", "node_modules", "outputs", "results", ".snakemake", "__pycache__"}
DESCRIPTION_REF = re.compile(r"benchmark/[0-9][0-9A-Za-z.\-_]*/[A-Za-z0-9_.\-]+\.jsonl?d?")


@dataclass
class Plan:
    out: Path
    version: str
    files: list[tuple[str, str, str]] = field(default_factory=list)   # (path in repo, new/replaces, why)
    remove: list[tuple[str, str]] = field(default_factory=list)       # (path in repo, why)
    changes: dict[str, list[tuple[int, str, str]]] = field(default_factory=dict)  # path -> (line, old, new)
    mentions: list[tuple[str, int, str]] = field(default_factory=list)  # (path, line, text)
    commit: str = ""
    checks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    general_changed: bool = False


# ---------------------------------------------------------------------------
# reading


def _local_repository(repository: str) -> Path:
    """A local clone as given; a URL is cloned into the current folder first."""
    from metadata import repo_source

    url, ref, _ = repo_source.split_link(repository)
    if not repo_source.is_remote_source(url):
        return Path(repository)
    folder = Path(url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1])
    return folder if folder.exists() else repo_source.resolve_source(url, ref=ref, clone_dir=folder)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _find_outputs(output_dir: Path) -> tuple[Path, Path | None]:
    benches = sorted(output_dir.glob("*_benchmark.jsonld"))
    if len(benches) != 1:
        raise SystemExit(f"Error: expected one *_benchmark.jsonld in {output_dir}, found {len(benches)}.")
    dataset = platform.dataset_path_for(benches[0])
    return benches[0], dataset if dataset.exists() else None


def _benchmark_node(doc: dict) -> dict:
    for node in doc.get("@graph") or []:
        t = node.get("@type")
        if t == "m4i:Benchmark" or (isinstance(t, list) and "m4i:Benchmark" in t):
            return node
    raise SystemExit("Error: no m4i:Benchmark in the description.")


def _version_key(v: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"[.\-]", v))


def _text_files(repo: Path):
    for p in repo.rglob("*"):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(repo).parts) \
                and (p.suffix in TEXT_SUFFIXES or p.name in {"Snakefile", "CITATION.cff"}) \
                and p.stat().st_size < 2_000_000:
            try:
                yield p, p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue


def configurations(path: Path) -> dict[str, dict[str, tuple[Any, str | None]]]:
    """{configuration id: {parameter: (value, unit)}} of a description."""
    src = platform.sources_from_files(path)
    out = {}
    for ref in platform._as_list(src.bench.get("has parameter set")):  # noqa: SLF001
        node = src.node(ref)
        params = {}
        for part in platform._as_list(node.get("has part")):  # noqa: SLF001
            p = src.node(part)
            if p.get("label"):
                unit = platform._short_iri(p.get("has unit"))  # noqa: SLF001
                params[p["label"]] = (platform._variable_value(p), (unit or "").split(":")[-1].split("/")[-1] or None)  # noqa: SLF001
        out[str(node.get("identifier") or node.get("label"))] = params
    return out


def compare(old: Path, new: Path) -> list[str]:
    """Differences that a run script reading parameters by name would notice."""
    a, b = configurations(old), configurations(new)
    diffs = []
    if set(a) != set(b):
        diffs.append(f"configurations differ: only in the old one {sorted(set(a) - set(b))}, "
                     f"only in the new one {sorted(set(b) - set(a))}")
    for cid in sorted(set(a) & set(b)):
        pa, pb = a[cid], b[cid]
        if set(pa) != set(pb):
            diffs.append(f"{cid}: parameters only in the old one {sorted(set(pa) - set(pb))}, "
                         f"only in the new one {sorted(set(pb) - set(pa))}")
        for name in sorted(set(pa) & set(pb)):
            (va, ua), (vb, ub) = pa[name], pb[name]
            if ua != ub:
                diffs.append(f"{cid}: {name} has unit {ua} in the old one, {ub} in the new one")
            try:
                same = float(va) == float(vb)
            except (TypeError, ValueError):
                same = str(va) == str(vb)
            if not same:
                diffs.append(f"{cid}: {name} = {va} in the old one, {vb} in the new one")
    return diffs


def text_of(value: Any) -> str:
    return "" if value is None or platform.is_placeholder(value) else str(value)


def _is_description(path: Path) -> bool:
    """A benchmark description (not a metadata file such as
    <name>_metadata.jsonld, which also lives under benchmark/<version>/)."""
    try:
        doc = _json(path)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return False
    if not isinstance(doc, dict) or platform.read_block(doc):
        return False
    try:
        return bool(_benchmark_node(doc))
    except SystemExit:  # no m4i:Benchmark: not a description
        return False


def _existing_platform_files(repo: Path) -> list[tuple[str, dict, dict]]:
    """Every JSON(-LD) file in the repository holding platform metadata."""
    found = []
    for p in sorted(repo.rglob("*.json*")):
        rel = p.relative_to(repo)
        if any(part in SKIP_DIRS for part in rel.parts) or p.suffix not in (".json", ".jsonld"):
            continue
        try:
            doc = _json(p)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
        block = platform.read_block(doc) if isinstance(doc, dict) else None
        if block:
            found.append((rel.as_posix(), doc, block))
    return found


def _software_folder(repo: Path, name: str, impl: dict) -> str:
    """The repository's folder for this software: 'dumux' for DuMux."""
    wanted = {name.lower(), text_of(impl.get("software_name")).lower()}
    for d in sorted(repo.iterdir()):
        if d.is_dir() and d.name.lower() in wanted:
            return d.name
    return name


def _implementation_doc(ds_doc: dict, block: dict, name: str, impl: dict, deps: Any, rel_bench: str) -> dict:
    """One software's metadata file: its platform fields and dependencies."""
    label = text_of(impl.get("software_name")) or name
    title = text_of(block.get("benchmark", {}).get("title"))
    part = {k: v for k, v in block.items() if k not in ("benchmark", "implementations", "runFields")}
    part["scope"] = "implementation"
    part["implementations"] = {name: impl}
    root = {"@id": "./", "@type": "schema:Dataset", "name": f"{title} -- {label}".strip(" -"),
            "schema:isPartOf": {"@id": rel_bench}}
    if deps:
        root["schema:softwareRequirements"] = deps
    doc = {"@context": json.loads(json.dumps(ds_doc.get("@context") or {})), "@graph": [root]}
    platform.embed(doc, part)
    return doc


# ---------------------------------------------------------------------------
# the plan


def _descriptions_in(folder: Path) -> list[Path]:
    """The benchmark descriptions in a version folder (JSON-LD with an m4i:Benchmark)."""
    out = []
    for p in sorted(folder.glob("*.json*")):
        try:
            doc = _json(p)
            _benchmark_node(doc)
        except (SystemExit, json.JSONDecodeError, UnicodeDecodeError, AttributeError, TypeError):
            continue
        out.append(p)
    return out


def _reference_in_repo(output_dir: Path, bench_path: Path, repo: Path) -> tuple[str | None, Path | None]:
    """With a reference (benchmantic mapped the software onto an existing
    description): that description's path in the repository, and the
    mapping file. (None, None) when benchmantic described the benchmark itself."""
    mapping = output_dir / bench_path.name.replace("_benchmark.jsonld", "_mapping.json")
    if not mapping.exists():
        return None, None
    ref = ((_json(mapping).get("reference") or {}).get("file") or "").replace("\\", "/")
    if not ref:
        return None, mapping
    parts = Path(ref).parts
    for i in range(len(parts)):  # .../rotating-cylinders/benchmark/1.0.0/x.json -> benchmark/1.0.0/x.json
        if parts[i] == "benchmark" and (repo / Path(*parts[i:])).is_file():
            return Path(*parts[i:]).as_posix(), mapping
    hits = sorted(repo.glob(f"benchmark/*/{Path(ref).name}"))
    return (hits[0].relative_to(repo).as_posix() if hits else None), mapping


def choose_version(requested: str | None, own: str, repo: Path, new_description: Path) -> tuple[str, str, list[str]]:
    """The benchmark version to write, why, and differences (empty: same benchmark).

    A benchmark version names the benchmark's definition -- configurations,
    parameter names, units, values. New metadata, CI or images are repository
    releases (CHANGELOG), not a new benchmark version. So without --version
    this is the existing version with the same definition (the oldest, if
    several), and with none matching it stops: then a new version is needed."""
    existing = sorted((p for p in (repo / "benchmark").glob("*") if p.is_dir() and p.name[:1].isdigit()),
                      key=lambda p: _version_key(p.name))
    differences: dict[str, list[str]] = {}
    for folder in existing:
        for desc in _descriptions_in(folder):
            try:
                diffs = compare(desc, new_description)
            except Exception as exc:  # noqa: BLE001
                diffs = [f"could not compare: {exc}"]
            if not diffs:
                if requested and requested != folder.name:
                    return requested, (f"given with --version, although benchmark/{folder.name}/ has the same "
                                       "definition"), []
                return folder.name, f"same definition as {desc.relative_to(repo).as_posix()}", []
            differences[desc.relative_to(repo).as_posix()] = diffs
    if requested:
        return requested, "given with --version: a new benchmark version", []
    if not existing:
        return own, "the first version in the repository", []
    lines = []
    for ref, diffs in differences.items():
        lines.append(f"  {ref}:")
        lines += [f"    - {d}" for d in diffs[:8]]
    raise SystemExit("The new description defines a different benchmark from every version in the repository:\n"
                     + "\n".join(lines) + "\nIf that is intended, it is a new benchmark version: pass --version "
                     "(e.g. the next minor version). If not, fix the description (or the review) first.")


def merge_platform(new_block: dict, old_block: dict | None) -> dict:
    """The new platform metadata, keeping from the repository's copy the
    other software's entries and fields filled in there but empty here."""
    if not old_block:
        return new_block
    merged = json.loads(json.dumps(new_block))
    for key, value in (old_block.get("benchmark") or {}).items():
        if key.startswith("_"):
            continue
        if platform.is_placeholder(merged["benchmark"].get(key)) and not platform.is_placeholder(value):
            merged["benchmark"][key] = value
    impls = dict(old_block.get("implementations") or {})
    impls.update(merged.get("implementations") or {})
    merged["implementations"] = dict(sorted(impls.items()))
    return merged


def _norm_text(value: Any) -> str:
    """Text as compared: dashes, case and spacing do not count."""
    t = re.sub(r"[\u2010-\u2015\u2212]", "-", str(value))
    return " ".join(t.casefold().split())


def _same(a: Any, b: Any) -> bool:
    """The same value, apart from wording that does not change it: order of a
    list of names, dashes, case and spacing."""
    if isinstance(a, list) and isinstance(b, list) and all(not isinstance(x, (dict, list)) for x in a + b):
        return sorted(map(_norm_text, a)) == sorted(map(_norm_text, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        canon = lambda v: _norm_text(json.dumps(v, sort_keys=True, ensure_ascii=False))
        return canon(a) == canon(b)
    return _norm_text(a) == _norm_text(b)


def general_conflicts(existing: dict, new: dict) -> tuple[list[str], list[str]]:
    """Benchmark fields of an existing general file against a new run's:
    (empty there and filled here, filled in both but different)."""
    fills, conflicts = [], []
    old_b, new_b = existing.get("benchmark") or {}, new.get("benchmark") or {}
    known = {spec["key"] for spec in platform.load_schema()["layers"]["benchmark"]}
    for key, value in new_b.items():
        if key not in known:  # e.g. authors, license from an older run: per software now
            continue
        if key.startswith("_") or key == "version" or platform.is_placeholder(value) or value in (None, "", []):
            continue
        before = old_b.get(key)
        if before is None or platform.is_placeholder(before) or before in ("", []):
            fills.append(key)
        elif not _same(before, value):
            conflicts.append(key)
    return fills, conflicts


def _own_value(text: str, like: Any) -> Any:
    """What a person typed, in the shape of the field: a list from commas,
    a table or object from JSON, else the text."""
    text = text.strip()
    if isinstance(like, list) and all(not isinstance(x, (dict, list)) for x in like):
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(like, (dict, list)):
        return json.loads(text)
    return text


def run_provider(output_dir: Path) -> tuple[str | None, str | None]:
    """The LLM (and model) the outputs were made with, from the run's record."""
    record = output_dir / ".benchmantic_run.json"
    if not record.is_file():
        return None, None
    data = _json(record)
    argv = [str(a) for a in data.get("argv") or []]

    def option(*names: str) -> str | None:
        for i, a in enumerate(argv):
            for n in names:
                if a == n and i + 1 < len(argv):
                    return argv[i + 1]
                if a.startswith(n + "="):
                    return a.split("=", 1)[1]
        return None

    config: dict = {}
    if option("--config"):
        path = Path(data.get("cwd") or ".") / option("--config")
        if path.is_file():
            import yaml
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            config = loaded if isinstance(loaded, dict) else {}
    return (option("--provider", "--llm-provider") or config.get("llm_provider"),
            option("--model", "--llm-model") or config.get("llm_model"))


def meaning_comparer(provider: str | None, model: str | None) -> Any:
    """compare({field: (existing, new)}) by meaning with this LLM; None if there is none to ask."""
    from ai import inference, meaning
    if not provider:
        return None
    provider = inference.provider_name(provider)
    if inference.PROVIDER_CONFIG[provider]["api_key_env"] and not inference.api_key(provider):
        return None

    def compare(pairs: dict[str, tuple[Any, Any]]) -> dict[str, dict[str, Any]]:
        print(f"Comparing {len(pairs)} general field(s) with the repository's by meaning ({provider}) ...")
        return meaning.compare(pairs, provider=provider, model=model)
    return compare


def ask_on_conflict(key: str, existing: Any, new: Any) -> Any:
    """Ask in the terminal which value of a benchmark field to keep, or let
    the person write one. Returns "existing", "new" or ("own", value)."""
    show = lambda v: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v))[:300]
    print(f"\nThe general metadata already has a different value for benchmark.{key}:")
    print(f"  [e] existing: {show(existing)}")
    print(f"  [n] new:      {show(new)}")
    print("  [w] write your own")
    while True:
        answer = input("Keep which? [e/n/w] (e): ").strip().lower() or "e"
        if answer == "e":
            return "existing"
        if answer == "n":
            return "new"
        if answer == "w":
            how = ("names separated by commas" if isinstance(existing, list)
                   and all(not isinstance(x, (dict, list)) for x in existing)
                   else "JSON" if isinstance(existing, (dict, list)) else "text")
            typed = input(f"benchmark.{key} ({how}): ")
            try:
                value = _own_value(typed, existing)
            except json.JSONDecodeError as exc:
                print(f"  Not valid JSON ({exc.msg}); try again.")
                continue
            if value in ("", []):
                print("  Empty; try again.")
                continue
            return ("own", value)


GEOMETRY_GROUP = ("geometry_figure", "geometry_image_source", "geometry_image_credit", "geometry_image",
                  "geometry_image_page", "geometry_image_author", "geometry_image_license",
                  "geometry_image_license_url", "wikipedia_article", "geometry_drawing")


def gb_old_source(block: dict) -> str:
    return str((block.get("benchmark") or {}).get("geometry_image_source") or "")


def _update_general(existing: tuple[str, dict, dict], new_block: dict, files: dict[str, str], plan: "Plan",
                    on_conflict: Any, by_meaning: Any = None) -> tuple[str, dict, dict]:
    """Keep the repository's general metadata. Add this software's file to
    implementationFiles, fill fields empty there, and for fields that differ
    keep the existing value unless on_conflict(key, existing, new) says new.
    With `by_meaning`, a field whose existing text already says it is no difference."""
    rel, doc, block = existing
    general = json.loads(json.dumps(block))
    gb = general.setdefault("benchmark", {})
    nb = new_block.get("benchmark") or {}
    fills, conflicts = general_conflicts(general, new_block)
    changed = False
    # the geometry picture goes as a whole, by the rank of its source: a better one
    # replaces the repository's, a worse one never does (never a person's own)
    from metadata import lookup
    old_rank, new_rank = lookup.picture_rank(gb), lookup.picture_rank(nb)
    group = [k for k in GEOMETRY_GROUP if k in nb or k in gb]
    redrawn = (new_rank == old_rank < float("inf") and gb.get("geometry_image_source") == "drawing"
               and nb.get("geometry_image_source") == "drawing" and nb.get("geometry_figure")
               and nb.get("geometry_drawing") != gb.get("geometry_drawing")
               and "geometry_drawing" not in (gb.get("_reviewed") or []))
    if (new_rank < old_rank or redrawn) and nb.get("geometry_figure"):
        caption_looked_up = "geometry_caption" in (nb.get("_lookup") or {})
        for key in group + (["geometry_caption"] if caption_looked_up else []):
            if key in nb:
                gb[key] = nb[key]
            for meta in ("_ai", "_lookup"):
                if key in (nb.get(meta) or {}):
                    gb.setdefault(meta, {})[key] = nb[meta][key]
                elif key in (gb.get(meta) or {}):
                    gb[meta].pop(key)
            if key in (gb.get("_reviewed") or []) and key not in (nb.get("_reviewed") or []):
                gb["_reviewed"].remove(key)
        changed = True
        if redrawn:
            plan.notes.append("General metadata: geometry drawing updated -- this run drew it anew from the metadata")
        elif old_rank < float("inf"):
            plan.notes.append("General metadata: geometry picture replaced -- this run's comes from the "
                              f"{lookup.SOURCE_NAMES.get(str(nb.get('geometry_image_source')), 'lookup')}, "
                              f"which ranks above the {lookup.SOURCE_NAMES.get(str(gb_old_source(block)), 'earlier source')}")
        else:
            plan.notes.append("General metadata: geometry picture added")
        skip = set(group) | ({"geometry_caption"} if caption_looked_up else set())
    elif lookup.picture_rejected(gb) and new_rank == float("inf"):
        lookup.clear_picture(gb)  # e.g. a 3D Wikipedia picture for a 2D problem, and nothing better
        changed = True
        plan.notes.append(f"General metadata: geometry picture removed -- {lookup.picture_rejected(nb) or 'not fit for this benchmark'}; "
                          "remove its file and .license from benchmark/<version>/ (git rm)")
        skip = set(group)
    else:
        skip = set(group) if old_rank < float("inf") else set()
        if skip and new_rank > old_rank and nb.get("geometry_figure") and new_rank < float("inf"):
            plan.notes.append("General metadata: kept the repository's geometry picture (from a better or the "
                              "same source)")
    fills = [k for k in fills if k not in skip]
    conflicts = [k for k in conflicts if k not in skip]
    # fields that no longer belong to the benchmark (e.g. authors and license: per software now)
    known = {spec["key"] for spec in platform.load_schema()["layers"]["benchmark"]}
    stale = [k for k in gb if not k.startswith("_") and k not in known]
    for key in stale:
        del gb[key]
        changed = True
    if stale:
        plan.notes.append("General metadata: removed " + ", ".join(stale)
                          + " (they belong to each software's file now)")
    for key in fills:
        gb[key] = nb[key]
        for meta in ("_ai", "_lookup"):
            if key in (nb.get(meta) or {}):
                gb.setdefault(meta, {})[key] = nb[meta][key]
        changed = True
    if fills:
        plan.notes.append("General metadata: filled from this run (empty before): " + ", ".join(fills))
    verdicts: dict[str, dict] = {}
    if by_meaning and conflicts:
        try:
            verdicts = by_meaning({k: (gb[k], nb[k]) for k in conflicts})
        except (Exception, SystemExit) as exc:  # the files matter more than this check
            plan.warnings.append(f"General metadata: compared as text only, the LLM could not be asked ({exc})")
    same = [k for k in conflicts if (verdicts.get(k) or {}).get("same")]
    if same:
        plan.notes.append("General metadata: the existing text already says what this run proposed: " + ", ".join(same))
    for key in conflicts:
        if (verdicts.get(key) or {}).get("software_specific"):
            plan.notes.append(f"About this software only, so not for benchmark.{key}: "
                              f"\"{verdicts[key]['software_specific']}\" -- check that its own metadata says it")
    conflicts = [k for k in conflicts if k not in same]
    kept = []
    for key in conflicts:
        if on_conflict is ask_on_conflict and (verdicts.get(key) or {}).get("difference"):
            print(f"\n{key}: {verdicts[key]['difference']}")
        choice = on_conflict(key, gb[key], nb[key]) if on_conflict else "existing"
        if choice == "new":
            gb[key] = nb[key]
            for meta in ("_ai", "_lookup"):
                if key in (nb.get(meta) or {}):
                    gb.setdefault(meta, {})[key] = nb[meta][key]
            changed = True
            plan.notes.append(f"General metadata: benchmark.{key} replaced by this run's value")
        elif isinstance(choice, tuple) and choice[0] == "own":
            gb[key] = choice[1]
            (gb.get("_ai") or {}).pop(key, None)  # written by a person
            (gb.get("_lookup") or {}).pop(key, None)
            gb.setdefault("_reviewed", [])
            if key not in gb["_reviewed"]:
                gb["_reviewed"].append(key)
            changed = True
            plan.notes.append(f"General metadata: benchmark.{key} set to the value you wrote")
        else:
            kept.append(key)
    if kept:
        why = lambda k: f" ({verdicts[k]['difference']})" if (verdicts.get(k) or {}).get("difference") else ""
        plan.warnings.append("General metadata: kept the existing value of " + ", ".join(f"benchmark.{k}{why(k)}" for k in kept)
                             + "; this run proposed another (--on-conflict ask to choose)")
    if (general.get("implementationFiles") or {}) != files:
        general["implementationFiles"] = dict(files)
        changed = True
    plan.general_changed = changed
    platform.embed(doc, general)
    return rel, doc, general


def reuse_covers(repo: Path, rel: str) -> bool | None:
    toml = repo / "REUSE.toml"
    if not toml.exists():
        return None
    patterns = re.findall(r'^\s*path\s*=\s*"([^"]+)"', toml.read_text(encoding="utf-8"), re.M)
    for pat in patterns:
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat.replace("**/", "")) \
                or fnmatch.fnmatch(rel, pat.replace("**/", "*/")):
            return True
    return False


def prepare(output_dir: Path, repo: Path, *, version: str | None = None, out: Path | None = None,
            on_conflict: Any = None, by_meaning: Any = None,
            software: str | None = None) -> Plan:
    output_dir, repo = output_dir.resolve(), repo.resolve()
    if not (repo / ".git").exists() and not (repo / "benchmark").exists():
        raise SystemExit(f"Error: {repo} does not look like a benchmark repository (no benchmark/ folder).")
    bench_path, dataset_path = _find_outputs(output_dir)
    bench_doc = _json(bench_path)
    bnode = _benchmark_node(bench_doc)
    own_version = str(bnode.get("schema:version") or "1.0.0")
    reference, mapping_path = _reference_in_repo(output_dir, bench_path, repo)
    if reference:
        # mapped onto the existing description: it stays the benchmark's description,
        # and its version folder stays the version
        ref_version = Path(reference).parent.name
        if version and version != ref_version:
            raise SystemExit(f"Error: this software was mapped onto the existing description {reference} "
                             f"(version {ref_version}); a version changes only with the description.")
        version, why_version = ref_version, f"the software is mapped onto the existing description {reference}"
    else:
        version, why_version, _ = choose_version(version, own_version, repo, bench_path)
    out = (out or output_dir / "for-repository").resolve()
    if out.exists():
        import shutil
        shutil.rmtree(out)
    plan = Plan(out=out, version=version,
                commit=(f"Platform metadata and input mapping from benchmantic (benchmark {version})" if reference
                        else f"Benchmark {version} from benchmantic"))
    plan.checks.append(f"Benchmark version {version}: {why_version}.")
    # copies of this same benchmark under another version (written by mistake): remove
    for folder in sorted((repo / "benchmark").glob("*")):
        if not folder.is_dir() or folder.name == version:
            continue
        for desc in _descriptions_in(folder):
            if desc.name.endswith("_benchmark.jsonld"):
                try:
                    same = not compare(desc, bench_path)
                except Exception:  # noqa: BLE001
                    same = False
                if same:
                    rel = desc.relative_to(repo).as_posix()
                    plan.remove.append((rel, f"same benchmark as version {version}"))
                    for end in ("_dataset.jsonld", "_metadata.jsonld"):
                        sibling = desc.with_name(desc.name.replace("_benchmark.jsonld", end))
                        if sibling.exists():
                            plan.remove.append((sibling.relative_to(repo).as_posix(), f"moved to benchmark/{version}/"))

    # 1. the description: the existing one (reference), or benchmantic's, as this version
    if reference:
        rel_bench = reference
        new_description = bench_path  # benchmantic's reading of it: for the comparisons only
    else:
        rel_bench = f"benchmark/{version}/{bench_path.name}"
        bnode["schema:version"] = version
        _write_json(out / rel_bench, bench_doc)
        existed = (repo / rel_bench).exists()
        plan.files.append((rel_bench, "replaces" if existed else "new", f"benchmark description, version {version}"))
        new_description = out / rel_bench

    # 2. the platform metadata: general next to the description, each software's in its folder
    rel_dataset = None
    general: dict | None = None
    files: dict[str, str] = {}
    targets: set[str] = set()
    if dataset_path is not None:
        ds_doc = _json(dataset_path)
        new_block = platform.read_block(ds_doc)
        old = _existing_platform_files(repo)            # [(rel path, doc, block)]
        # an existing general file is kept: only this software's part is added
        existing_general = next(((rel, odoc, ob) for rel, odoc, ob in old
                                 if ob.get("scope") == "benchmark" and rel.startswith("benchmark/")), None)
        block = new_block
        for _, _, ob in old:
            block = merge_platform(block, ob) if block else ob
        stem = _metadata_stem(dataset_path)
        rel_dataset = f"benchmark/{version}/{stem}_metadata.jsonld"
        root = next(n for n in ds_doc["@graph"] if n.get("@id") == "./")
        deps = {}  # software -> its dependencies
        if block is not None:
            mine = next(iter(new_block.get("implementations") or {}), None) if new_block else None
            if mine and root.get("schema:softwareRequirements"):
                deps[mine] = root.pop("schema:softwareRequirements")
            for _, odoc, ob in old:
                oroot = next((n for n in odoc.get("@graph") or [] if n.get("@id") == "./"), {})
                for name in (ob.get("implementations") or {}):
                    if name not in deps and oroot.get("schema:softwareRequirements") and len(ob["implementations"]) == 1:
                        deps[name] = oroot["schema:softwareRequirements"]
            block["benchmark"]["version"] = version
            if existing_general:
                files.update((existing_general[2].get("implementationFiles") or {}))
            for name, impl in (block.get("implementations") or {}).items():
                folder = _software_folder(repo, name, impl)
                rel = files.get(name) if name != mine and files.get(name) else f"{folder}/{stem}_{_slug(name)}_metadata.jsonld"
                files[name] = rel
                if existing_general and name != mine and (repo / rel).exists():
                    targets.add(rel)  # another software's file: left as it is
                    continue
                doc = _implementation_doc(ds_doc, block, name, impl, deps.get(name), rel_bench)
                _write_json(out / rel, doc)
                targets.add(rel)
                label = text_of(impl.get("software_name")) or name
                plan.files.append((rel, "replaces" if (repo / rel).exists() else "new", f"{label} metadata: method, solver, dependencies"))
                if mapping_path is not None and name == mine:
                    mdoc = _json(mapping_path)
                    if isinstance(mdoc.get("reference"), dict) and reference:
                        mdoc["reference"]["file"] = reference  # not the path on this computer
                    rel_map = f"{folder}/{mapping_path.name}"
                    _write_json(out / rel_map, mdoc)
                    targets.add(rel_map)
                    plan.files.append((rel_map, "replaces" if (repo / rel_map).exists() else "new",
                                       f"how {label}'s inputs follow from the benchmark's parameters"))
            if existing_general:
                rel_dataset, ds_doc, general = _update_general(existing_general, new_block, files, plan,
                                                               on_conflict, by_meaning)
            else:
                general = {k: v for k, v in block.items() if k != "implementations"}
                general["scope"] = "benchmark"
                general["implementationFiles"] = files
                if isinstance(general.get("isBasedOn"), dict):
                    general["isBasedOn"]["benchmark"] = Path(rel_bench).name
                root["schema:isPartOf"] = {"@id": Path(rel_bench).name}
                platform.embed(ds_doc, general)
        targets.add(rel_dataset)
        if not existing_general or plan.general_changed:
            _write_json(out / rel_dataset, ds_doc)
            plan.files.insert(1, (rel_dataset, "replaces" if (repo / rel_dataset).exists() else "new",
                                  "general metadata: benchmark fields, authors, license"
                                  + ("; only what changed, see below" if existing_general else "")))
        for rel, _, _ in old:
            if rel not in targets:
                plan.remove.append((rel, "now split into the files above"))

    # 3. files naming the description CI uses now
    current: set[str] = set()
    for p, txt in _text_files(repo):
        for ref in DESCRIPTION_REF.findall(txt):
            if ref != rel_bench and (repo / ref).is_file() and "/" in ref and _is_description(repo / ref):
                current.add(ref)
    if reference:
        # the repository may have several descriptions of a version (minimal, full): only
        # mistaken copies, which are removed above, are replaced
        current &= {rel for rel, _ in plan.remove}
    if not current and not reference:
        plan.warnings.append("No file in the repository names a description under benchmark/ -- point your CI "
                             f"at {rel_bench} yourself.")
    for p, txt in _text_files(repo):
        rel = p.relative_to(repo).as_posix()
        if rel.startswith("benchmark/"):
            continue
        new_txt, lines = txt, []
        for ref in current:
            if ref in new_txt:
                for i, line in enumerate(txt.splitlines(), 1):
                    if ref in line:
                        lines.append((i, line.strip(), line.replace(ref, rel_bench).strip()))
                new_txt = new_txt.replace(ref, rel_bench)
        if new_txt != txt:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_text(new_txt, encoding="utf-8")
            plan.changes[rel] = sorted(lines)
            plan.files.append((rel, "replaces", f"reads {rel_bench} again" if reference else f"reads the {version} description"))

    # mentions of an old version folder without a file name: for a person to read
    old_dirs = {"/".join(r.split("/")[:2]) + "/" for r in current}
    for p, txt in _text_files(repo):
        rel = p.relative_to(repo).as_posix()
        if rel.startswith("benchmark/"):
            continue
        for i, line in enumerate(txt.splitlines(), 1):
            for d in old_dirs:
                if d in line and not any(r in line for r in current):
                    plan.mentions.append((rel, i, line.strip()))

    # 4. are the configurations the same?
    for ref in sorted(current):
        try:
            diffs = compare(repo / ref, new_description)
        except Exception as exc:  # noqa: BLE001
            plan.warnings.append(f"Could not compare with {ref}: {exc}")
            continue
        if diffs:
            plan.warnings.append(f"The new description differs from {ref} in what the run scripts read -- check "
                                 "the Snakefiles / run scripts before you switch:\n" + "\n".join(f"  - {d}" for d in diffs))
        else:
            n = len(configurations(new_description))
            plan.checks.append(f"Same {n} configurations, parameters and units as {ref}: "
                               "Snakefiles and run scripts need no change.")

    # 5. the geometry picture next to the general metadata, and every run profile
    #    listing what goes into the result's RO-Crate
    picture = None
    if general is not None and dataset_path is not None:
        picture = _copy_geometry(general, dataset_path, repo, version, plan)
    if rel_dataset:
        _update_profiles(repo, rel_dataset, picture, files, plan)

    # 6. licensing
    for rel in [rel_bench] + sorted(targets):
        covered = reuse_covers(repo, rel)
        if covered is False:
            toml = (repo / "REUSE.toml").read_text(encoding="utf-8")
            toml += ('\n[[annotations]]\npath = "**/*.jsonld"\nprecedence = "closest"\n'
                     'SPDX-FileCopyrightText = "2026 The benchmark authors"\nSPDX-License-Identifier = "CC0-1.0"\n')
            (out / "REUSE.toml").write_text(toml, encoding="utf-8")
            plan.files.append(("REUSE.toml", "replaces", "licenses the .jsonld files (CC0-1.0)"))
            break

    write_copy_md(plan, repo, software)
    return plan


# ---------------------------------------------------------------------------
# the geometry picture and the run profiles

_SPDX = ((r"cc\s*by-sa\s*([\d.]+)", "CC-BY-SA-{}"), (r"cc\s*by\s*([\d.]+)", "CC-BY-{}"),
         (r"cc0|cc-zero|zero", "CC0-1.0"), (r"public domain|^pd", "LicenseRef-PublicDomain"))


def spdx_of(license: str) -> str | None:
    """The SPDX identifier of a license as Wikimedia Commons or Unpaywall name it."""
    text = (license or "").strip()
    if re.fullmatch(r"[A-Za-z0-9.+-]+", text) and "-" in text and not text.lower().startswith(("cc ", "pd")):
        return text  # already an identifier, e.g. the repository's MIT / CC-BY-4.0
    for pattern, spdx in _SPDX:
        m = re.search(pattern, text, re.I)
        if m:
            version = m.group(1) if m.groups() else ""
            v = version if "." in version else (version + ".0" if version else "")
            return spdx.format(v) if "{}" in spdx else spdx
    return None


def _copy_geometry(general: dict, dataset_path: Path, repo: Path, version: str, plan: "Plan") -> str | None:
    """Copy the picture the general metadata names (geometry_figure) from
    benchmantic's output into benchmark/<version>/, with a REUSE .license
    file; returns its path in the repository, or None."""
    b = general.get("benchmark") or {}
    name = b.get("geometry_figure")
    if not name or platform.is_placeholder(name) or "/" in str(name):
        return None
    rel = f"benchmark/{version}/{name}"
    source = dataset_path.parent / str(name)
    if not source.is_file():
        return rel if (repo / rel).is_file() else None
    target = plan.out / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    if (repo / rel).is_file() and (repo / rel).read_bytes() == data:
        return rel
    target.write_bytes(data)
    where = {"repository": "the benchmark repository's docs", "paper": "the cited paper",
             "drawing": "a drawing made from the metadata", "wikimedia": "Wikimedia Commons"}.get(str(b.get("geometry_image_source")), "")
    plan.files.append((rel, "replaces" if (repo / rel).exists() else "new",
                       "geometry picture for the platform" + (f", from {where}" if where else "")))
    for old in (repo / "benchmark" / version).glob(f"{Path(str(name)).stem}.*"):
        if old.name != Path(str(name)).name and old.suffix.lower() in (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp"):
            plan.remove.append((old.relative_to(repo).as_posix(), "replaced by the new geometry picture"))
    if (repo / "REUSE.toml").exists() or (repo / "LICENSES").is_dir():
        license = b.get("geometry_image_license")
        spdx = spdx_of(license) if license and not platform.is_placeholder(license) else None
        holder = b.get("geometry_image_author")
        holder = holder if holder and not platform.is_placeholder(holder) else "The benchmark authors"
        old_sidecar = repo / (rel + ".license")
        if spdx and old_sidecar.is_file():
            # REUSE-IgnoreStart
            m = re.search(r"SPDX-License-Identifier:\s*(\S+)", old_sidecar.read_text(encoding="utf-8"))
            # REUSE-IgnoreEnd
            if m and m.group(1) != spdx:
                plan.notes.append(f"REUSE: the old picture's license {m.group(1)} may be unused now -- if `reuse lint` "
                                  f"says so, remove LICENSES/{m.group(1)}.txt (git rm)")
        if spdx:
            (plan.out / (rel + ".license")).write_text(
                f"SPDX-FileCopyrightText: {holder}\n\nSPDX-License-Identifier: {spdx}\n", encoding="utf-8")
            plan.files.append((rel + ".license", "replaces" if (repo / (rel + ".license")).exists() else "new",
                               f"the picture's license for REUSE ({spdx})"))
            if not (repo / "LICENSES" / f"{spdx}.txt").exists():
                plan.notes.append(f"REUSE: the repository has no LICENSES/{spdx}.txt yet -- run "
                                  f"`reuse download {spdx}` in the repository before committing"
                                  + (" (and write a short LICENSES/LicenseRef-PublicDomain.txt)"
                                     if spdx.startswith("LicenseRef") else ""))
        else:
            plan.warnings.append(f"{rel}: its license ({license or 'unknown'}) could not be turned into an SPDX "
                                 "identifier; add a .license file for REUSE by hand")
    return rel


def _with_entries(text: str, entries: list[str]) -> str:
    """The profile with `entries` added to its metadata-files list."""
    missing = [e for e in entries if not re.search(r"^\s*-\s*['\"]?" + re.escape(e) + r"['\"]?\s*$", text, re.M)]
    if not missing:
        return text
    lines = text.splitlines()
    key = next((i for i, line in enumerate(lines) if re.match(r"^metadata-files:\s*(\[\s*\])?\s*(#.*)?$", line)), None)
    if key is None:
        tail = "" if text.endswith("\n") or not text else "\n"
        return text + tail + "metadata-files:\n" + "".join(f"  - {e}\n" for e in missing)
    lines[key] = "metadata-files:"
    end, indent = key + 1, "  "
    while end < len(lines) and (re.match(r"^\s+-\s", lines[end]) or not lines[end].strip()):
        if lines[end].strip():
            indent = lines[end][: len(lines[end]) - len(lines[end].lstrip())]
        end += 1
    while end > key + 1 and not lines[end - 1].strip():
        end -= 1
    lines[end:end] = [f"{indent}- {e}" for e in missing]
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _update_profiles(repo: Path, rel_general: str, picture: str | None, files: dict[str, str], plan: "Plan") -> None:
    """Each run profile (provenance/profiles/main-rocrate-<software>.yml) lists
    the general metadata, the geometry picture and its software's file under
    metadata-files, so they go into the result's RO-Crate."""
    import os
    profiles = sorted((repo / "provenance" / "profiles").glob("main-rocrate-*.yml"))
    for profile in profiles:
        rel = profile.relative_to(repo).as_posix()
        software = profile.stem.removeprefix("main-rocrate-")
        wanted = [rel_general] + ([picture] if picture else [])
        mine = next((r for name, r in files.items() if _slug(name) == software or name == software), None)
        if mine:
            wanted.append(mine)
        entries = [os.path.relpath(repo / w, profile.parent).replace(os.sep, "/") for w in wanted]
        current = (plan.out / rel) if (plan.out / rel).exists() else profile
        text = current.read_text(encoding="utf-8")
        new = _with_entries(text, entries)
        if new == text:
            continue
        (plan.out / rel).parent.mkdir(parents=True, exist_ok=True)
        (plan.out / rel).write_text(new, encoding="utf-8")
        if not any(f[0] == rel for f in plan.files):
            plan.files.append((rel, "replaces", "lists the metadata files and the geometry picture for the RO-Crate"))


# ---------------------------------------------------------------------------
# COPY.md


def write_copy_md(plan: Plan, repo: Path, software: str | None) -> None:
    plan.remove = list(dict((r, w) for r, w in plan.remove).items())  # each file once
    lines = [f"# Copy into {repo.name}", "", "```bash",
             f"cp -R {plan.out}/. {repo}/",
             f"cd {repo} && rm COPY.md"]
    if plan.remove:
        lines.append("git rm " + " ".join(r for r, _ in plan.remove))
    lines += [f'git add -A && git commit -m "{plan.commit}" && git push', "```", "",
              "| File | |", "|---|---|"]
    lines += [f"| `{rel}` | {(why[:1].upper() + why[1:]) if kind == 'replaces' else 'New: ' + why} |" for rel, kind, why in plan.files]
    lines += [f"| `{rel}` | Delete: {why} |" for rel, why in plan.remove]
    if plan.warnings:
        lines += ["", "**Check first:**", ""] + [f"- {w}" for w in plan.warnings]
    if plan.notes:
        lines += [""] + [f"- {n}" for n in plan.notes]
    if plan.mentions:
        lines += ["", "**Edit by hand** (mentions the old version):", ""]
        lines += [f"- `{rel}` line {n}" for rel, n, _ in plan.mentions]
    if plan.checks:
        lines += [""] + [f"✓ {c}" for c in plan.checks]
    lines += ["", "Then run the CI on this branch. RoHub's copy of the benchmark is not updated by this."]
    (plan.out / "COPY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# on a new branch of the repository


def _git(repo: Path, *args: str, check: bool = True) -> str:
    import subprocess
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and done.returncode != 0:
        raise SystemExit(f"Error: git {' '.join(args)} failed:\n{done.stderr.strip() or done.stdout.strip()}")
    return done.stdout.strip()


def _metadata_stem(dataset_path: Path) -> str:
    """rotating_cylinders_dataset.jsonld -> rotating_cylinders"""
    name = dataset_path.name
    for end in ("_dataset.jsonld", ".jsonld", ".json"):
        if name.endswith(end):
            return name[: -len(end)]
    return dataset_path.stem


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "software"


def _branch_name(repo: Path, wanted: str | None, software: str) -> str:
    import datetime
    base = wanted or f"benchmantic/{software}-{datetime.datetime.now():%Y-%m-%d-%H%M}"
    name, n = base, 2
    while _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}", check=False):
        name, n = f"{base}-{n}", n + 1
    return name


def _commit_message(plan: Plan) -> str:
    body = [plan.commit, ""]
    body += [f"- {rel}: {why if kind == 'replaces' else 'new, ' + why}" for rel, kind, why in plan.files]
    body += [f"- {rel}: deleted, {why}" for rel, why in plan.remove]
    if plan.mentions:
        body += ["", "Still to edit by hand (mentions an old benchmark version):"]
        body += [f"- {rel} line {n}" for rel, n, _ in plan.mentions]
    body += [""] + [f"{c}" for c in plan.checks] + ["", "Prepared by benchmantic (prepare_repository.py)."]
    return "\n".join(body)


def prepare_on_branch(output_dir: Path, repo: Path, *, branch: str | None = None, base: str = "main",
                      version: str | None = None, push: bool = False,
                      on_conflict: Any = None, by_meaning: Any = None) -> tuple[Plan, str]:
    """Make a new branch of the repository from `base`, write the changes
    there and commit them. The plan is worked out against `base`, so the
    branch holds exactly what this run of benchmantic needs."""
    repo = repo.resolve()
    if _git(repo, "status", "--porcelain"):
        raise SystemExit(f"Error: {repo} has uncommitted changes -- commit or stash them first "
                         "(benchmantic makes a new branch and must not mix your changes into it).")
    _git(repo, "fetch", "--quiet", "origin", base, check=False)  # newest main if there is a remote
    start = f"origin/{base}" if _git(repo, "rev-parse", "--verify", "--quiet", f"origin/{base}", check=False) else base
    if not _git(repo, "rev-parse", "--verify", "--quiet", start, check=False):
        raise SystemExit(f"Error: no branch {base!r} in {repo} to start from (--base).")
    bench_path, _ = _find_outputs(output_dir.resolve())
    software = output_dir.resolve().name
    name = _branch_name(repo, branch, software)
    previous = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "switch", "--quiet", "-c", name, start)
    try:
        plan = prepare(output_dir, repo, version=version, on_conflict=on_conflict, by_meaning=by_meaning)
        import shutil
        for rel, _, _ in plan.files:
            target = repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(plan.out / rel, target)
        for rel, _ in plan.remove:
            if (repo / rel).exists():
                _git(repo, "rm", "--quiet", rel)
        # only benchmantic's files: other untracked files in the clone (for
        # example ones another branch's .gitignore hid) must not be committed
        if plan.files:
            _git(repo, "add", "--", *[rel for rel, _, _ in plan.files])
        if not _git(repo, "diff", "--cached", "--name-only"):
            _git(repo, "switch", "--quiet", previous)
            _git(repo, "branch", "-D", name)
            raise SystemExit(f"Nothing to change: {start} already has everything this run needs.")
        _git(repo, "commit", "--quiet", "-m", _commit_message(plan))
    except BaseException:
        if _git(repo, "rev-parse", "--abbrev-ref", "HEAD", check=False) == name:
            _git(repo, "reset", "--quiet", "--hard", check=False)
            _git(repo, "switch", "--quiet", previous, check=False)
            _git(repo, "branch", "-D", name, check=False)
        raise
    if push:
        _git(repo, "push", "--quiet", "-u", "origin", name)
    return plan, name


def _triggers(doc: dict) -> dict:
    on = doc.get("on", doc.get(True))  # YAML reads a bare `on:` as True
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return {t: None for t in on}
    return on or {}


def _matches(branch: str, spec: Any) -> bool:
    """Does a push/pull_request filter let `branch` through?"""
    spec = spec or {}
    if "branches" in spec:
        return any(fnmatch.fnmatch(branch, pat) for pat in spec["branches"] or [])
    if "branches-ignore" in spec:
        return not any(fnmatch.fnmatch(branch, pat) for pat in spec["branches-ignore"] or [])
    return "tags" not in spec or "branches" in spec


def ci_on_branch(repo: Path, branch: str, base: str = "main") -> list[tuple[str, str]]:
    """How each workflow of the repository runs for a branch: on push, on a
    pull request into `base`, by hand (Actions > Run workflow), or not."""
    import yaml
    out = []
    for f in sorted((repo / ".github" / "workflows").glob("*.y*ml")):
        try:
            on = _triggers(yaml.safe_load(f.read_text(encoding="utf-8")) or {})
        except Exception:
            continue
        ways = []
        if "push" in on and _matches(branch, on["push"]):
            ways.append("on push")
        if "pull_request" in on and _matches(base, on["pull_request"]):
            ways.append(f"on a pull request into {base}")
        if "workflow_dispatch" in on:
            ways.append("by hand (Actions > Run workflow, pick the branch)")
        if not ways:
            ways.append("only called by other workflows" if "workflow_call" in on else "not for this branch")
        out.append((f.name, ", ".join(ways)))
    return out


def pull_request_base(repo: Path, base: str, default: str = "main") -> str:
    """The branch a pull request goes into: --base, or main when --base is only
    on this computer (the branch of the software prepared before this one)."""
    on_github = _git(repo, "ls-remote", "--heads", "origin", f"refs/heads/{base}", check=False)
    return base if on_github else default


def pull_request_text(repo: Path, into: str, name: str) -> tuple[str, str]:
    """Title and text of the pull request, from every commit it brings (one per software)."""
    start = f"origin/{into}" if _git(repo, "rev-parse", "--verify", "--quiet", f"origin/{into}", check=False) else into
    commits = _git(repo, "rev-list", "--reverse", f"{start}..{name}").split()
    bodies = [_git(repo, "log", "-1", "--format=%b", c).strip() for c in commits]
    return _git(repo, "log", "-1", "--format=%s", name), "\n\n---\n\n".join(b for b in bodies if b)


def _compare_url(repo: Path, base: str, name: str) -> str | None:
    url = _git(repo, "remote", "get-url", "origin", check=False)
    m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", url or "")
    return f"https://github.com/{m.group(1)}/compare/{base}...{name}?expand=1" if m else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dir", type=Path, help="benchmantic's output folder, e.g. outputs/dumux")
    ap.add_argument("--repository", required=True, help="The benchmark repository: a local clone, or its URL "
                    "(cloned into the current folder; a clone already there is used as it is).")
    ap.add_argument("--version", default=None, help="Only for a new benchmark version (a changed definition). "
                    "Default: the existing version with the same definition.")
    ap.add_argument("--output", type=Path, default=None, help="Default: <output_dir>/for-repository")
    ap.add_argument("--branch", nargs="?", const="", default=None, metavar="NAME",
                    help="Make a new branch of the repository (from --base) and commit the changes there. "
                         "Default name: benchmantic/<software>-<date>-<time>, e.g. benchmantic/dumux-2026-12-10-1330.")
    ap.add_argument("--base", default="main", help="The branch to start from (default: main).")
    ap.add_argument("--push", action="store_true", help="With --branch: also push the new branch to origin.")
    ap.add_argument("--pr", action="store_true", help="With --branch: push and open a draft pull request into "
                    "--base, or into main if --base is only on this computer (needs the gh command), so the workflows that run on pull requests run.")
    ap.add_argument("--on-conflict", choices=["existing", "ask", "new"], default="existing",
                    help="When the repository already has general metadata and this run proposes a different value "
                         "for a benchmark field: keep the existing one (default: it describes the benchmark, not "
                         "one software), ask, or take the new one. Fields empty there are filled either way.")
    ap.add_argument("--compare", choices=["meaning", "text"], default="meaning",
                    help="How the values are compared: by meaning, with the LLM of the run (default; as text if "
                         "there is none), or only as text.")
    ap.add_argument("--provider", default=None, help="The LLM for --compare meaning (default: the run's).")
    args = ap.parse_args(argv)
    args.repository = _local_repository(args.repository)
    if args.on_conflict == "ask":
        on_conflict = ask_on_conflict if sys.stdin.isatty() else None
    else:
        on_conflict = (lambda key, existing, new: args.on_conflict)
    provider, model = (args.provider, None) if args.provider else run_provider(args.output_dir)
    by_meaning = meaning_comparer(provider, model) if args.compare == "meaning" else None
    if args.branch is not None:
        plan, name = prepare_on_branch(args.output_dir, args.repository, branch=args.branch or None,
                                       base=args.base, version=args.version, push=args.push or args.pr,
                                       on_conflict=on_conflict, by_meaning=by_meaning)
        repo = args.repository.resolve()
        print(f"Made branch {name} in {repo} (from {args.base}) and committed:")
        for rel, kind, _ in plan.files:
            print(f"  {kind:8} {rel}")
        for rel, _ in plan.remove:
            print(f"  deleted  {rel}")
        for rel, n, _ in plan.mentions:
            print(f"  ⚠ edit by hand: {rel} line {n} (mentions an old benchmark version)")
        for w in plan.warnings:
            print(f"  ⚠ {w}")
        for n in plan.notes:
            print(f"  {n}")
        for c in plan.checks:
            print(f"  ok: {c}")
        into = pull_request_base(repo, args.base)
        ci = ci_on_branch(repo, name, into)
        if ci:
            print(f"\nHow the CI runs for {name}:")
            for wf, how in ci:
                print(f"  {wf}: {how}")
        print(f"\nLook at it:  git -C {repo} show --stat")
        pr_url = None
        if args.pr:
            import subprocess
            title, text = pull_request_text(repo, into, name)
            try:
                r = subprocess.run(["gh", "pr", "create", "--draft", "--base", into, "--head", name,
                                    "--title", title, "--body", text], cwd=repo, capture_output=True, text=True)
            except FileNotFoundError:
                r = subprocess.CompletedProcess([], 1, "", "the gh command is not installed")
            pr_url = r.stdout.strip() if r.returncode == 0 else None
            if pr_url:
                print(f"Pushed and opened a draft pull request into {into}: {pr_url}")
            else:
                print(f"Pushed, but could not open the pull request ({(r.stderr or 'gh failed').strip()}).")
        elif args.push:
            print("Pushed.")
        else:
            print(f"Then push:   git -C {repo} push -u origin {name}")
        if not pr_url and any("pull request" in how for _, how in ci):
            url = _compare_url(repo, into, name)
            print("Open a (draft) pull request so the pull-request workflows run"
                  + (f": {url}" if url else "."))
        print(f"Back to your branch:  git -C {repo} switch -")
        return
    plan = prepare(args.output_dir, args.repository, version=args.version, out=args.output,
                   on_conflict=on_conflict, by_meaning=by_meaning)
    print(f"Wrote {len(plan.files)} file(s) to {plan.out}; see {plan.out / 'COPY.md'}")
    for rel, kind, _ in plan.files:
        print(f"  {kind:8} {rel}")
    for rel, _ in plan.remove:
        print(f"  remove   {rel}")
    for c in plan.checks:
        print(f"  ok: {c}")
    for w in plan.warnings:
        print(f"  ⚠ {w}")
    for n in plan.notes:
        print(f"  {n}")


if __name__ == "__main__":
    main()
