#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
platform_metadata.py

Adds what the model validation platform (benchmark-dashboard) shows to
<name>_dataset.jsonld, as the property "platformMetadata" of its root entity.
Its fields, and where each comes from, are in metadata/platform_schema.yaml.

    # after workflow.py / describe_benchmark.py (workflow.py --platform does this for you)
    python3 platform_metadata.py generate outputs/dumux/<name>_benchmark.jsonld \\
        --config examples/taylor-couette-flow/benchmantic.yaml

    # keep what was filled in by hand in the copy in the benchmark repository
    python3 platform_metadata.py generate outputs/dumux/<name>_benchmark.jsonld \\
        --config run.yaml --previous benchmark/1.0.0/<name>_dataset.jsonld

    # a second software implementation of the same benchmark: add it to the same dataset file
    python3 platform_metadata.py generate outputs/openfoam/<name>_benchmark.jsonld \\
        --config openfoam.yaml --dataset benchmark/1.0.0/<name>_dataset.jsonld

    # let the LLM propose every ‹placeholder› it can (workflow.py --platform does this too)
    python3 platform_metadata.py ai outputs/dumux/<name>_dataset.jsonld \
        --implementation examples/taylor-couette-flow/container/taylorcouette

    # look up the geometry picture -- the benchmark repository's docs, then the cited
    # paper if openly licensed, then Wikipedia -- and the tags' terms (TIB Terminology
    # Service); workflow.py --platform does this too. The picture is kept next to the
    # dataset file as <name>_geometry.<ext>.
    export UNPAYWALL_EMAIL=you@uni-stuttgart.de   # to look for open copies of the cited paper
    python3 platform_metadata.py lookup outputs/dumux/<name>_dataset.jsonld --repository ../rotating-cylinders
    #   only some sources:           --sources paper,wikimedia        another paper: --doi 10.xxxx/yyy
    #   redraw after editing geometry_drawing in the review:  --sources drawing --refresh
    #   another article or picture:  --wikipedia "Taylor–Couette flow"  --image "File:<name>.svg"
    #   replace earlier lookups:     --refresh      only one part: --no-geometry / --no-tags

    # review everything once, at the end, in the browser (or review.xlsx):
    python3 review_table.py open outputs/dumux

    # the same from a web page: the field list as JSON, and the edited values back
    python3 platform_metadata.py form outputs/dumux/<name>_dataset.jsonld > form.json
    python3 platform_metadata.py apply outputs/dumux/<name>_dataset.jsonld answers.json

    # CI: is it complete, and still up to date with the description?
    python3 platform_metadata.py check benchmark/1.0.0/<name>_dataset.jsonld \\
        --benchmark benchmark/1.0.0/<name>_benchmark.jsonld --strict

Regenerating keeps what a person or the LLM wrote and refreshes what is read
from the description, the dataset file and the run config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from metadata import platform  # noqa: E402


def load_run_config(path: Path | None) -> dict:
    if path is None:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        sys.exit(f"Error: {path} is not a YAML mapping")
    return data


def read_block(path: Path | None) -> dict[str, Any] | None:
    """The platform metadata in a dataset file, or None (no file, or none in it)."""
    if path is None or not path.exists():
        return None
    return platform.read_block(json.loads(path.read_text(encoding="utf-8")))


def generate(benchmark: Path, *, config: dict, dataset: Path | None = None,
             previous: dict[str, Any] | Path | None = None, mapping: Path | None = None,
             software_name: str | None = None, schema_path: Path | None = None,
             implementation: Path | None = None, quiet: bool = False) -> Path:
    """Write the platform metadata into the dataset file of `benchmark`.
    `previous`: the block as it was before (or a dataset file holding it),
    when the dataset file itself was just rewritten -- its filled-in fields
    are kept. Default: the block already in the dataset file."""
    schema = platform.load_schema(schema_path)
    dataset = dataset or platform.dataset_path_for(benchmark)
    if not dataset.exists():
        sys.exit(f"Error: {dataset} not found -- generate the dataset file first "
                 "(--outputs standard or dataset), or name it with --dataset.")
    src = platform.sources_from_files(benchmark, dataset_path=dataset, mapping_path=mapping,
                                      config=config, software_dir=software_name, implementation_dir=implementation)
    doc = json.loads(dataset.read_text(encoding="utf-8"))
    existing = read_block(previous) if isinstance(previous, Path) else previous
    if existing is None:
        existing = platform.read_block(doc)
    block, changed = platform.build(src, existing, schema)
    platform.embed(doc, block)
    dataset.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not quiet:
        verb = "Updated" if existing else "Added"
        print(f"{verb} platform metadata in {dataset} (implementation: {src.software_dir})")
        for key in changed:
            print(f"  changed: {key}")
        todo = [m for _, m in platform.check(block, schema) if "not filled in yet" in m]
        pending = sum(1 for layer in [block["benchmark"], *block["implementations"].values()]
                      for k, v in layer.items() if k != "_sources" and platform.is_placeholder(v))
        print(f"  {pending} field(s) still ‹placeholders›; required ones:")
        for m in todo:
            print(f"    - {m}")
    return dataset


#: Files read as the implementation's source code for the LLM.
SOURCE_SUFFIXES = {".cc", ".hh", ".cpp", ".hpp", ".cxx", ".h", ".c", ".py", ".jl", ".m", ".f90", ".f",
                   ".input", ".ini", ".prm", ".json", ".yaml", ".yml", ".toml", ".md", ".txt", ".geo"}
SOURCE_NAMES = {"controlDict", "fvSchemes", "fvSolution", "blockMeshDict", "transportProperties",
                "Dockerfile", "CMakeLists.txt", "Snakefile", "Project.toml"}


def implementation_source_text(directory: Path | None, *, max_chars: int = 60_000, max_depth: int = 3) -> str:
    """The implementation's source files, for the LLM: code, inputs and
    docs, smallest first, until `max_chars`."""
    if directory is None or not Path(directory).is_dir():
        return ""
    root = Path(directory)
    files = [f for f in root.rglob("*")
             if f.is_file() and not any(part.startswith(".") for part in f.relative_to(root).parts)
             and len(f.relative_to(root).parts) <= max_depth
             and (f.suffix.lower() in SOURCE_SUFFIXES or f.name in SOURCE_NAMES)
             and f.stat().st_size < 200_000]
    from metadata.environment import _display, environment_files

    env = environment_files(root)  # first: versions and installation are read from these
    files = env + [f for f in sorted(files, key=lambda f: f.stat().st_size) if f not in env]
    out, used = [], 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        tag = " (environment)" if f in env else ""
        chunk = f"### {_display(f, root)}{tag}\n{text}\n"
        if used + len(chunk) > max_chars:
            continue
        out.append(chunk)
        used += len(chunk)
    return "\n".join(out)


def fill_with_ai(dataset: Path, *, implementation: Path | None = None, source_code: Path | None = None, provider: str | None = None,
                 model: str | None = None, software_name: str | None = None,
                 schema_path: Path | None = None, verbose: bool = False, debug: bool = False,
                 allow_model_fallback: bool = True, quiet: bool = False) -> list[str]:
    """Ask the LLM for every placeholder it may fill; write its proposals
    into the dataset file (not yet reviewed). Returns the paths filled."""
    from ai import inference, platform_inference

    schema = platform.load_schema(schema_path)
    doc, block = _load_dataset(dataset)
    targets = platform.ai_targets(block, schema)
    if not targets:
        if not quiet:
            print("The LLM has nothing to fill: no placeholders it may propose.")
        return []
    provider = inference.choose_provider(provider)
    source_text = implementation_source_text(implementation)
    if source_code:  # the simulation's own code first: the request may be cut at the end
        source_text = implementation_source_text(source_code, max_chars=45_000) + "\n" + source_text[:15_000]
    if not quiet:
        print(f"Asking the LLM ({provider}) for {len(targets)} field(s)"
              + (f", with the code in {source_code or implementation}" if source_text else ", from the description only")
              + " ...")
    proposals = platform_inference.propose(
        targets, platform.llm_context(block, software_name), source_text,
        provider=provider, model=model, verbose=verbose, debug=debug,
        allow_model_fallback=allow_model_fallback,
    )
    filled = platform.apply_proposals(block, proposals, schema)
    _save_dataset(dataset, doc, block)
    if not quiet:
        low = [p["path"] for p in proposals if p["path"] in filled and (p.get("confidence") or 0) < 0.7]
        print(f"  proposed {len(filled)} of {len(targets)}; {len(low)} with low confidence; "
              f"{len(targets) - len(filled)} left for you")
    return filled



# --------------------------------------------------------------------------
# the benchmark repository: found next to benchmantic, its general metadata kept


def find_repository(url: str | None, *, near: list[Path] = ()) -> Path | None:
    """The local checkout of the benchmark repository `url` (e.g.
    https://github.com/Simulation-Benchmarks/rotating-cylinders): a git
    checkout with a benchmark/ folder whose origin is that repository, in or
    next to the folders `near` (benchmantic's folder, the working folder, the
    implementation's checkout)."""
    import re
    import subprocess

    m = re.search(r"github\.com[:/]([^/]+)/([^/#?\s]+?)(?:\.git)?/?$", str(url or ""))
    if not m:
        return None
    full, name = f"{m.group(1)}/{m.group(2)}".lower(), m.group(2)
    seen: set[Path] = set()
    for base in near:
        if not base:
            continue
        base = Path(base).resolve()
        for cand in (base, base / name, base.parent / name, base.parent.parent / name):
            if cand in seen or not (cand / "benchmark").is_dir() or not (cand / ".git").exists():
                continue
            seen.add(cand)
            try:
                origin = subprocess.run(["git", "-C", str(cand), "remote", "get-url", "origin"],
                                        capture_output=True, text=True, timeout=10).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            if full in origin.lower().replace(".git", ""):
                return cand
    return None


def seed_from_repository(dataset: Path, repo: Path, *, quiet: bool = False) -> list[str]:
    """Take the benchmark fields the repository's general metadata already
    has (benchmark/<version>/<name>_metadata.jsonld) into this run's dataset
    file, where they are still empty -- so neither the LLM nor the lookup makes
    them again (the geometry picture, the tags' terms, what was reviewed).
    The picture it names is copied next to the dataset file. Returns the keys."""
    import re
    import shutil

    from prepare_repository import _existing_platform_files

    generals = [(rel, ob) for rel, _, ob in _existing_platform_files(repo)
                if ob.get("scope") == "benchmark" and rel.startswith("benchmark/")]
    if not generals:
        return []

    def version(rel: str) -> tuple:
        return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.-]", rel.split("/")[1]))
    rel, general = max(generals, key=lambda g: version(g[0]))
    gb = general.get("benchmark") or {}
    doc, block = _load_dataset(dataset)
    nb = block.setdefault("benchmark", {})
    taken = []
    for spec in platform.load_schema()["layers"]["benchmark"]:
        key = spec["key"]
        value = gb.get(key)
        if value in (None, "", []) or platform.is_placeholder(value):
            continue
        if key in nb and nb[key] not in (None, "", []) and not platform.is_placeholder(nb[key]):
            continue
        nb[key] = value
        for meta in ("_ai", "_lookup"):
            if key in (gb.get(meta) or {}):
                nb.setdefault(meta, {})[key] = gb[meta][key]
        if key in (gb.get("_reviewed") or []) and key not in nb.setdefault("_reviewed", []):
            nb["_reviewed"].append(key)
        taken.append(key)
    picture = gb.get("geometry_figure")
    if isinstance(picture, str) and not platform.is_placeholder(picture):
        source = repo / Path(rel).parent / picture
        if source.is_file() and not (dataset.parent / picture).exists():
            shutil.copy2(source, dataset.parent / picture)
    if taken:
        _save_dataset(dataset, doc, block)
    if not quiet:
        print(f"From {repo.name}/{rel}: {len(taken)} benchmark field(s) already there, kept "
              f"(not proposed or looked up again)" + (f": {', '.join(taken)}" if taken else ""))
    return taken


def run_lookup(dataset: Path, *, geometry: bool = True, tags: bool = True, lang: str = "en",
               article: str | None = None, image: str | None = None, refresh: bool = False,
               repository: Path | None = None, implementation: Path | None = None, doi: str | None = None,
               email: str | None = None, sources: tuple[str, ...] | None = None,
               provider: str | None = None, model: str | None = None, draw: bool = True,
               user_picture: dict | None = None, quiet: bool = False) -> list[str]:
    """Find the geometry picture (the benchmark repository, the cited paper if
    openly licensed, Wikipedia) and the tags' terms (TIB Terminology Service);
    keep the picture next to the dataset file and write the fields into it
    (not yet reviewed). Returns the paths filled."""
    from metadata import lookup

    doc, block = _load_dataset(dataset)
    log = (lambda _msg: None) if quiet else print
    if not quiet:
        print("Looking up the geometry picture and the tags' terms ...")
    def ask_llm(bench, *, docs="", code=""):
        from ai import drawing_inference, inference
        return drawing_inference.propose(bench, docs=docs, code=code,
                                         provider=inference.choose_provider(provider), model=model)
    drawer = ask_llm if draw and geometry else None
    stem = dataset.name.removesuffix("_dataset.jsonld").removesuffix("_metadata.jsonld").removesuffix(".jsonld")
    written = lookup.run(block, geometry=geometry, tags=tags, lang=lang, article=article, image=image,
                         refresh=refresh, out_dir=dataset.parent, stem=stem,
                         sources=tuple(sources or lookup.SOURCES), repository=repository,
                         implementation=implementation, doi=doi, email=email, drawer=drawer,
                         user_picture=user_picture, log=log)
    if written:
        _save_dataset(dataset, doc, block)
    if not quiet:
        print(f"  filled {len(written)} field(s)" + (f": {', '.join(w.split('.', 1)[1] for w in written)}" if written else "")
              + ("; check them in the review" if written else ""))
    return written


def _load_dataset(path: Path) -> tuple[dict, dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    block = platform.read_block(doc)
    if block is None:
        sys.exit(f"Error: {path} holds no {platform.PROPERTY} -- run `platform_metadata.py generate` first.")
    return doc, block


def _save_dataset(path: Path, doc: dict, block: dict) -> None:
    platform.embed(doc, block)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_apply(path: Path, answers_path: Path, *, schema_path: Path | None = None) -> int:
    schema = platform.load_schema(schema_path)
    doc, block = _load_dataset(path)
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    problems = platform.apply(block, answers, schema)
    _save_dataset(path, doc, block)
    for p in problems:
        print(f"ERROR {p}")
    print(f"Applied {len(answers) - len(problems)} of {len(answers)} answer(s) to {path}")
    return 1 if problems else 0


def run_check(path: Path, *, benchmark: Path | None, strict: bool, schema_path: Path | None) -> int:
    schema = platform.load_schema(schema_path)
    block = read_block(path)
    if block is None:
        print(f"ERROR {path} holds no {platform.PROPERTY}")
        return 1
    src = platform.sources_from_files(benchmark, dataset_path=path) if benchmark else None
    problems = platform.check(block, schema, benchmark_src=src, strict=strict)
    for level, msg in problems:
        print(f"{'ERROR' if level == 'error' else 'WARN '} {msg}")
    errors = sum(1 for lvl, _ in problems if lvl == "error")
    print(f"\n{path.name}: {errors} error(s), {len(problems) - errors} warning(s).")
    return 1 if errors else 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schema", type=Path, default=None, help="Another platform schema (default: metadata/platform_schema.yaml).")
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="Add or update the platform metadata in the dataset file.")
    g.add_argument("benchmark", type=Path, help="<name>_benchmark.jsonld")
    g.add_argument("--config", type=Path, default=None, help="The run config (its repository: block is used too).")
    g.add_argument("--dataset", type=Path, default=None, help="The dataset file to write into (default: <name>_dataset.jsonld next to the benchmark file).")
    g.add_argument("--previous", type=Path, default=None, help="A dataset file whose filled-in platform fields to keep (default: the one written into).")
    g.add_argument("--mapping", type=Path, default=None, help="Default: <name>_mapping.json next to the benchmark file, if any.")
    g.add_argument("--software-name", default=None, help="Key of this implementation (default: software-name or software in the config).")
    g.add_argument("--implementation", type=Path, default=None, help="The implementation's folder: the software version is read from its environment files.")

    i = sub.add_parser("ai", help="Let the LLM propose the placeholder fields (reviewed afterwards).")
    i.add_argument("dataset_file", type=Path)
    i.add_argument("--implementation", type=Path, default=None, help="The implementation's folder, so the LLM reads the code.")
    i.add_argument("--provider", default=None, help="The LLM (as for describe_benchmark.py; default: the first whose key is set).")
    i.add_argument("--model", default=None)
    i.add_argument("--software-name", default=None, help="The implementation the code belongs to (default: all).")
    i.add_argument("--verbose", action="store_true")

    lk = sub.add_parser("lookup", help="Look up the geometry picture (Wikipedia) and the tags' terms (TIB Terminology Service).")
    lk.add_argument("dataset_file", type=Path)
    lk.add_argument("--repository", type=Path, default=None, help="A checkout of the benchmark repository, to look in its README and docs (default: the checkout the implementation is in, else the repository on GitHub).")
    lk.add_argument("--implementation", type=Path, default=None, help="The implementation's folder (its docs are looked at too).")
    lk.add_argument("--doi", default=None, help="The paper to take a figure from (default: the one the code cites).")
    lk.add_argument("--email", default=None, help="Your e-mail for Unpaywall, which finds open copies of papers (default: $UNPAYWALL_EMAIL).")
    lk.add_argument("--sources", default=None, help="Where to look, in order (default: repository,paper,wikimedia).")
    lk.add_argument("--picture", default=None, help="Your own picture of the geometry (a file or an https address): "
                    "always used, never replaced.")
    lk.add_argument("--picture-credit", default=None, help="With --picture: what to write under it.")
    lk.add_argument("--picture-license", default=None, help="With --picture: its license (default: the repository's).")
    lk.add_argument("--no-llm", action="store_true", help="Do not ask the LLM to describe a drawing (a description already in geometry_drawing is still drawn).")
    lk.add_argument("--provider", default=None, help="LLM provider for the drawing (as for `ai`).")
    lk.add_argument("--model", default=None, help="LLM model for the drawing.")
    lk.add_argument("--wikipedia", default=None, help="The Wikipedia article (title or link) to take the picture from.")
    lk.add_argument("--image", default=None, help="Use this Wikimedia Commons file, e.g. \"File:Taylor-Couette.svg\".")
    lk.add_argument("--lang", default="en", help="Wikipedia language (default: en).")
    lk.add_argument("--refresh", action="store_true", help="Replace what was looked up before (never what a person confirmed).")
    lk.add_argument("--no-geometry", action="store_true", help="Do not look up the geometry picture.")
    lk.add_argument("--no-tags", action="store_true", help="Do not look up the tags' terms.")

    f = sub.add_parser("form", help="Print the fields as JSON, for a web form.")
    f.add_argument("dataset_file", type=Path)

    a = sub.add_parser("apply", help="Write a web form's answers ({path: value} JSON) into the dataset file.")
    a.add_argument("dataset_file", type=Path)
    a.add_argument("answers", type=Path)

    c = sub.add_parser("check", help="Check the platform metadata in a dataset file (exit code 1 on errors).")
    c.add_argument("dataset_file", type=Path)
    c.add_argument("--benchmark", type=Path, default=None, help="Also fail if this benchmark.jsonld changed since generation.")
    c.add_argument("--strict", action="store_true", help="Unfilled required fields are errors (use in CI).")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.command == "generate":
        generate(args.benchmark, config=load_run_config(args.config), dataset=args.dataset,
                 previous=args.previous, mapping=args.mapping, software_name=args.software_name,
                 schema_path=args.schema, implementation=args.implementation)
        sys.exit(0)
    if args.command == "ai":
        fill_with_ai(args.dataset_file, implementation=args.implementation, provider=args.provider,
                     model=args.model, software_name=args.software_name, schema_path=args.schema,
                     verbose=args.verbose)
        sys.exit(0)
    if args.command == "lookup":
        run_lookup(args.dataset_file, geometry=not args.no_geometry, tags=not args.no_tags, lang=args.lang,
                   article=args.wikipedia, image=args.image, refresh=args.refresh, repository=args.repository,
                   implementation=args.implementation, doi=args.doi, email=args.email,
                   sources=tuple(x.strip() for x in args.sources.split(",")) if args.sources else None,
                   provider=args.provider, model=args.model, draw=not args.no_llm,
                   user_picture={"path": args.picture, "credit": args.picture_credit,
                                 "license": args.picture_license} if args.picture else None)
        sys.exit(0)
    if args.command == "form":
        _, block = _load_dataset(args.dataset_file)
        print(json.dumps(platform.form(block, platform.load_schema(args.schema)), indent=2, ensure_ascii=False))
        sys.exit(0)
    if args.command == "apply":
        sys.exit(run_apply(args.dataset_file, args.answers, schema_path=args.schema))
    sys.exit(run_check(args.dataset_file, benchmark=args.benchmark, strict=args.strict, schema_path=args.schema))


if __name__ == "__main__":
    main()
