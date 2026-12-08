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

    # review the proposals and fill in the rest, in the terminal (workflow.py --platform asks at the end)
    python3 platform_metadata.py review outputs/dumux/<name>_dataset.jsonld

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
             quiet: bool = False) -> Path:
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
                                      config=config, software_dir=software_name)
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
    out, used = [], 0
    for f in sorted(files, key=lambda f: f.stat().st_size):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        chunk = f"### {f.relative_to(root)}\n{text}\n"
        if used + len(chunk) > max_chars:
            continue
        out.append(chunk)
        used += len(chunk)
    return "\n".join(out)


def fill_with_ai(dataset: Path, *, implementation: Path | None = None, provider: str | None = None,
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
    if not quiet:
        print(f"Asking the LLM ({provider}) for {len(targets)} field(s)"
              + (f", with the code in {implementation}" if source_text else ", from the description only")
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


def _ask(prompt: str) -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None


def _ask_rows(columns: list[str]) -> list[dict] | None:
    print(f"      one row per line: {' | '.join(columns)}  (empty line: done)")
    rows = []
    while True:
        line = _ask("      > ")
        if line is None:
            return None
        if not line.strip():
            return rows
        cells = [c.strip() for c in line.split("|")]
        rows.append(dict(zip(columns, cells + [""] * (len(columns) - len(cells)))))


def review_interactively(block: dict[str, Any], schema: dict[str, Any] | None = None, *,
                         only_unfilled: bool = True) -> dict[str, Any]:
    """Ask, field by field, for the values the LLM or the author supplies.
    Enter keeps a field as it is; '-' empties it again. Returns the answers
    (as for platform.apply), which are also applied to `block`."""
    schema = schema or platform.load_schema()
    fields = [f for f in platform.form(block, schema)["fields"]
              if f["editable"] and (f["needs_value"] or f["needs_review"] or not only_unfilled)]
    # the LLM's proposals first, least sure first; then what is still empty
    fields.sort(key=lambda f: (not f["needs_review"], (f.get("ai") or {}).get("confidence") or 0))
    if not fields:
        print("Nothing to fill in or review.")
        return {}
    n_ai = sum(f["needs_review"] for f in fields)
    print(f"\nPlatform metadata: {n_ai} proposal(s) of the LLM to check, "
          f"{len(fields) - n_ai} field(s) to fill in.\n"
          "Enter accepts a proposal (or skips an empty field), typing replaces it, "
          "'-' empties it, Ctrl-D stops.\n")
    answers: dict[str, Any] = {}
    accepted: list[str] = []

    def finish() -> dict[str, Any]:
        for problem in platform.apply(block, answers, schema):
            print(f"  not saved: {problem}")
        platform.mark_reviewed(block, accepted, schema)
        return {**answers, **{p: "accepted" for p in accepted if p not in answers}}

    for f in fields:
        star = "*" if f["required"] else " "
        print(f"{star} {f['path']}  -- {f['label']}")
        if f["needs_review"]:
            ai = f["ai"]
            shown = json.dumps(f["value"], ensure_ascii=False) if not isinstance(f["value"], str) else f["value"]
            print(f"    LLM ({ai.get('confidence', 0):.0%} sure): {shown}")
            if ai.get("explanation"):
                print(f"    why: {ai['explanation']}")
            if f["type"] == "table" or f.get("editable_columns"):
                v = _ask("    Enter = accept, e = edit, - = empty: ")
                if v is None:
                    return finish()
                v = v.strip()
                if not v:
                    accepted.append(f["path"])
                    continue
                if v == "-":
                    answers[f["path"]] = ""
                    continue
                # fall through to editing below
            else:
                v = _ask("    Enter = accept, or type a new value: ")
                if v is None:
                    return finish()
                v = v.strip()
                if not v:
                    accepted.append(f["path"])
                elif v == "-":
                    answers[f["path"]] = ""
                elif f.get("values") and v.isdigit() and 1 <= int(v) <= len(f["values"]):
                    answers[f["path"]] = f["values"][int(v) - 1]
                else:
                    answers[f["path"]] = v
                continue
        if f.get("editable_columns"):
            rows = f["value"] or []
            changed = []
            for row in rows:
                for c in f["editable_columns"]:
                    if platform.is_placeholder(row.get(c)) or not only_unfilled or f["needs_review"]:
                        v = _ask(f"    {row.get('name')} · {c.replace('_', ' ')}: ")
                        if v is None:
                            return finish()
                        if v.strip():
                            row[c] = "" if v.strip() == "-" else v.strip()
                            changed.append(row)
            if changed:
                answers[f["path"]] = rows
            continue
        if f["type"] == "table":
            rows = _ask_rows(f.get("columns") or ["name", "value"])
            if rows is None:
                return finish()
            if rows:
                answers[f["path"]] = rows
            continue
        hint = ""
        if f.get("values"):
            hint = "  " + " / ".join(f"{i + 1}={v}" for i, v in enumerate(f["values"]))
        elif f["type"] == "list":
            hint = "  (comma-separated)"
        current = f" [{f['value']}]" if f["value"] is not None else ""
        v = _ask(f"    value{current}{hint}: ")
        if v is None:
            return finish()
        v = v.strip()
        if not v:
            continue
        if v == "-":
            answers[f["path"]] = ""
        elif f.get("values") and v.isdigit() and 1 <= int(v) <= len(f["values"]):
            answers[f["path"]] = f["values"][int(v) - 1]
        else:
            answers[f["path"]] = v
    return finish()


def _load_dataset(path: Path) -> tuple[dict, dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    block = platform.read_block(doc)
    if block is None:
        sys.exit(f"Error: {path} holds no {platform.PROPERTY} -- run `platform_metadata.py generate` first.")
    return doc, block


def _save_dataset(path: Path, doc: dict, block: dict) -> None:
    platform.embed(doc, block)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_review(path: Path, *, all_fields: bool = False, schema_path: Path | None = None) -> None:
    schema = platform.load_schema(schema_path)
    doc, block = _load_dataset(path)
    answers = review_interactively(block, schema, only_unfilled=not all_fields)
    if answers:
        _save_dataset(path, doc, block)
        print(f"Saved {len(answers)} reviewed field(s) to {path}")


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

    i = sub.add_parser("ai", help="Let the LLM propose the placeholder fields (reviewed afterwards).")
    i.add_argument("dataset_file", type=Path)
    i.add_argument("--implementation", type=Path, default=None, help="The implementation's folder, so the LLM reads the code.")
    i.add_argument("--provider", default=None, help="The LLM (as for describe_benchmark.py; default: the first whose key is set).")
    i.add_argument("--model", default=None)
    i.add_argument("--software-name", default=None, help="The implementation the code belongs to (default: all).")
    i.add_argument("--verbose", action="store_true")

    r = sub.add_parser("review", help="Fill in the ‹placeholder› fields in the terminal.")
    r.add_argument("dataset_file", type=Path)
    r.add_argument("--all", action="store_true", help="Ask for every editable field, not only unfilled ones.")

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
                 schema_path=args.schema)
        sys.exit(0)
    if args.command == "ai":
        fill_with_ai(args.dataset_file, implementation=args.implementation, provider=args.provider,
                     model=args.model, software_name=args.software_name, schema_path=args.schema,
                     verbose=args.verbose)
        sys.exit(0)
    if args.command == "review":
        run_review(args.dataset_file, all_fields=args.all, schema_path=args.schema)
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
