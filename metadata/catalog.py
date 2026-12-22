# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
metadata.catalog

What a repository of the benchmark catalog (Simulation-Benchmarks/...) already
says about one of its implementations, so that the link to the implementation's
folder is enough as input:

  <software>/run_benchmark.py         writes parameters_<configuration>.json from the
                                      description when it runs: they are not in the
                                      repository, so they are written here the same way
  <software>/Snakefile                the container
  provenance/profiles/main-rocrate-<software>.yml
                                      the software's name, version, website and authors
  CITATION.cff                        the keywords

Used by workflow.py. Only what the run config leaves open is filled in, and a
folder without run_benchmark.py is left alone.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from metadata import repo_source
from metadata.reference import discover_reference, fetch_reference, load_reference

DESCRIPTION_NAME = ".benchmantic_catalog.yaml"


def _root(folder: Path) -> Path | None:
    return next((p for p in (folder, *folder.parents) if (p / ".git").exists()), None)


def kept_clone(folder: Path | None) -> Path | None:
    """The clone benchmantic keeps of the benchmark repository `folder` is in:
    without a checkout of the user's, its docs and general metadata are read there."""
    root = _root(folder) if folder else None
    if root is None or not (root / "benchmark").is_dir():
        return None
    return root


def _yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    return data if isinstance(data, dict) else {}


def unit_symbols(script: str) -> dict[str, str]:
    """The UNIT_SYMBOLS of a run_benchmark.py: the units it adds to the inputs' names."""
    for node in ast.parse(script).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "UNIT_SYMBOLS" for t in node.targets):
            return ast.literal_eval(node.value)
    return {}


def container_of(snakefile: str, version: str | None) -> str | None:
    """The container a Snakefile runs the simulation in; none with conda only."""
    m = re.search(r"^\s*(?:container|singularity):\s*(\S.*?|\n\s+\S.*?)\s*$", snakefile, re.M)
    if not m:
        return "none (conda environment)" if re.search(r"^\s*conda:", snakefile, re.M) else None

    def value(expression: str, depth: int = 0) -> str | None:
        """A string, an f-string of known names, or a name set in the Snakefile."""
        expression = expression.strip()
        if expression.isidentifier() and depth < 5:
            named = re.search(rf"^{expression}\s*=\s*(.+?)\s*$", snakefile, re.M)
            return value(named.group(1), depth + 1) if named else None
        if re.search(r"config(\[|\.get\()\s*[\"']software_version[\"']", expression) and not expression.startswith(("f", '"', "'")):
            return version
        text = re.fullmatch(r"(f?)([\"'])(.*)\2", expression)
        if not text:
            return None
        parts = re.split(r"\{(.+?)\}", text.group(3)) if text.group(1) else [text.group(3)]
        out = [part if n % 2 == 0 else value(part, depth + 1) for n, part in enumerate(parts)]
        return None if None in out else "".join(out)

    image = value(m.group(1))
    return image.removeprefix("docker://") if image else None


def repository_url(root: Path) -> str | None:
    done = subprocess.run(["git", "-C", str(root), "remote", "get-url", "origin"], capture_output=True, text=True)
    url = re.sub(r"^git@([^:]+):", r"https://\1/", done.stdout.strip()).removesuffix(".git")
    return url if url.startswith("https://") else None


def software_description(name: str) -> dict[str, Any]:
    """How to read an implementation run by run_benchmark.py (see software/template.yaml)."""
    return {
        "name": name, "input_label": "the JSON parameter file", "display": "{key}",
        "implementation": {"files": ["run_benchmark.py"]},
        "cases": {"files": "parameters_*.json"},
        "sources": [],
        "inputs": {"format": "json", "default_selection": {"sections": ["*"], "label": "all parameters"}},
        "metrics": {"files": ["*.py", "*.jl", "*.cc", "*.cpp"]},
        "label": "markdown_title", "description": "markdown_section",
        "executable": {"from": "none"},
        "run": {"type": "parameter_file",
                "command": "snakemake --cores all --configfile {parameter_file} && cp solution_metrics.json {metrics_file}"},
        "notes": "The inputs are the benchmark's own parameters, written by run_benchmark.py from the "
                 "benchmark's description as 'name[unit]'.",
    }


#: Files that show how the simulation is done: code, input files and templates.
CODE_SUFFIXES = {".cc", ".hh", ".cpp", ".hpp", ".c", ".h", ".py", ".jl", ".m", ".f90", ".inp", ".prm", ".geo", ".zip"}


def has_code(folder: Path) -> bool:
    """Is the simulation's code or input in the folder, or only the workflow that runs it?"""
    return any(p.suffix.lower() in CODE_SUFFIXES and p.name != "run_benchmark.py"
               for p in folder.rglob("*") if p.is_file() and ".snakemake" not in p.parts)


def source_code_folder(source_code: str | None) -> Path | None:
    """The folder `source_code:` names: a local one, or a link (cloned and kept)."""
    if not source_code:
        return None
    source, ref, inner = repo_source.split_link(str(source_code))
    folder = repo_source.resolve_source(source, ref=ref, keep_clone=True) / (inner or "")
    folder = folder.expanduser()
    if not folder.exists():
        raise SystemExit(f"Error: source_code: {source_code} not found.")
    return folder if folder.is_dir() else folder.parent


def write_parameter_files(folder: Path, description: Path, script: str) -> int:
    """parameters_<configuration>.json for every configuration of the description."""
    from semantic_benchmark import runner
    from semantic_benchmark.semantics import BenchmarkLoader

    return len(runner.create_parameter_files(BenchmarkLoader(description).load(), folder, unit_symbols(script)))


def _fits_a_known_description(name: str | None, root: Path, inner: str | None) -> bool:
    from software import autoconfig, find_description, load_description

    known = find_description(name) if name else None
    return bool(known) and not autoconfig.check(load_description(str(known)), root,
                                                argparse.Namespace(implementation_path=inner))


def complete(args: argparse.Namespace, source_code: Path | None = None) -> dict[str, Any]:
    """Fill the options `args` leaves open from the repository the implementation
    is in; returns the settings for the run config's `repository:` block."""
    source, ref, inner = repo_source.split_link(str(args.module_dir))
    if repo_source.is_remote_source(source):
        # the platform metadata, the review and prepare_repository.py need the code after the run
        args.keep_clone = True
        root = repo_source.resolve_source(source, ref=args.ref or ref, clone_dir=args.clone_dir,
                                          fresh_clone=args.fresh_clone, keep_clone=True)
        args.fresh_clone = False
        folder = root / (inner or "")
        # a link to the repository itself: start from the folder only if there is one choice
        if not inner and not (folder / "run_benchmark.py").is_file():
            options = sorted(p.parent.name for p in folder.glob("*/run_benchmark.py"))
            if len(options) > 1:
                raise SystemExit("Error: the repository has several implementations; link to one of them: "
                                 + ", ".join(f"{source.removesuffix('.git')}/tree/{ref or 'main'}/{o}" for o in options))
    else:
        folder = Path(args.module_dir).expanduser()
        root = _root(folder.resolve()) if folder.is_dir() else None
    script = folder / "run_benchmark.py"
    if root is None or not script.is_file() or "semantic_benchmark" not in script.read_text(encoding="utf-8"):
        return {}

    code = script.read_text(encoding="utf-8")
    profile = _yaml(root / "provenance" / "profiles" / f"main-rocrate-{folder.name}.yml")
    if args.software in (None, "", "auto") and profile.get("software-name"):
        args.software = profile["software-name"]
    args.software_name = args.software_name or folder.name
    snakefile = folder / "Snakefile"
    if snakefile.is_file():
        args.container_image = args.container_image or container_of(
            snakefile.read_text(encoding="utf-8"), profile.get("software-version"))
    print(f"Benchmark repository: {repository_url(root) or root.name}, implementation {folder.name}")

    code_here = has_code(folder)
    if source_code:
        print(f"  simulation code: {source_code} (source_code)")
    elif code_here:
        print("  simulation code: in this folder")
    else:
        print("  simulation code: none, only the workflow that runs it. The metrics are the benchmark's, and the LLM\n"
              "    cannot check the method, solver and settings. Name the code for better metadata: source_code: <folder or link>")

    if not args.software_description and not _fits_a_known_description(
            None if args.software == "auto" else args.software, root, inner):
        if not args.no_reference and not args.reference_benchmark:
            found, _, _ = discover_reference(root, None, "")
            args.reference_benchmark = str(found.path) if found else None
        if not list(folder.glob("parameters_*.json")) and args.reference_benchmark:
            reference = fetch_reference(str(args.reference_benchmark))
            n = write_parameter_files(folder, reference, code)
            print(f"  wrote {n} parameters_*.json from {reference.name}, as run_benchmark.py does")
        if list(folder.glob("parameters_*.json")):
            name = folder.name if args.software in (None, "", "auto") else args.software
            path = folder / DESCRIPTION_NAME
            description = software_description(name)
            if not code_here and args.reference_benchmark:
                metrics = load_reference(fetch_reference(str(args.reference_benchmark))).metrics
                description["metrics"] = {"from": "names", "names": sorted(metrics)}
            path.write_text(yaml.safe_dump(description, sort_keys=False), encoding="utf-8")
            args.software_description = str(path)
            if snakefile.is_file():
                args.outputs = args.outputs or "dataset"      # no Snakefile: it has its own
            if args.scenario_params is None:                  # they are the benchmark's parameters: all of them
                first = json.loads(sorted(folder.glob("parameters_*.json"))[0].read_text(encoding="utf-8"))
                args.scenario_params = ",".join(k for k in first if k != "configuration")

    settings = {
        "url": repository_url(root),
        "software_version": profile.get("software-version"),
        "software_url": profile.get("software-url"),
        "authors": [f"{a['name']}; {a.get('orcid', '')}" for a in profile.get("authors") or [] if a.get("name")],
        "keywords": _yaml(root / "CITATION.cff").get("keywords"),
    }
    return {k: v for k, v in settings.items() if v}
