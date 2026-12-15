# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
metadata.environment

Software versions read straight from an implementation's environment files
-- no LLM: Dockerfiles / Containerfiles, Apptainer .def files, conda
environment files, pip requirements, dune.module, Julia Project.toml.

    versions(folder) -> {"dumux": [Found("3.9", "docker/Dockerfile", 12, "git clone -b releases/3.9 ...")], ...}
    version_of("DuMux", folder) -> Found or None

Each finding says where it came from, so the review can show it. The same
files are also given to the LLM first (ENVIRONMENT_FILES), for what a
pattern cannot read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

#: Environment files, by name or pattern; read first, and given to the LLM first.
ENVIRONMENT_FILES = ("Dockerfile*", "Containerfile*", "*.dockerfile", "*.def", "environment*.yml",
                     "environment*.yaml", "conda*.yml", "requirements*.txt", "dune.module", "Project.toml",
                     "pyproject.toml", "setup.cfg", "spack.yaml", "postBuild", "apt.txt", "*.sh")

#: Other names a software goes by in environment files.
ALIASES = {
    "dumux": ["dumux"],
    "openfoam": ["openfoam", "openfoam-org", "openfoam.com"],
    "fenics": ["fenics-dolfinx", "dolfinx", "fenics"],
    "fenicsx": ["fenics-dolfinx", "dolfinx", "fenicsx"],
    "kratos": ["kratosmultiphysics", "kratos"],
    "deal.ii": ["dealii", "deal.ii", "deal-ii"],
    "extendablefem.jl": ["extendablefem"],
}

_VERSION = r"v?([0-9]+(?:\.[0-9A-Za-z]+)*)"


@dataclass
class Found:
    version: str
    file: str
    line: int
    text: str

    def where(self) -> str:
        return f"{self.file} line {self.line}"


def _parents(folder: Path, levels: int = 3) -> list[Path]:
    """Folders above the implementation, up to its repository's root: a
    Dockerfile often sits there (container/Dockerfile beside container/code/)."""
    out = []
    current = folder.resolve()
    for _ in range(levels):
        if (current / ".git").exists() or current.parent == current:
            break
        current = current.parent
        out.append(current)
        if (current / ".git").exists():
            break
    return out


def environment_files(folder: Path, max_depth: int = 4) -> list[Path]:
    """The environment files of an implementation: in its folder (and below),
    then directly in the folders above it, up to the repository root."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out = []
    for parent in _parents(folder):
        for pattern in ENVIRONMENT_FILES:
            for p in sorted(parent.glob(pattern)):
                if p.is_file() and p.stat().st_size < 500_000 and p not in out:
                    out.append(p)
    above = list(out)
    out = []
    for pattern in ENVIRONMENT_FILES:
        for p in folder.rglob(pattern):
            rel = p.relative_to(folder)
            if p.is_file() and len(rel.parts) <= max_depth and not any(x.startswith(".") for x in rel.parts) \
                    and p.stat().st_size < 500_000 and p not in out:
                out.append(p)
    return sorted(out, key=lambda p: (len(p.relative_to(folder).parts), str(p))) + above


def _clean(v: str) -> str:
    v = v.strip().strip("\"'")
    v = re.sub(r"^(releases?/|release-|v(?=[0-9]))", "", v)
    return v


def _findings(path: Path, rel: str) -> list[tuple[str, Found]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[tuple[str, Found]] = []
    module = None
    for n, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        add = lambda name, ver: out.append((name.lower(), Found(_clean(ver), rel, n, line[:160])))  # noqa: E731
        # dune.module: "Module: dumux" ... "Version: 3.9"; "Depends: dumux (>= 3.9)"
        m = re.match(r"Module:\s*(\S+)", line)
        if m:
            module = m.group(1)
        m = re.match(r"Version:\s*" + _VERSION, line)
        if m and module:
            add(module, m.group(1))
        for m in re.finditer(r"([A-Za-z][\w.\-]*)\s*\(\s*>=?\s*" + _VERSION + r"\s*\)", line):
            add(m.group(1), m.group(2))
        # git clone -b releases/3.9 .../dumux.git
        m = re.search(r"git\s+clone\b(.*)", line)
        if m:
            rest = m.group(1)
            b = re.search(r"(?:-b|--branch)[ =](\S+)", rest)
            repo = re.search(r"(?:https?://|git@)\S*/([A-Za-z0-9_.\-]+?)(?:\.git)?(?:[\s\"']|$)", rest + " ")
            if b and repo and re.search(r"[0-9]", b.group(1)):
                add(repo.group(1), b.group(1))
        # Dockerfile: ARG/ENV DUMUX_VERSION=3.9
        m = re.match(r"(?:ARG|ENV)\s+([A-Za-z][A-Za-z0-9]*)_VERSION[= ]\s*\"?" + _VERSION, line, re.I)
        if m:
            add(m.group(1), m.group(2))
        # FROM dolfinx/dolfinx:v0.9.0 / openfoam/openfoam2312-paraview
        m = re.match(r"(?:FROM|From:|Bootstrap:.*?From:)\s*(\S+)", line, re.I)
        if m:
            image = m.group(1).split("@")[0]
            name, _, tag = image.rpartition(":") if ":" in image.split("/")[-1] else (image, "", "")
            base = name.split("/")[-1]
            if tag and re.match(r"v?[0-9]", tag):
                add(base, tag.split("-")[0])
            m2 = re.match(r"(openfoam)(?:-?v)?([0-9]{4})", base, re.I)
            if m2:
                add(m2.group(1), m2.group(2))
        # conda / pip / spack: "- dumux=3.9", "fenics-dolfinx==0.9.0", "dumux@3.9"
        m = re.match(r"^-?\s*([A-Za-z][\w.\-]*)\s*(?:==|=|~=|>=|@)\s*" + _VERSION, line)
        if m:
            add(m.group(1), m.group(2))
        # pip install pkg==1.2 inside a RUN line
        for m in re.finditer(r"\b([A-Za-z][\w.\-]*)==" + _VERSION, line):
            add(m.group(1), m.group(2))
        # Project.toml compat: Name = "1.2"
        m = re.match(r"([A-Za-z][\w.\-]*)\s*=\s*\"[\^~=]?" + _VERSION + "\"", line)
        if m and path.name == "Project.toml":
            add(m.group(1), m.group(2))
    return out


def _display(path: Path, folder: Path) -> str:
    """The file's path as seen from the implementation folder (../Dockerfile)."""
    import os
    return Path(os.path.relpath(path.resolve(), folder.resolve())).as_posix()


def versions(folder: Path) -> dict[str, list[Found]]:
    folder = Path(folder)
    out: dict[str, list[Found]] = {}
    for p in environment_files(folder):
        for name, f in _findings(p, _display(p, folder)):
            out.setdefault(name, []).append(f)
    return out


def version_of(software: str, folder: Path | None) -> Found | None:
    """The software's version, from the first environment file naming it."""
    if not software or folder is None:
        return None
    key = software.lower().replace(" ", "")
    names = ALIASES.get(key, [key])
    found = versions(folder)
    for name in names:
        for candidate, hits in found.items():
            if candidate == name or candidate.replace("_", "-") == name:
                return hits[0]
    return None
