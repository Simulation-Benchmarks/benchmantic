# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""prepare_repository.py: the files to copy into an existing benchmark
repository, and COPY.md. Run with: python3 -m pytest tests"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import prepare_repository  # noqa: E402
from metadata import platform  # noqa: E402

EXAMPLE = ROOT / "examples" / "taylor-couette-flow"
WORKFLOW = """name: run
on: workflow_dispatch
env:
  BENCHMARK_FILE: benchmark/1.0.0/old_description.jsonld
"""


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    example = tmp_path / "taylor-couette-flow"
    shutil.copytree(EXAMPLE, example)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "")
    import workflow
    with pytest.raises(SystemExit):
        workflow.main(["--config", str(example / "benchmantic.yaml"), "--no-mardi-lookup", "--platform",
                       "--no-platform-ai", "--no-platform-lookup", "--skip-check"])
    return tmp_path / "outputs" / "dumux"


def _repo(tmp_path: Path, outputs: Path, *, change=None, reuse: str | None = None) -> Path:
    repo = tmp_path / "bench-repo"
    (repo / "benchmark" / "1.0.0").mkdir(parents=True)
    (repo / ".github" / "workflows").mkdir(parents=True)
    old = json.loads(next(outputs.glob("*_benchmark.jsonld")).read_text())
    if change:
        change(old)
    (repo / "benchmark/1.0.0/old_description.jsonld").write_text(json.dumps(old))
    (repo / ".github/workflows/run.yml").write_text(WORKFLOW)
    (repo / "README.md").write_text("CI uses the description in `benchmark/1.0.0/`.\n")
    (repo / "dumux").mkdir()
    (repo / "openfoam").mkdir()
    ds = json.loads(next(outputs.glob("*_dataset.jsonld")).read_text())
    block = platform.read_block(ds)
    block["implementations"]["openfoam"] = dict(block["implementations"]["dumux"], software_name="OpenFOAM")
    block["benchmark"]["doi"] = "10.5281/zenodo.1"
    (repo / "dumux/metadata_for_ui.jsonld").write_text(json.dumps(ds))
    if reuse is not None:
        (repo / "REUSE.toml").write_text(reuse)
    return repo


def test_files_and_copy_md(tmp_path, outputs):
    repo = _repo(tmp_path, outputs, reuse='version = 1\n\n[[annotations]]\npath = "**/*.py"\n')
    plan = prepare_repository.prepare(outputs, repo)
    out = plan.out
    assert plan.version == "1.0.0"  # same definition as benchmark/1.0.0: the same benchmark version
    bench = json.loads(next((out / "benchmark/1.0.0").glob("*_benchmark.jsonld")).read_text())
    assert prepare_repository._benchmark_node(bench)["schema:version"] == "1.0.0"

    # general metadata next to the description, each software's in its folder
    name = next((out / "benchmark/1.0.0").glob("*_metadata.jsonld")).name
    stem = name[: -len("_metadata.jsonld")]
    assert not list(out.rglob("*_dataset.jsonld"))  # each file has its own name
    general = platform.read_block(json.loads((out / "benchmark/1.0.0" / name).read_text()))
    assert general["scope"] == "benchmark" and "implementations" not in general
    assert general["benchmark"]["doi"] == "10.5281/zenodo.1" and general["benchmark"]["version"] == "1.0.0"
    assert general["implementationFiles"] == {"dumux": f"dumux/{stem}_dumux_metadata.jsonld",
                                             "openfoam": f"openfoam/{stem}_openfoam_metadata.jsonld"}
    for software in ("dumux", "openfoam"):  # openfoam: from the repository's old file
        doc = json.loads((out / software / f"{stem}_{software}_metadata.jsonld").read_text())
        part = platform.read_block(doc)
        assert part["scope"] == "implementation" and list(part["implementations"]) == [software]
        assert not [m for lvl, m in platform.check(part) if lvl == "error"]
    general_root = json.loads((out / "benchmark/1.0.0" / name).read_text())["@graph"][0]
    assert "schema:softwareRequirements" not in general_root  # dependencies belong to a software
    assert not [m for lvl, m in platform.check(general) if lvl == "error"]

    wf = (out / ".github/workflows/run.yml").read_text()
    assert f"benchmark/1.0.0/{stem}_benchmark.jsonld" in wf and "old_description" not in wf
    assert [r for r, _ in plan.remove] == ["dumux/metadata_for_ui.jsonld"]
    assert "REUSE.toml" in [f for f, _, _ in plan.files]
    assert any("Same 3 configurations" in c for c in plan.checks)

    copy = (out / "COPY.md").read_text()
    for text in ("cp -R", "git rm dumux/metadata_for_ui.jsonld", "| `openfoam/", "RoHub"):
        assert text in copy
    assert len(copy.splitlines()) < 40  # short
    assert not list((repo / "benchmark/1.0.0").glob("*_benchmark.jsonld"))  # the repository is left alone


def test_differences_the_run_scripts_would_notice(tmp_path, outputs):
    def rename_a_parameter(doc):
        for n in doc["@graph"]:
            if n.get("label") == "cells_radial":
                n["label"] = "n_radial"
    repo = _repo(tmp_path, outputs, change=rename_a_parameter)
    # a different definition is a new benchmark version: not without --version
    with pytest.raises(SystemExit, match="new benchmark version"):
        prepare_repository.prepare(outputs, repo)
    plan = prepare_repository.prepare(outputs, repo, version="2.0.0")
    assert plan.version == "2.0.0"
    assert any("n_radial" in w and "cells_radial" in w for w in plan.warnings)
    assert "Check first" in (plan.out / "COPY.md").read_text()


def test_a_copy_under_another_version_is_removed(tmp_path, outputs):
    """The same benchmark written as 1.0.1 by mistake goes back into 1.0.0."""
    repo = _repo(tmp_path, outputs)
    (repo / "benchmark/1.0.1").mkdir()
    bench = next(outputs.glob("*_benchmark.jsonld"))
    (repo / "benchmark/1.0.1" / bench.name).write_text(bench.read_text())
    (repo / ".github/workflows/run.yml").write_text(WORKFLOW.replace("1.0.0/old_description.jsonld", f"1.0.1/{bench.name}"))
    plan = prepare_repository.prepare(outputs, repo)
    assert plan.version == "1.0.0"
    assert (f"benchmark/1.0.1/{bench.name}", "same benchmark as version 1.0.0") in plan.remove
    assert f"benchmark/1.0.0/{bench.name}" in (plan.out / ".github/workflows/run.yml").read_text()


def test_mapped_onto_an_existing_description(tmp_path, outputs):
    """With a reference, the existing description stays the benchmark's: no new
    description, no new version, CI unchanged; the mapping goes to the software."""
    repo = _repo(tmp_path, outputs)
    name = next(outputs.glob("*_benchmark.jsonld")).name.replace("_benchmark.jsonld", "")
    (outputs / f"{name}_mapping.json").write_text(json.dumps({
        "software": "DuMux",
        "reference": {"file": f"/Users/someone/{repo.name}/benchmark/1.0.0/old_description.jsonld"},
        "inputs": []}))
    plan = prepare_repository.prepare(outputs, repo)
    files = [f for f, _, _ in plan.files]
    assert plan.version == "1.0.0"
    assert not any(f.endswith("_benchmark.jsonld") for f in files)      # no second description
    assert not any(f.startswith(".github/") for f in files)             # CI already reads it
    assert f"dumux/{name}_mapping.json" in files
    mapping = json.loads((plan.out / f"dumux/{name}_mapping.json").read_text())
    assert mapping["reference"]["file"] == "benchmark/1.0.0/old_description.jsonld"
    general = json.loads((plan.out / f"benchmark/1.0.0/{name}_metadata.jsonld").read_text())
    assert general["@graph"][0]["schema:isPartOf"] == {"@id": "old_description.jsonld"}
    assert "Platform metadata and input mapping" in (plan.out / "COPY.md").read_text()
    with pytest.raises(SystemExit, match="mapped onto the existing description"):
        prepare_repository.prepare(outputs, repo, version="2.0.0")



def test_ci_keeps_the_other_description_of_a_version(tmp_path, outputs):
    """Mapped onto the full configurations: CI that runs the minimal ones is not changed."""
    repo = _repo(tmp_path, outputs)
    full = repo / "benchmark/1.0.0/full.jsonld"
    full.write_text((repo / "benchmark/1.0.0/old_description.jsonld").read_text())
    name = next(outputs.glob("*_benchmark.jsonld")).name.replace("_benchmark.jsonld", "")
    (outputs / f"{name}_mapping.json").write_text(json.dumps({
        "software": "DuMux", "reference": {"file": str(full)}, "inputs": []}))
    plan = prepare_repository.prepare(outputs, repo)
    assert not any(f.startswith(".github/") for f, _, _ in plan.files)

def _git(repo, *args):
    import subprocess
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def test_changes_committed_on_a_new_branch_from_main(tmp_path, outputs):
    repo = _repo(tmp_path, outputs)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.org")
    _git(repo, "config", "user.name", "T")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    _git(repo, "switch", "-q", "-c", "for_ui")
    (repo / "notes.txt").write_text("work in progress\n")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        prepare_repository.prepare_on_branch(outputs, repo)
    (repo / "notes.txt").unlink()

    plan, name = prepare_repository.prepare_on_branch(outputs, repo)
    assert name.startswith("benchmantic/dumux-")
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == name
    assert _git(repo, "merge-base", "--is-ancestor", "main", "HEAD") == ""   # started from main
    changed = _git(repo, "show", "--name-status", "--format=", "HEAD").splitlines()
    assert any(line.endswith(".github/workflows/run.yml") for line in changed)
    assert any(line.startswith("D") and "metadata_for_ui.jsonld" in line for line in changed)
    message = _git(repo, "log", "-1", "--format=%B")
    assert message.startswith("Benchmark 1.0.0 from benchmantic") and "README.md line 1" in message
    assert _git(repo, "status", "--porcelain") == ""

    _, second = prepare_repository.prepare_on_branch(outputs, repo)  # a second run gets its own branch
    assert second == name + "-2"


def test_branch_commits_only_benchmantics_files(tmp_path, outputs):
    """Files that for_ui's .gitignore hid show up as untracked on a branch
    from main; they must stay out of the commit."""
    repo = _repo(tmp_path, outputs)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.org")
    _git(repo, "config", "user.name", "T")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    _git(repo, "switch", "-q", "-c", "for_ui")
    (repo / ".gitignore").write_text(".benchmantic/\n.parameter_mapping_cache.json\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "ignore caches")
    (repo / "openfoam" / ".benchmantic").mkdir(parents=True)
    (repo / "openfoam" / ".benchmantic" / "Allrun").write_text("#!/bin/sh\n")
    (repo / "openfoam" / ".parameter_mapping_cache.json").write_text("{}\n")

    prepare_repository.prepare_on_branch(outputs, repo)
    committed = _git(repo, "show", "--name-only", "--format=", "HEAD")
    assert ".benchmantic" not in committed and "parameter_mapping_cache" not in committed


def test_ci_on_branch_reads_the_triggers(tmp_path):
    wf = tmp_path / ".github" / "workflows"
    wf.mkdir(parents=True)
    (wf / "run.yml").write_text("on:\n  push:\n    branches: [ main ]\n  pull_request:\n    branches: [ main ]\n")
    (wf / "any.yml").write_text("on:\n  push:\n")
    (wf / "rohub.yml").write_text("on:\n  schedule:\n    - cron: '0 18 * * 5'\n  workflow_dispatch:\n")
    (wf / "upload.yml").write_text("on:\n  workflow_call:\n")
    ci = dict(prepare_repository.ci_on_branch(tmp_path, "benchmantic/dumux-2026-12-10"))
    assert ci["run.yml"] == "on a pull request into main"
    assert ci["any.yml"] == "on push"
    assert ci["rohub.yml"].startswith("by hand")
    assert ci["upload.yml"] == "only called by other workflows"


def test_existing_general_metadata_is_kept(tmp_path, outputs):
    """With general metadata already in the repository only the software's
    own part is written; empty general fields are filled, differing ones are
    kept unless the person chooses the new value."""
    repo = _repo(tmp_path, outputs)
    first = prepare_repository.prepare(outputs, repo)
    shutil.copytree(first.out, repo, dirs_exist_ok=True, ignore=shutil.ignore_patterns("COPY.md"))
    (repo / "dumux/metadata_for_ui.jsonld").unlink()
    rel_general = next(f for f, _, _ in first.files if f.startswith("benchmark/") and f.endswith("_metadata.jsonld"))
    gdoc = json.loads((repo / rel_general).read_text())
    gblock = platform.read_block(gdoc)
    gblock["benchmark"]["summary"] = "Written by the benchmark author."
    gblock["benchmark"]["domain"] = "‹Domain›"
    platform.embed(gdoc, gblock)
    (repo / rel_general).write_text(json.dumps(gdoc))

    ds_path = next(outputs.glob("*_dataset.jsonld"))
    ds = json.loads(ds_path.read_text())
    block = platform.read_block(ds)
    block["benchmark"]["summary"] = "Proposed again by the LLM."
    block["benchmark"]["domain"] = "Annulus between r = 1 m and r = 2 m"
    platform.embed(ds, block)
    ds_path.write_text(json.dumps(ds))

    asked = []
    plan = prepare_repository.prepare(outputs, repo, out=tmp_path / "second",
                                      on_conflict=lambda k, old, new: asked.append(k) or "existing")
    files = [f for f, _, _ in plan.files]
    assert "summary" in asked
    assert not any(f.startswith("openfoam/") for f in files)  # the other software's file is left alone
    assert any(f.startswith("dumux/") and f.endswith("_dumux_metadata.jsonld") for f in files)
    general = platform.read_block(json.loads((plan.out / rel_general).read_text()))
    assert general["benchmark"]["summary"] == "Written by the benchmark author."
    assert general["benchmark"]["domain"] == "Annulus between r = 1 m and r = 2 m"
    assert any("summary" in w for w in plan.warnings)

    plan = prepare_repository.prepare(outputs, repo, out=tmp_path / "third", on_conflict=lambda k, old, new: "new")
    general = platform.read_block(json.loads((plan.out / rel_general).read_text()))
    assert general["benchmark"]["summary"] == "Proposed again by the LLM."


def test_same_value_in_other_words_is_no_conflict():
    same = prepare_repository._same
    assert same(["Taylor-Couette flow", "Circular Couette flow"], ["Circular Couette flow", "Taylor–Couette flow"])
    assert same("Fluid  mechanics", "fluid mechanics")
    assert not same(["Taylor-Couette flow"], ["Annular flow"])


def test_own_value_takes_the_shape_of_the_field():
    own = prepare_repository._own_value
    assert own("Circular Couette flow, Taylor-Couette flow", ["a"]) == ["Circular Couette flow", "Taylor-Couette flow"]
    assert own('[{"boundary": "inner wall", "condition": "no-slip", "value": "100 m/s"}]', [{"boundary": "x"}]) \
        == [{"boundary": "inner wall", "condition": "no-slip", "value": "100 m/s"}]
    assert own("  Fluid mechanics ", "Fluid dynamics") == "Fluid mechanics"


def test_authors_and_license_leave_the_general_file(tmp_path, outputs):
    repo = _repo(tmp_path, outputs)
    first = prepare_repository.prepare(outputs, repo)
    shutil.copytree(first.out, repo, dirs_exist_ok=True, ignore=shutil.ignore_patterns("COPY.md"))
    rel = next(f for f, _, _ in first.files if f.startswith("benchmark/") and f.endswith("_metadata.jsonld"))
    gdoc = json.loads((repo / rel).read_text())
    gblock = platform.read_block(gdoc)
    gblock["benchmark"]["authors"] = [{"name": "DuMux Project contributors"}]
    gblock["benchmark"]["license"] = "GPL-3.0-or-later"
    platform.embed(gdoc, gblock)
    (repo / rel).write_text(json.dumps(gdoc))
    asked = []
    plan = prepare_repository.prepare(outputs, repo, out=tmp_path / "again",
                                      on_conflict=lambda k, o, n: asked.append(k) or "existing")
    assert "authors" not in asked and "license" not in asked
    general = platform.read_block(json.loads((plan.out / rel).read_text()))
    assert "authors" not in general["benchmark"] and "license" not in general["benchmark"]
    assert any("authors" in n for n in plan.notes)


def test_metadata_file_paths_are_not_taken_for_descriptions(tmp_path, outputs):
    """A run profile listing the general metadata file keeps it: only paths of
    benchmark descriptions are pointed at the description CI reads."""
    repo = _repo(tmp_path, outputs)
    first = prepare_repository.prepare(outputs, repo)
    shutil.copytree(first.out, repo, dirs_exist_ok=True, ignore=shutil.ignore_patterns("COPY.md"))
    rel = next(f for f, _, _ in first.files if f.startswith("benchmark/") and f.endswith("_metadata.jsonld"))
    profile = repo / "provenance/profiles/main-rocrate-dumux.yml"
    profile.parent.mkdir(parents=True)
    profile.write_text(f"metadata-files:\n  - ../../{rel}\n")
    plan = prepare_repository.prepare(outputs, repo, out=tmp_path / "again", on_conflict=lambda *a: "existing")
    # the profile only gains this software's file; the general file's entry stays as it was
    new = (plan.out / "provenance/profiles/main-rocrate-dumux.yml").read_text()
    assert new.splitlines()[:2] == ["metadata-files:", f"  - ../../{rel}"]
    assert all("_benchmark.jsonld" not in line for line in new.splitlines())


def test_geometry_picture_goes_next_to_the_general_metadata_and_into_the_profiles(tmp_path, outputs):
    ds_path = next(outputs.glob("*_dataset.jsonld"))
    ds = json.loads(ds_path.read_text())
    block = platform.read_block(ds)
    stem = ds_path.name.removesuffix("_dataset.jsonld")
    (outputs / f"{stem}_geometry.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    block["benchmark"].update(geometry_figure=f"{stem}_geometry.svg", geometry_image_source="wikimedia",
                              geometry_image_license="CC BY-SA 4.0", geometry_image_author="Jane Doe")
    platform.embed(ds, block)
    ds_path.write_text(json.dumps(ds))
    repo = _repo(tmp_path, outputs, reuse="version = 1\n")
    profiles = repo / "provenance" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "main-rocrate-dumux.yml").write_text(
        "crate-name: rc dumux\nmetadata-files:\n  - ../../dumux/old.jsonld\nother: 1\n")
    (profiles / "main-rocrate-openfoam.yml").write_text("crate-name: rc openfoam\n")

    plan = prepare_repository.prepare(outputs, repo, out=tmp_path / "for-repo")
    pic = f"benchmark/1.0.0/{stem}_geometry.svg"
    assert (plan.out / pic).read_text().startswith("<svg")
    assert (plan.out / (pic + ".license")).read_text() == (
        "SPDX-FileCopyrightText: Jane Doe\n\nSPDX-License-Identifier: CC-BY-SA-4.0\n")
    assert any("reuse download CC-BY-SA-4.0" in n for n in plan.notes)
    dumux = (plan.out / "provenance/profiles/main-rocrate-dumux.yml").read_text()
    assert dumux.splitlines()[:6] == [
        "crate-name: rc dumux", "metadata-files:", "  - ../../dumux/old.jsonld",
        f"  - ../../benchmark/1.0.0/{stem}_metadata.jsonld", f"  - ../../{pic}",
        f"  - ../../dumux/{stem}_dumux_metadata.jsonld"]
    assert dumux.splitlines()[6] == "other: 1"
    openfoam = (plan.out / "provenance/profiles/main-rocrate-openfoam.yml").read_text()
    assert openfoam.endswith(f"metadata-files:\n  - ../../benchmark/1.0.0/{stem}_metadata.jsonld\n"
                             f"  - ../../{pic}\n  - ../../openfoam/{stem}_openfoam_metadata.jsonld\n")
    assert {f[0] for f in plan.files} >= {pic, pic + ".license", "provenance/profiles/main-rocrate-dumux.yml"}


def test_spdx_of_commons_and_paper_licenses():
    assert prepare_repository.spdx_of("CC BY-SA 4.0") == "CC-BY-SA-4.0"
    assert prepare_repository.spdx_of("CC BY 3.0") == "CC-BY-3.0"
    assert prepare_repository.spdx_of("CC BY 4") == "CC-BY-4.0"
    assert prepare_repository.spdx_of("CC0 1.0") == "CC0-1.0"
    assert prepare_repository.spdx_of("Public domain") == "LicenseRef-PublicDomain"
    assert prepare_repository.spdx_of("MIT") is None or prepare_repository.spdx_of("Apache-2.0") == "Apache-2.0"


def test_the_repository_s_general_metadata_is_kept_not_made_again(tmp_path, outputs):
    import shutil
    import subprocess

    import platform_metadata
    repo = _repo(tmp_path, outputs)
    plan = prepare_repository.prepare(outputs, repo, out=tmp_path / "for-repo")
    for rel, _, _ in plan.files:  # as if the pull request were merged
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(plan.out / rel, repo / rel)
    general_path = next(repo.glob("benchmark/*/*_metadata.jsonld"))
    gdoc = json.loads(general_path.read_text())
    gblock = platform.read_block(gdoc)
    gblock["benchmark"].update(
        geometry_figure="rc_geometry.svg", geometry_image_source="drawing",
        tag_meanings=[{"tag": "Laminar", "meaning": "smooth", "term": "laminar", "vocabulary": "SWEET",
                       "link": "https://terminology.tib.eu/ts/ontologies/sweet/terms?iri=x", "iri": "x"}],
        _reviewed=["geometry_figure", "tag_meanings"])
    platform.embed(gdoc, gblock)
    general_path.write_text(json.dumps(gdoc))
    (general_path.parent / "rc_geometry.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")

    dataset = next(outputs.glob("*_dataset.jsonld"))
    taken = platform_metadata.seed_from_repository(dataset, repo, quiet=True)
    assert {"geometry_figure", "geometry_image_source", "tag_meanings"} <= set(taken)
    bench = platform.read_block(json.loads(dataset.read_text()))["benchmark"]
    assert bench["geometry_figure"] == "rc_geometry.svg"
    assert {"geometry_figure", "tag_meanings"} <= set(bench["_reviewed"])
    assert (outputs / "rc_geometry.svg").exists()
    # so the lookup leaves the picture alone
    from metadata import lookup
    assert lookup.lookup_geometry(bench, out_dir=tmp_path, stem="x", fetch=lambda *a: pytest.fail("looked up"),
                                  log=lambda m: None) == []

    # found next to benchmantic by its address
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin",
                    "https://github.com/Simulation-Benchmarks/rotating-cylinders.git"], check=True)
    named = tmp_path / "rotating-cylinders"
    repo.rename(named)
    found = platform_metadata.find_repository("https://github.com/Simulation-Benchmarks/rotating-cylinders",
                                              near=[tmp_path / "benchmantic"])
    assert found == named.resolve()
    assert platform_metadata.find_repository("https://github.com/Other/rotating-cylinders",
                                             near=[tmp_path / "benchmantic"]) is None


def test_one_pull_request_for_several_software(tmp_path):
    """The last software's branch starts from the one before, which is only
    local: the pull request goes into main and tells of every commit."""
    origin, repo = tmp_path / "origin.git", tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(repo)], check=True, capture_output=True)
    _git(repo, "config", "user.email", "t@example.org")
    _git(repo, "config", "user.name", "T")
    _git(repo, "switch", "-q", "-C", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    _git(repo, "push", "-q", "origin", "main")
    for software in ("fenics", "kratos"):
        _git(repo, "switch", "-q", "-c", software)
        _git(repo, "commit", "-q", "--allow-empty", "-m", "Platform metadata", "-m", f"- {software} metadata")
    assert prepare_repository.pull_request_base(repo, "fenics") == "main"
    assert prepare_repository.pull_request_base(repo, "main") == "main"
    title, text = prepare_repository.pull_request_text(repo, "main", "kratos")
    assert title == "Platform metadata"
    assert text.index("- fenics metadata") < text.index("- kratos metadata")
