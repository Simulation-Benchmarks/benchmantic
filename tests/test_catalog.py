# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""An implementation in an existing benchmark repository: its link is enough."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import describe_benchmark  # noqa: E402
import software.autoconfig  # noqa: E402
from metadata import catalog, repo_source  # noqa: E402

LINK = "https://github.com/org/plate"
SCRIPT = """from semantic_benchmark import runner
UNIT_SYMBOLS = {"M": "m", "PA": "Pa"}
"""
METRICS = """import json
def write(metrics_file):
    metrics = {"l2_error_displacement[m]": 0.0}
    json.dump(metrics, open(metrics_file, "w"))
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "clone"
    (root / "benchmark/1.1.0").mkdir(parents=True)
    shutil.copy(ROOT / "tests/fixtures/references/plate-with-hole-sweep.json", root / "benchmark/1.1.0/full.json")
    for name in ("fenics", "kratos"):
        (root / name).mkdir()
        (root / name / "run_benchmark.py").write_text(SCRIPT)
        (root / name / "metrics.py").write_text(METRICS)
        (root / name / "Snakefile").write_text('rule run:\n    conda: "environment.yml"\n')
    (root / "provenance/profiles").mkdir(parents=True)
    (root / "provenance/profiles/main-rocrate-fenics.yml").write_text(
        'software-name: "FEniCS"\nsoftware-version: "0.9.0"\nsoftware-url: "https://example.org"\n'
        'authors:\n  - name: "A B"\n    orcid: "https://orcid.org/0000-0000-0000-0001"\n')
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "remote", "add", "origin", "git@github.com:org/plate.git"], check=True)
    monkeypatch.setattr(repo_source, "resolve_source", lambda url, **_: root)
    return root


def _args(*argv):
    return describe_benchmark.build_arg_parser().parse_args(list(argv))


def test_the_link_is_enough(repo):
    args = _args(f"{LINK}/tree/main/fenics")
    settings = catalog.complete(args)
    assert (args.software, args.software_name) == ("FEniCS", "fenics")
    assert args.container_image == "none (conda environment)"
    assert args.keep_clone and args.outputs == "dataset"
    files = sorted((repo / "fenics").glob("parameters_*.json"))
    assert len(files) == 8
    assert json.loads(files[0].read_text())["radius[m]"] == 0.33
    assert "element_size[m]" in args.scenario_params and "configuration" not in args.scenario_params
    assert settings["url"] == LINK
    assert settings["software_version"] == "0.9.0"
    assert settings["authors"] == ["A B; https://orcid.org/0000-0000-0000-0001"]


def test_the_run_config_wins(repo):
    args = _args(f"{LINK}/tree/main/fenics", "--software", "Mine", "--container-image", "img:1", "--outputs", "standard")
    catalog.complete(args)
    assert (args.software, args.container_image, args.outputs) == ("Mine", "img:1", "standard")


def test_a_link_to_the_whole_repository_names_the_choices(repo):
    with pytest.raises(SystemExit, match="tree/main/fenics, .*tree/main/kratos"):
        catalog.complete(_args(LINK))


def test_a_folder_with_only_the_workflow(repo, capsys):
    """No simulation code: the metrics are the benchmark's; source_code: is suggested."""
    (repo / "fenics/metrics.py").unlink()
    args = _args(f"{LINK}/tree/main/fenics")
    catalog.complete(args)
    assert "source_code:" in capsys.readouterr().out
    import software
    spec = software.load_description(args.software_description)
    assert spec["metrics"]["from"] == "names" and "l2_error_displacement" in spec["metrics"]["names"]
    args.implementation_path = "fenics"
    assert software.autoconfig.check(spec, repo, args) == []


def test_the_source_code_is_read_first(tmp_path):
    from platform_metadata import implementation_source_text
    code = tmp_path / "code"
    code.mkdir()
    (code / "main.cc").write_text("// solver")
    assert catalog.source_code_folder(str(code)) == code
    assert catalog.source_code_folder(None) is None
    assert "// solver" in implementation_source_text(code)
    with pytest.raises(SystemExit, match="source_code"):
        catalog.source_code_folder(str(tmp_path / "missing"))


def test_the_next_step_fits_the_case():
    import workflow
    assert "prepare_repository.py outputs/x --branch --repository URL" in workflow.next_step(Path("outputs/x"), True, "URL", None)
    assert "create_benchmark_repo.py --config a.yaml" in workflow.next_step(Path("outputs/x"), False, None, Path("a.yaml"))


def test_other_folders_are_left_alone(tmp_path):
    args = _args(str(tmp_path))
    before = dict(vars(args))
    assert catalog.complete(args) == {}
    assert vars(args) == before


@pytest.mark.parametrize("snakefile, image", [
    ('IMG = "docker://julia:1.12"\nrule a:\n    singularity: IMG\n', "julia:1.12"),
    ('IMG = f"https://x.org/v{config[\'software_version\']}/a.sif"\nrule a:\n    container: IMG\n', "https://x.org/v2/a.sif"),
    ('rule a:\n    conda: "e.yml"\n', "none (conda environment)"),
    ('IMG = f"ghcr.io/x:{config.get(\'software_version\', \'3.9\')}"\nrule a:\n    singularity:\n        f"docker://{IMG}"\n', "ghcr.io/x:2"),
    ("rule a:\n    shell: 'x'\n", None),
])
def test_container_of_a_snakefile(snakefile, image):
    assert catalog.container_of(snakefile, "2") == image
