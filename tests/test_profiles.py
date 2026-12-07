# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""The RO-Crate profiles create_benchmark_repo.py writes into a benchmark
repository (provenance/profiles/) must load with the installed
semantic-benchmark's own readers, as the repository's run_benchmark.py loads
them. Run with: python3 -m pytest tests"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import create_benchmark_repo as cbr

TEMPLATE = ROOT / "repository_template" / "provenance" / "profiles"
AUTHOR = "Ada Lovelace; 0000-0002-1825-0097; University of Stuttgart"
SETTINGS = {"software_version": "3.9", "software_url": "https://dumux.org", "authors": [AUTHOR]}


def _values(settings: dict) -> dict[str, str]:
    authors = [cbr.parse_author(a) for a in settings["authors"]]
    return cbr.profile_values(settings, authors, name="rotating-cylinders", software="DuMux",
                              version="1.0.0", title='Rotating "Cylinders": Benchmark',
                              summary="Flow between two cylinders.")


def _write(tmp_path: Path, settings: dict) -> tuple[Path, Path]:
    values = dict(_values(settings), SOFTWARE_NAME="DuMux")  # the header comment names it
    main = tmp_path / "main.yml"
    reporter = tmp_path / "reporter.yml"
    main.write_text(cbr.fill((TEMPLATE / "main-rocrate-@@SOFTWARE_DIR@@.yml").read_text(), values))
    reporter.write_text(cbr.fill((TEMPLATE / "reporter-rocrate.yml").read_text(), values))
    return main, reporter


def test_the_profiles_load_with_semantic_benchmark(tmp_path):
    profiles = pytest.importorskip("semantic_benchmark.profiles")
    main, reporter = _write(tmp_path, SETTINGS)
    profile = profiles.load_main_profile(main)
    assert (profile.software_name, profile.software_version, profile.software_url) == (
        "DuMux", "3.9", "https://dumux.org")
    assert profile.crate_description.endswith("Version 1.0.0")
    assert [a.orcid for a in profile.authors] == ["https://orcid.org/0000-0002-1825-0097"]
    assert profile.creator.name == "Ada Lovelace"
    args = profiles.build_subcrate_args(reporter)
    assert args[:2] == ["--reporter", "rocrate"]
    # quotes and a colon in the title survive as one value
    assert args[args.index("--report-rocrate-run-name") + 1] == 'Rotating "Cylinders": Benchmark'
    assert args[args.index("--report-rocrate-organization-name") + 1] == "University of Stuttgart"
    assert "--report-rocrate-organization-ror" not in args


def test_creator_and_organization_from_the_run_config(tmp_path):
    profiles = pytest.importorskip("semantic_benchmark.profiles")
    settings = dict(SETTINGS, creator="Grace Hopper; 0000-0001-5109-3700",
                    organization={"name": "IWS", "ror": "https://ror.org/04vnq7t77"})
    main, reporter = _write(tmp_path, settings)
    assert profiles.load_main_profile(main).creator.name == "Grace Hopper"
    args = profiles.build_subcrate_args(reporter)
    assert args[args.index("--report-rocrate-organization-name") + 1] == "IWS"
    assert args[args.index("--report-rocrate-organization-ror") + 1] == "https://ror.org/04vnq7t77"
    assert "--report-rocrate-organization-url" not in args


def test_an_author_without_orcid_is_left_out_of_the_crate(tmp_path, capsys):
    profiles = pytest.importorskip("semantic_benchmark.profiles")
    main, _ = _write(tmp_path, dict(SETTINGS, authors=[AUTHOR, "Alan Turing"]))
    assert [a.name for a in profiles.load_main_profile(main).authors] == ["Ada Lovelace"]
    assert "Alan Turing has no ORCID" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["software_version", "software_url"])
def test_software_version_and_url_are_required(missing):
    with pytest.raises(SystemExit, match=re.escape(f"`repository: {missing}:`")):
        _values({k: v for k, v in SETTINGS.items() if k != missing})


def test_a_creator_needs_an_orcid():
    with pytest.raises(SystemExit, match="creator"):
        _values(dict(SETTINGS, creator="Grace Hopper"))
