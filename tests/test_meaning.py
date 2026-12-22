# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import prepare_repository  # noqa: E402
from ai import meaning  # noqa: E402
from metadata import platform  # noqa: E402

OLD = "Configurations are the full factorial of 6 element sizes (0.1 to 0.003125 m) and degree 1 or 2."
NEW = "Configurations combine six element sizes (0.1 down to 0.003125 m) and degree 1 or 2."


def _llm(monkeypatch, *answers):
    monkeypatch.setattr(meaning, "_query_llm_json_array", lambda **kw: kw["validator"](list(answers)))


def test_numbers_also_in_words():
    assert meaning.numbers(OLD) == meaning.numbers(NEW) == {6.0, 0.1, 0.003125, 2.0}
    assert meaning.numbers([{"value": "3.0e8 Pa"}]) == {3.0e8}


def test_same_meaning_in_other_words(monkeypatch):
    _llm(monkeypatch, {"field": "configuration_notes", "meaning": "same", "difference": "", "software_specific": None})
    out = meaning.compare({"configuration_notes": (OLD, NEW)}, provider="claude-code")
    assert out["configuration_notes"]["same"]


def test_same_does_not_count_with_other_numbers(monkeypatch):
    _llm(monkeypatch, {"field": "summary", "meaning": "same"})
    out = meaning.compare({"summary": ("The radius is 0.33 m", "The radius is 0.5 m")}, provider="claude-code")
    assert not out["summary"]["same"] and "0.33" in out["summary"]["difference"]


def test_every_field_needs_an_answer(monkeypatch):
    _llm(monkeypatch, {"field": "summary", "meaning": "same"})
    with pytest.raises(ValueError, match="domain"):
        meaning.compare({"summary": ("a", "b"), "domain": ("a", "b")}, provider="claude-code")


def _update(by_meaning, on_conflict=None):
    old = {"scope": "benchmark", "benchmark": {"summary": "Plate with a hole.", "configuration_notes": OLD}}
    new = {"benchmark": {"summary": "A plate with a circular hole and 3 loads.", "configuration_notes": NEW}}
    doc = {"@graph": [{"@id": "./", "@type": "Dataset"}]}
    platform.embed(doc, old)
    plan = prepare_repository.Plan(out=Path("."), version="1.0.0")
    _, _, general = prepare_repository._update_general(("benchmark/1.0.0/p_metadata.jsonld", doc, old), new, {}, plan,
                                                       on_conflict, by_meaning)
    return general["benchmark"], plan


def test_only_real_differences_are_reported():
    asked = []
    block, plan = _update(lambda pairs: {
        "summary": {"same": False, "difference": "only the new one says 3 loads", "software_specific": ""},
        "configuration_notes": {"same": True, "difference": "", "software_specific": "Kratos runs only triangles."},
    }, lambda key, old, new: asked.append(key) or "existing")
    assert asked == ["summary"]
    assert block["configuration_notes"] == OLD
    assert any("3 loads" in w for w in plan.warnings) and not any("configuration_notes" in w for w in plan.warnings)
    assert any("Kratos runs only triangles." in n for n in plan.notes)


def test_without_an_answer_the_text_is_compared():
    def fails(pairs):
        raise RuntimeError("not signed in")
    block, plan = _update(fails)
    assert block["summary"] == "Plate with a hole."
    assert any("not signed in" in w for w in plan.warnings)
    assert any("benchmark.summary" in w and "benchmark.configuration_notes" in w for w in plan.warnings)


def test_the_llm_of_the_run(tmp_path):
    (tmp_path / "run.yml").write_text("llm_provider: claude-code\n")
    record = tmp_path / ".benchmantic_run.json"
    record.write_text(json.dumps({"argv": ["--config", "run.yml"], "cwd": str(tmp_path)}))
    assert prepare_repository.run_provider(tmp_path) == ("claude-code", None)
    record.write_text(json.dumps({"argv": ["x", "--provider", "groq", "--model", "m"], "cwd": str(tmp_path)}))
    assert prepare_repository.run_provider(tmp_path) == ("groq", "m")
    assert prepare_repository.run_provider(tmp_path / "none") == (None, None)
