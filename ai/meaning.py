# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
ai.meaning

Compares two values of the same metadata field by what they mean, not by
their wording: "six element sizes from 0.1 m down to 0.003125 m" and "6
element sizes (0.1 to 0.003125 m)" are the same. What counts is whether the
new value says something the existing one does not. One request for all fields
that differ as text. An answer "same" does not count when each value has a
number the other one does not have.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ai.inference import _query_llm_json_array

SYSTEM_PROMPT = """You compare metadata of simulation benchmarks. For each field you get two values: \
"existing" is in the benchmark repository, "new" was written later, while describing one more simulation \
software for the same benchmark. Decide by what they MEAN whether "new" adds anything.

- "same": "existing" already says every fact of "new", perhaps more. Wording, order, abbreviations, equivalent \
notation or units (3.0e8 Pa = 300 MPa) and rounding do not matter.
- "different": "new" states a fact that "existing" does not state, or they contradict each other.

These fields describe the benchmark, for every software. If "new" states something that holds only for one \
software (its solver, which configurations it runs, its input files), copy that statement into \
"software_specific" and leave it out of the comparison; else null.

Answer with a JSON array, one object per field, in the order asked:
  {"field": "<as given>", "meaning": "same" | "different",
   "difference": "<one short sentence: what "new" adds, or the contradiction; empty if same>",
   "software_specific": "<the statement>" or null}
Return the JSON array only."""

_WORDS = {w: float(n) for n, w in enumerate(
    "two three four five six seven eight nine ten eleven twelve".split(), start=2)}


def numbers(value: Any) -> set[float]:
    """The numbers a value states, also "six"; 1 is left out, it is often only an article."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    found = {float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text)}
    found |= {_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS}
    return found - {1.0}


def compare(pairs: dict[str, tuple[Any, Any]], *, provider: str, model: str | None = None,
            verbose: bool = False) -> dict[str, dict[str, Any]]:
    """{field: {same, difference, software_specific}} for {field: (existing, new)}."""
    if not pairs:
        return {}

    def validate(data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, list):
            raise ValueError("expected a JSON array")
        answers = {a.get("field"): a for a in data if isinstance(a, dict)}
        missing = [k for k in pairs if (answers.get(k) or {}).get("meaning") not in ("same", "different")]
        if missing:
            raise ValueError(f"no 'same' or 'different' for: {', '.join(missing)}")
        return [answers[k] for k in pairs]

    fields = [{"field": k, "existing": old, "new": new} for k, (old, new) in pairs.items()]
    answers = _query_llm_json_array(
        provider=provider, model=model, system_prompt=SYSTEM_PROMPT,
        prompt="Fields:\n" + json.dumps(fields, indent=1, ensure_ascii=False),
        item_count=len(fields), item_label="comparison", validator=validate, retries=2, retry_delay=2.0,
        verbose=verbose,
    )
    out = {}
    for (key, (old, new)), answer in zip(pairs.items(), answers):
        same, difference = answer["meaning"] == "same", str(answer.get("difference") or "").strip()
        own = str(answer.get("software_specific") or "").strip()
        only_old, only_new = numbers(old) - numbers(new), numbers(new) - numbers(old) - numbers(own)
        if same and only_old and only_new:
            show = lambda s: ", ".join(f"{x:g}" for x in sorted(s))
            same, difference = False, f"other numbers: {show(only_old)} there, {show(only_new)} here"
        out[key] = {"same": same, "difference": "" if same else difference,
                    "software_specific": own}
    return out
