#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
ai.review

The rules for a reviewer's edit of an LLM answer (parameter or metric
metadata), and the correction records benchmantic remembers from it. The
review itself is review_table.py (browser or review.xlsx), once, at the end of a run:
there is no review in between.
"""

from __future__ import annotations

from typing import Any

PARAM_FIELDS = ("semantic_name", "datatype", "unit", "quantityKind", "explanation")
METRIC_FIELDS = ("semantic_name", "datatype", "unit", "quantityKind", "explanation")

#: Fields a correction record can capture -- deliberately excludes
#: "explanation" (free text, not a semantic fact worth matching on later).
DIFFABLE_FIELDS = ("semantic_name", "datatype", "unit", "quantityKind")

ALLOWED_DATATYPES = ("schema:Integer", "schema:Float", "schema:Double", "schema:String")

#: Below this confidence, a row is flagged ('!') in the table so it's easy
#: to spot before pressing Enter -- it doesn't block accepting on its own;
#: Enter always accepts the table as shown, flagged rows included. Override
#: via --review-confidence-threshold.
DEFAULT_CONFIDENCE_THRESHOLD = 0.7


def _label(item: dict, kind: str) -> str:
    if kind == "parameter":
        section, key = item["ini"]
        return f"{section}.{key}"
    return item["key"]


def _confidence(item: dict) -> float:
    try:
        return float(item.get("confidence", 1.0))
    except (TypeError, ValueError):
        return 1.0


def _apply_field_edit(item: dict, field: str, new_value: str) -> tuple[str, str | None]:
    """Validate/normalize `new_value` for `field` and apply it to `item`
    in place: sets confidence back to 1.0 (a human just confirmed this
    field directly, so the AI's uncertainty no longer applies), appends a
    "manually corrected by reviewer" note to "explanation", marks
    "_edited", and clears any "_needs_verification" flag.

    review_table.py applies every edit from the review through this, so
    what counts as a valid unit/datatype/quantityKind lives in one place.

    Returns (applied_value, warning): `applied_value` is what was
    actually stored (a bare quantityKind name like "Pressure" is expanded
    to its full QUDT URI before being stored), `warning` is a one-line
    caveat worth showing the reviewer (e.g. an unrecognized datatype), or
    None if there's nothing to flag.
    """
    warning = None
    if field == "datatype" and new_value not in ALLOWED_DATATYPES:
        warning = f"{new_value!r} isn't one of {ALLOWED_DATATYPES} -- saved as-is, please double check."
    if field == "quantityKind" and not new_value.startswith("http"):
        new_value = f"http://qudt.org/vocab/quantitykind/{new_value}"
    if field == "unit" and not new_value.startswith("unit:"):
        warning = f"{new_value!r} doesn't look like a QUDT unit CURIE (expected 'unit:XXX') -- saved as-is."

    item[field] = new_value
    item["confidence"] = 1.0
    _append_note(item, "manually corrected by reviewer")
    item["_edited"] = True
    item.pop("_needs_verification", None)
    return new_value, warning


def _append_note(item: dict, note: str) -> None:
    if note not in (item.get("explanation") or ""):
        item["explanation"] = f"{item.get('explanation', '')} [{note}]".strip()


def _diff_corrections(originals: list[dict], finals: list[dict], kind: str) -> list[dict]:
    corrections = []
    for before, after in zip(originals, finals):
        if not after.get("_edited"):
            continue
        ai_suggested, user_corrected = {}, {}
        for field in DIFFABLE_FIELDS:
            if before.get(field) != after.get(field):
                ai_suggested[field] = before.get(field)
                user_corrected[field] = after.get(field)
        if not user_corrected:
            continue
        entry: dict[str, Any] = {
            "type": kind,
            "key": after["key"] if kind == "metric" else after["ini"][1],
            "ai_suggested": ai_suggested,
            "user_corrected": user_corrected,
        }
        if kind == "parameter":
            entry["section"] = after["ini"][0]
        corrections.append(entry)
    return corrections
