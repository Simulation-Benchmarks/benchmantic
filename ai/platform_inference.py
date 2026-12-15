# SPDX-FileCopyrightText: 2026 Simulation-Benchmarks
#
# SPDX-License-Identifier: MIT

"""
ai.platform_inference

Asks the LLM for the platform metadata fields that are still placeholders
(metadata.platform.ai_targets()): one request, through the same client,
retries, rate limits and model fallback as the parameter and metric
inference. The answers are proposals with a confidence; the review shows
them before they count as reviewed.
"""

from __future__ import annotations

import json
from typing import Any

from ai.inference import (
    CHARS_PER_TOKEN_ESTIMATE, DEFAULT_TPM_BUDGET, PROVIDER_CONFIG, _query_llm_json_array,
    estimate_request_tokens,
)

SYSTEM_PROMPT = """You describe simulation benchmarks for a model validation platform, \
where researchers compare simulation software on the same benchmark.

You get the benchmark's description, its parameters and metrics, the software, \
the source code where available, and a list of fields to fill. Answer every field \
from what the code and description show, and from established knowledge of this \
benchmark problem and this software.

Answer with a JSON array, one object per requested field, in the order asked:
  {"path": "<the field's path, exactly as given>",
   "value": <the value, in the form the field asks for>,
   "confidence": <0.0-1.0: how sure you are that the value is right>,
   "explanation": "<one short sentence: where the value comes from>"}

Rules:
- "text": a short plain string. "latex": LaTeX without surrounding $ or \\[ \\].
- "list": a JSON array of short strings.
- "enum": exactly one of the allowed values.
- "table": a JSON array of row objects with exactly the given columns.
- "columns of rows": a JSON array with one object per named row: its "name" and the asked columns, e.g.
  {"path": "benchmark.metrics", "value": [{"name": "l2_error_u", "formula": "\\lVert u_h - u \\rVert_{L^2}", \
"ideal_value": "0"}], "confidence": 0.8, "explanation": "..."}
- Files marked "(environment)" come first: read versions, installation and dependencies from them \
(Dockerfile, conda environment, requirements, dune.module, build scripts -- comments included).
- Do not invent identifiers: no DOIs, URLs, ORCIDs or version numbers that are not in the \
input or well known for this software. If you cannot tell, give value null and confidence 0.
- Keep text to one or two sentences. Use SI units.
Return the JSON array only."""


def _field_request(target: dict[str, Any]) -> dict[str, Any]:
    out = {"path": target["path"], "label": target["label"], "type": target["type"]}
    if target.get("help"):
        out["what to write"] = target["help"]
    if target.get("values"):
        out["allowed values"] = target["values"]
    if target.get("columns"):
        out["columns"] = target["columns"]
    if target.get("editable_columns"):
        out["type"] = "columns of rows"
        out["columns"] = target["editable_columns"]
        out["rows"] = target["rows"]
    return out


def build_prompt(targets: list[dict[str, Any]], context: dict[str, Any], source_text: str) -> str:
    parts = [
        "## Benchmark and software (already known)",
        json.dumps(context, indent=1, ensure_ascii=False, default=str),
        "## Fields to fill",
        json.dumps([_field_request(t) for t in targets], indent=1, ensure_ascii=False),
    ]
    if source_text.strip():
        parts += ["## Source code", source_text]
    return "\n\n".join(parts)


def validate(data: Any, targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one well-formed answer per requested path; drop the rest. An
    answer that leaves a field out is not an error: it stays a placeholder."""
    if not isinstance(data, list):
        raise ValueError("Model returned something other than a JSON list.")
    wanted = {t["path"] for t in targets}
    out: dict[str, dict[str, Any]] = {}
    for item in data:
        if not isinstance(item, dict) or item.get("path") not in wanted:
            continue
        try:
            confidence = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        out[item["path"]] = {
            "path": item["path"],
            "value": item.get("value"),
            "confidence": max(0.0, min(1.0, confidence)),
            "explanation": str(item.get("explanation") or "").strip(),
        }
    if not out:
        raise ValueError("Model answered none of the requested fields.")
    return list(out.values())


def propose(
    targets: list[dict[str, Any]],
    context: dict[str, Any],
    source_text: str = "",
    *,
    provider: str,
    model: str | None = None,
    retries: int = 3,
    retry_delay: float = 2.0,
    verbose: bool = False,
    debug: bool = False,
    tpm_budget: int = DEFAULT_TPM_BUDGET,
    allow_model_fallback: bool = True,
    max_source_chars: int = 60_000,
) -> list[dict[str, Any]]:
    """The LLM's proposals for `targets`, as [{path, value, confidence, explanation}]."""
    if not targets:
        return []
    # the code is the part that gives: cut it so the whole request fits the
    # provider's tokens-per-minute budget (Groq's free tier: 9,000)
    if tpm_budget == DEFAULT_TPM_BUDGET:
        tpm_budget = int(PROVIDER_CONFIG.get(provider, {}).get("tpm_budget") or tpm_budget)
    without_code = estimate_request_tokens(SYSTEM_PROMPT, build_prompt(targets, context, ""), len(targets))
    room = int((tpm_budget * 0.9 - without_code) * CHARS_PER_TOKEN_ESTIMATE)
    limit = max(0, min(max_source_chars, room))
    if len(source_text) > limit:
        source_text = (source_text[:limit] + "\n[... cut ...]") if limit > 2000 else ""
        if verbose:
            print(f"[{provider}] platform fields : code cut to {limit:,} chars to fit {tpm_budget:,} tokens/min")
    return _query_llm_json_array(
        provider=provider,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        prompt=build_prompt(targets, context, source_text),
        item_count=len(targets),
        item_label="platform field",
        validator=lambda data: validate(data, targets),
        retries=retries,
        retry_delay=retry_delay,
        verbose=verbose,
        debug=debug,
        tpm_budget=tpm_budget,
        allow_model_fallback=allow_model_fallback,
    )
