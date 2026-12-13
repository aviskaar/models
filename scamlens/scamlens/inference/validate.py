"""Validate a ScamLens result before it reaches a user (specs/architecture.md section 8).

    errors = validate_output(result, input_text=normalized_text)
    if errors: reject the result; do not show it.
"""

from __future__ import annotations

from typing import Any

from scamlens._schemas import OUTPUT_SCHEMA_PATH, load_validator, schema_errors, span_errors


def validate_output(result: Any, input_text: str | None = None) -> list[str]:
    """Return every problem with `result`; an empty list means it is valid.

    Pass `input_text` (the normalized text the model saw) to also verify that
    each evidence span quotes the input exactly.
    """
    errors = schema_errors(load_validator(OUTPUT_SCHEMA_PATH), result)
    if errors:
        return errors

    errors += span_errors(result["evidence"], input_text, set(result["signals"]), "evidence")

    decision = result["decision"]
    if decision["classification"] == "legitimate" and decision["category"] not in ("legitimate", "unknown"):
        errors.append(
            f"decision: classification 'legitimate' conflicts with fraud category {decision['category']!r}"
        )
    if decision["classification"] == "suspicious" and decision["category"] == "legitimate":
        errors.append("decision: classification 'suspicious' conflicts with category 'legitimate'")

    cal = result["calibration"]
    if cal["calibrated"] != (cal["method"] != "none"):
        errors.append("calibration: 'calibrated' must be true exactly when a method other than 'none' is set")

    return errors
