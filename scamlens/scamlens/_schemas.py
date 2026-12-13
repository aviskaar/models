"""Shared helpers for loading the JSON schemas and checking evidence spans.

Schemas live outside the Python package (specs/ and benchmark/schema/, per the
repo layout in specs/architecture.md section 12), so they are resolved relative
to the project root. This assumes a source checkout or an editable install.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_SCHEMA_PATH = PROJECT_ROOT / "specs" / "output-schema.json"
RECORD_SCHEMA_PATH = PROJECT_ROOT / "benchmark" / "schema" / "record.schema.json"


@lru_cache(maxsize=None)
def load_validator(path: Path) -> Draft202012Validator:
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def schema_errors(validator: Draft202012Validator, instance: Any) -> list[str]:
    return [
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path))
    ]


def span_errors(spans: list[dict], text: str | None, allowed_signals: set[str], where: str) -> list[str]:
    """Check evidence spans are well-formed, name a known signal, and quote the text exactly.

    The exact-quote check is what catches fabricated evidence: a span whose
    `text` does not equal text[start:end] did not come from the input.
    """
    errors: list[str] = []
    for i, span in enumerate(spans):
        loc = f"{where}/{i}"
        start, end = span["start"], span["end"]
        if end <= start:
            errors.append(f"{loc}: end ({end}) must be greater than start ({start})")
            continue
        if span["signal"] not in allowed_signals:
            errors.append(f"{loc}: signal {span['signal']!r} is not in the listed signals")
        if text is not None:
            if end > len(text):
                errors.append(f"{loc}: end ({end}) is past the end of the input ({len(text)} chars)")
            elif text[start:end] != span["text"]:
                errors.append(
                    f"{loc}: text {span['text']!r} does not match input[{start}:{end}] = {text[start:end]!r}"
                )
    return errors
