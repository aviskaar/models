"""Load and check BharatScamBench JSONL files (specs/architecture.md section 7).

    python -m scamlens.bench benchmark/pilot/*.jsonl

checks every record against benchmark/schema/record.schema.json and checks
that no campaign or near-identical message appears in more than one split.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from scamlens._schemas import RECORD_SCHEMA_PATH, load_validator, schema_errors, span_errors


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
    return records


def validate_record(record: dict) -> list[str]:
    errors = schema_errors(load_validator(RECORD_SCHEMA_PATH), record)
    if errors:
        return errors
    errors += span_errors(
        record["evidence_spans"], record["content"], set(record["manipulation_signals"]), "evidence_spans"
    )
    if record["label"] == "legitimate" and record["category"] != "legitimate":
        errors.append(f"label 'legitimate' requires category 'legitimate', got {record['category']!r}")
    if record["label"] == "fraudulent" and record["category"] in ("legitimate", "unknown"):
        errors.append(f"label 'fraudulent' requires a fraud category, got {record['category']!r}")
    errors += _provenance_errors(record)
    return errors


TEST_SPLITS = frozenset({"test", "unseen_campaign"})


def _provenance_errors(record: dict) -> list[str]:
    """Labelling rules from the decision brief (D6, D9) and doc 06 section 1.

    - Model pre-labels that no human checked are training data only.
    - Validation may use public-dataset labels; test and unseen-campaign rows
      must be human-reviewed and blind, so test labels measure the truth, not
      agreement with the pre-labelling model or a dataset publisher.
    - Synthetic rows may be in train or validation but never in a test split,
      and their label must be set in code rather than written by the model
      that wrote the text.
    """
    p, split = record["provenance"], record["split"]
    errors = []
    if p["human_reviewed"] != bool(p["annotators"]):
        errors.append("provenance: human_reviewed must be true exactly when annotators is non-empty")
    if p["label_source"] == "human" and not p["human_reviewed"]:
        errors.append("provenance: label_source 'human' requires human_reviewed")
    if p["label_source"] == "model_prelabel" and not p["prelabel_models"]:
        errors.append("provenance: label_source 'model_prelabel' requires prelabel_models")
    if p["blind_review"] and not p["human_reviewed"]:
        errors.append("provenance: blind_review requires human_reviewed")
    if (p["source"] == "public_dataset") != (p["dataset"] is not None):
        errors.append("provenance: dataset must be set exactly when source is 'public_dataset'")
    if p["source"] == "synthetic":
        if split in TEST_SPLITS:
            errors.append(f"synthetic rows never go in test splits, found in {split!r}")
        if p["label_source"] != "set_in_code":
            errors.append("synthetic rows need label_source 'set_in_code'")
    if p["source"] in ("augmented", "adversarial_rewrite") and not p.get("derived_from"):
        errors.append(f"{p['source']} rows must name the record they were derived from")
    if p["source"] == "augmented" and split in TEST_SPLITS:
        errors.append(f"augmented rows never go in test splits, found in {split!r}")
    if split != "train" and p["label_source"] == "model_prelabel":
        errors.append(f"unreviewed model pre-labels are training-only, found in split {split!r}")
    if split in TEST_SPLITS and p["label_source"] != "human":
        errors.append(f"split {split!r} requires a human-confirmed label, got {p['label_source']!r}")
    if split in TEST_SPLITS and not p["blind_review"]:
        errors.append(f"split {split!r} requires a blind human review")
    return errors


def near_dup_key(text: str) -> str:
    """Cheap near-duplicate key: NFKC, casefold, digits masked, whitespace collapsed.

    Masking digits groups messages that differ only in amounts, phone numbers
    or OTPs, which is the most common template variation.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\d+", "0", text)
    return re.sub(r"\s+", " ", text).strip()


def split_leaks(records: Iterable[dict]) -> list[str]:
    """Report campaigns and near-duplicate messages that span more than one split."""
    by_campaign: dict[str, set[str]] = defaultdict(set)
    by_text: dict[str, set[str]] = defaultdict(set)
    ids_by_text: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r.get("campaign_id"):
            by_campaign[r["campaign_id"]].add(r["split"])
        key = near_dup_key(r["content"])
        by_text[key].add(r["split"])
        ids_by_text[key].append(r["id"])

    leaks = [
        f"campaign {c!r} appears in splits {sorted(s)}" for c, s in sorted(by_campaign.items()) if len(s) > 1
    ]
    leaks += [
        f"near-duplicate records {sorted(ids_by_text[k])} appear in splits {sorted(s)}"
        for k, s in by_text.items()
        if len(s) > 1
    ]
    return leaks


def check_files(paths: list[Path]) -> list[str]:
    problems: list[str] = []
    valid_records: list[dict] = []
    seen_ids: dict[str, Path] = {}
    for path in paths:
        for r in load_jsonl(path):
            rid = r.get("id", "<no id>") if isinstance(r, dict) else "<not an object>"
            errors = validate_record(r)
            problems += [f"{path} {rid}: {e}" for e in errors]
            if rid in seen_ids:
                problems.append(f"{path} {rid}: duplicate id (also in {seen_ids[rid]})")
            seen_ids[rid] = path
            if not errors:
                valid_records.append(r)
    return problems + split_leaks(valid_records)


def main(argv: list[str] | None = None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print("usage: python -m scamlens.bench FILE.jsonl [FILE.jsonl ...]", file=sys.stderr)
        return 2
    problems = check_files(paths)
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
