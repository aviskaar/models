"""Build BharatScamBench v0 from public datasets (tasks B1-B4, B6 partial).

    python -m scamlens.data.build            # writes <data root>/data/processed/bsb-v0/

Steps: import each source -> drop near-duplicates across sources -> assign
splits -> validate every record and check for split leaks -> write JSONL.

Splits (v0, public data only; there is no test split until the 500 human-
reviewed real messages exist):
- IMC 2025: dated rows are split by time (the latest 20% of report dates go to
  validation, so those scams come from later campaigns than any in training).
  Most rows have no usable date; those are split 80/20 by near-duplicate hash.
- carnageiron / UCI legitimate rows: 80/20 by a hash of the near-duplicate
  key, so a template and its variants stay on one side.
- Adversarial template rows (scamlens.data.adversarial) and LLM-generated rows
  (scamlens.data.generate): 30% of templates / grid cells held out in validation,
  so validation phrasings are new.
- Garbled copies (scamlens.data.augment) of 25% of all rows, in the parent's split.
- Synthetic rows (Ridham115): 30% held out in validation as a hard-negative
  slice, reported separately; never in test (D6, doc 06).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter

from scamlens.bench import near_dup_key, split_leaks, validate_record
import random

from scamlens.data.augment import garble
from scamlens.data.importers import IMPORT_DATE, IMPORTERS, origin
from scamlens.paths import processed_dir, raw_dir
from scamlens.runlog import RunLog

# Earlier sources win when the same message appears twice: real before synthetic.
SOURCE_ORDER = ["imc2025", "carnageiron", "uci", "ridham115", "adversarial", "generated"]
VALIDATION_SHARE = 0.20
SYNTHETIC_VALIDATION_SHARE = 0.30
AUGMENT_SHARE = 0.25


def _hash_fraction(key: str) -> float:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def build(version: str = "bsb-v0") -> dict:
    raw = raw_dir()
    records, seen, dropped_dups = [], set(), Counter()
    per_source: dict[str, list[dict]] = {}
    for name in SOURCE_ORDER:
        kept = []
        for rec in IMPORTERS[name](raw):
            key = near_dup_key(rec["content"])
            if key in seen:
                dropped_dups[name] += 1
                continue
            seen.add(key)
            kept.append(rec)
        per_source[name] = kept

    # IMC: time-based split on report date.
    imc = per_source["imc2025"]
    # Rows without a usable report date were stamped with the import date; they go to train.
    dated = sorted(r["collection_date"] for r in imc if r["collection_date"] != IMPORT_DATE)
    cutoff = dated[int(len(dated) * (1 - VALIDATION_SHARE))]
    for r in imc:
        if r["collection_date"] == IMPORT_DATE:  # undated: hash split like the other sources
            r["split"] = "validation" if _hash_fraction(near_dup_key(r["content"])) < VALIDATION_SHARE else "train"
        else:
            r["split"] = "validation" if r["collection_date"] >= cutoff else "train"
    for name in ("carnageiron", "uci"):
        for r in per_source[name]:
            r["split"] = "validation" if _hash_fraction(near_dup_key(r["content"])) < VALIDATION_SHARE else "train"
    # Synthetic hard negatives: 30% held out in validation as a separate slice. Without them,
    # validation has no legitimate Indian transactional messages and can't detect a model
    # that flags every bank SMS (see reports: 71% false alarms on these for the n-gram floor).
    for r in per_source["ridham115"]:
        r["split"] = "validation" if _hash_fraction(near_dup_key(r["content"])) < SYNTHETIC_VALIDATION_SHARE else "train"

    # Adversarial templates: whole templates held out, so validation measures new phrasings.
    for r in per_source["adversarial"] + per_source["generated"]:
        r["split"] = "validation" if _hash_fraction(r["campaign_id"]) < SYNTHETIC_VALIDATION_SHARE else "train"

    for name in SOURCE_ORDER:
        records.extend(per_source[name])

    # Garbled copies of 25% of rows, in the parent's split, at the same rate for both labels.
    rng = random.Random(0)
    records += [garble(r, rng) for r in list(records) if rng.random() < AUGMENT_SHARE]

    problems = [f"{r['id']}: {e}" for r in records for e in validate_record(r)]
    problems += split_leaks(records)
    if problems:
        raise SystemExit("refusing to write an invalid dataset:\n" + "\n".join(problems[:50]))

    out = processed_dir() / version
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def tally(field):
        return {f"{s}/{k}": v for (s, k), v in
                sorted(Counter((r["split"], field(r)) for r in records).items())}

    stats = {
        "version": version,
        "rows": len(records),
        "imc_validation_cutoff_date": cutoff,
        "imc_dated_rows": len(dated),
        "dropped_cross_source_duplicates": dict(dropped_dups),
        "by_split_and_label": tally(lambda r: r["label"]),
        "by_split_and_source": tally(origin),
        "by_split_and_language": tally(lambda r: r["language"]),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default="bsb-v0")
    args = ap.parse_args(argv)
    with RunLog("data-build", args.version, config=vars(args), dataset=args.version) as log:
        stats = build(args.version)
        log.set(rows=stats["rows"], by_split_and_label=stats["by_split_and_label"])
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
