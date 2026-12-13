"""Derive BharatScamBench v3 from v2: no look-alike letters on legitimate rows.

    python -m scamlens.data.derive_v3            # writes <data root>/data/processed/bsb-v3/

v3 is v2 with one change. Each augmented legitimate row whose garbling used
look-alike (Cyrillic) letters is garbled again from its parent, with the
operations a legitimate copy may now get (scamlens.data.augment). Every other
row, every split and every id outside those rows are untouched, so v2 and v3
results compare row for row except where this change is the point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter

from scamlens.bench import load_jsonl, split_leaks, validate_record
from scamlens.data.augment import garble
from scamlens.paths import processed_dir
from scamlens.runlog import RunLog


def derive(src: str = "bsb-v2", dst: str = "bsb-v3") -> dict:
    root = processed_dir()
    splits = {s: load_jsonl(root / src / f"{s}.jsonl") for s in ("train", "validation")}
    by_id = {r["id"]: r for rows in splits.values() for r in rows}
    changed = Counter()
    for split, rows in splits.items():
        for k, r in enumerate(rows):
            if r["provenance"]["source"] == "augmented" and r["label"] == "legitimate" and "homoglyphs" in r["id"]:
                parent = by_id[r["provenance"]["derived_from"]]
                rng = random.Random(int(hashlib.sha1(r["id"].encode()).hexdigest()[:12], 16))
                rows[k] = garble(parent, rng)
                changed[split] += 1
    records = [r for rows in splits.values() for r in rows]
    assert len({r["id"] for r in records}) == len(records), "a regarbled id collides with an existing one"
    problems = [f"{r['id']}: {e}" for r in records for e in validate_record(r)] + split_leaks(records)
    if problems:
        raise SystemExit("refusing to write an invalid dataset:\n" + "\n".join(problems[:50]))
    out = root / dst
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    left = sum("homoglyphs" in r["id"] and r["label"] == "legitimate" for r in records)
    stats = {"version": dst, "derived_from": src, "rows": len(records),
             "regarbled_legitimate_homoglyph_rows": dict(changed), "legitimate_homoglyph_rows_left": left}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="bsb-v2")
    ap.add_argument("--dst", default="bsb-v3")
    args = ap.parse_args(argv)
    with RunLog("data-build", args.dst, config=vars(args), dataset=args.dst) as log:
        stats = derive(args.src, args.dst)
        log.set(**stats)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
