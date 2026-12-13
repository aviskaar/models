"""Load a built BharatScamBench version and define the standard evaluation slices."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from scamlens.bench import load_jsonl
from scamlens.data.importers import origin
from scamlens.eval.metrics import novelty_mask
from scamlens.paths import processed_dir


@dataclass
class Split:
    records: list[dict]

    @property
    def texts(self) -> list[str]:
        return [r["content"] for r in self.records]

    @property
    def y(self) -> np.ndarray:
        return np.array([r["label"] == "fraudulent" for r in self.records], dtype=int)


def load(version: str = "bsb-v0") -> tuple[Split, Split]:
    root = processed_dir() / version
    return Split(load_jsonl(root / "train.jsonl")), Split(load_jsonl(root / "validation.jsonl"))


def standard_slices(train: Split, val: Split) -> dict[str, np.ndarray]:
    recs = val.records
    src = np.array([origin(r) for r in recs])
    lang = np.array([r["language"] for r in recs])
    novel = novelty_mask(train.texts, val.texts)
    later = np.array([r["provenance"]["dataset"] == "imc2025-fishing-for-smishing"
                      and r["collection_date"] < "2026" for r in recs])
    slices = {f"source={s}": src == s for s in sorted(set(src))}
    slices |= {f"language={lang_}": lang == lang_ for lang_ in sorted(set(lang))}
    slices["novel (no near-copy in train)"] = novel
    slices["imc later campaigns (time split)"] = later
    return slices


def group_fraction(records: list[dict], salt: str) -> list[float]:
    """A stable number in [0, 1) per record, equal for a message, its near-copies and its augmented copies.

    Groups are an adversarial template or generated grid cell when the record has one, otherwise
    the near-duplicate key of the (parent) text. Splitting on this keeps a group on one side.
    """
    import hashlib
    from scamlens.bench import near_dup_key
    by_id = {r["id"]: r for r in records}
    out = []
    for r in records:
        parent = by_id.get(r["provenance"].get("derived_from") or "", r)
        key = parent.get("campaign_id") or near_dup_key(parent["content"])
        out.append(int(hashlib.sha1(f"{salt}:{key}".encode()).hexdigest()[:8], 16) / 0x100000000)
    return out


def write_report(path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
