"""Build the pretraining / tokenizer corpus for the Zorp model (tasks B7, E1; ADR-012, ADR-021).

    python -m scamlens.pretrain.corpus --name tok-v0 --en-mchars 100 --hi-mchars 60 --hinglish-mchars 30

Writes <data root>/pretrain/<name>/corpus.jsonl (one {"text", "part"} per line,
the format Zorp's train_bpe.py and mlx_train.py read) and stats.json.

Parts, all licensed for the MIT Zorp model (ADR-012):
  en        FineWeb-Edu sample-10BT (ODC-By), streamed
  hi        Sangraha verified Hindi (CC BY 4.0), Devanagari
  hinglish  a disjoint slice of the same Sangraha Hindi, casually romanised (romanize.py)
  domain    BharatScamBench *train* text from sources cleared for Track B, repeated --domain-repeat times

Every document goes through the same normalize_text masking as classifier
input (ADR-015), so <URL>, <NUM> and the rest look the same in pretraining as
at inference. Validation and test text is never included.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

from scamlens.bench import load_jsonl
from scamlens.data.importers import origin
from scamlens.data.normalize import normalize_text
from scamlens.paths import data_root, processed_dir
from scamlens.pretrain.romanize import casual_romanize
from scamlens.runlog import RunLog

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Sources whose licence clears the MIT Zorp model today (ADR-012). Ridham115, carnageiron and
# Claude-generated rows wait for their checks (task A4); garbled copies add nothing to pretraining.
DOMAIN_ORIGINS = {"imc2025", "uci", "synthetic:adversarial"}
# data-2 is where the held-out Hindi and Hinglish come from (heldout.py), so no corpus reads it.
HELDOUT_SHARD = "verified/hin/data-2.parquet"
SANGRAHA_SHARDS = [f"verified/hin/data-{i}.parquet" for i in range(100) if i != 2]
MIN_DOC_CHARS = 200

ATTRIBUTION = {
    "en": "FineWeb-Edu (HuggingFaceFW/fineweb-edu, sample-10BT), ODC-By 1.0",
    "hi": "Sangraha verified Hindi (ai4bharat/sangraha), CC BY 4.0",
    "hinglish": "Sangraha verified Hindi (ai4bharat/sangraha), CC BY 4.0, romanised by scamlens.pretrain.romanize",
    "domain": "IMC 2025 Fishing for Smishing (CC BY 4.0), UCI SMS Spam Collection (CC BY 4.0), scamlens templates (MIT)",
}


def _english(target_chars: int, read: dict):
    """FineWeb-Edu documents in stream order. read["rows"] counts rows consumed, so a held-out
    set can take the documents after them and know none was trained on."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    got = 0
    for row in ds:
        read["rows"] = read.get("rows", 0) + 1
        text = normalize_text(row["text"])
        if len(text) < MIN_DOC_CHARS:
            continue
        yield text
        got += len(text)
        if got >= target_chars:
            return


def _hindi(hi_chars: int, hinglish_chars: int, seed: int):
    """Alternate Sangraha documents between the Devanagari and romanised parts, so they never overlap."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    got = {"hi": 0, "hinglish": 0}
    want = {"hi": hi_chars, "hinglish": hinglish_chars}
    turn = 0
    for shard in SANGRAHA_SHARDS:
        path = hf_hub_download("ai4bharat/sangraha", shard, repo_type="dataset")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["text"]):
            for raw in batch.column("text").to_pylist():
                if not raw or len(raw) < MIN_DOC_CHARS:
                    continue
                part = ("hi", "hinglish")[turn % 2]
                turn += 1
                if got[part] >= want[part]:
                    part = "hinglish" if part == "hi" else "hi"
                    if got[part] >= want[part]:
                        return
                text = normalize_text(raw)
                if part == "hinglish":
                    text = casual_romanize(text, rng)
                got[part] += len(text)
                yield part, text


def _domain(version: str, repeat: int):
    recs = [r for r in load_jsonl(processed_dir() / version / "train.jsonl") if origin(r) in DOMAIN_ORIGINS]
    for _ in range(repeat):
        for r in recs:
            yield r["content"]


def build(name: str, en_m: float, hi_m: float, hinglish_m: float, domain_repeat: int, version: str,
          seed: int = 0) -> dict:
    os.environ.setdefault("HF_HOME", str(data_root() / "hf-cache"))
    out = data_root() / "pretrain" / name
    out.mkdir(parents=True, exist_ok=True)
    chars, docs = {}, {}
    start = time.time()

    def write(f, part, text):
        f.write(json.dumps({"text": text, "part": part}, ensure_ascii=False) + "\n")
        chars[part] = chars.get(part, 0) + len(text)
        docs[part] = docs.get(part, 0) + 1

    with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for text in _domain(version, domain_repeat):
            write(f, "domain", text)
        print(f"domain: {chars.get('domain', 0) / 1e6:.1f}M chars", flush=True)
        for part, text in _hindi(int(hi_m * 1e6), int(hinglish_m * 1e6), seed):
            write(f, part, text)
        print(f"hi: {chars.get('hi', 0) / 1e6:.1f}M, hinglish: {chars.get('hinglish', 0) / 1e6:.1f}M chars "
              f"({time.time() - start:.0f}s)", flush=True)
        en_read: dict = {}
        for text in _english(int(en_m * 1e6), en_read):
            write(f, "en", text)
        print(f"en: {chars.get('en', 0) / 1e6:.1f}M chars ({time.time() - start:.0f}s)", flush=True)

    stats = {"name": name, "dataset_version": version, "chars": chars, "docs": docs,
             "domain_repeat": domain_repeat,
             "fineweb_rows_read": en_read.get("rows", 0), "sangraha_heldout_shard": HELDOUT_SHARD, "domain_origins": sorted(DOMAIN_ORIGINS),
             "attribution": {k: ATTRIBUTION[k] for k in chars}, "seconds": round(time.time() - start)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="tok-v0")
    ap.add_argument("--en-mchars", type=float, default=100)
    ap.add_argument("--hi-mchars", type=float, default=60)
    ap.add_argument("--hinglish-mchars", type=float, default=30)
    ap.add_argument("--domain-repeat", type=int, default=5)
    ap.add_argument("--version", default="bsb-v0")
    args = ap.parse_args(argv)
    with RunLog("pretrain-corpus", args.name, config=vars(args), dataset=args.version) as log:
        stats = build(args.name, args.en_mchars, args.hi_mchars, args.hinglish_mchars, args.domain_repeat,
                      args.version)
        log.set(chars=stats["chars"], docs=stats["docs"], total_chars=sum(stats["chars"].values()))
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    # The Hugging Face streaming reader leaves non-daemon background threads behind, which kept
    # both corpus builds alive for hours after their output was complete. Everything is written
    # and flushed by now, so leave without waiting for them.
    sys.stdout.flush()
    os._exit(code)
