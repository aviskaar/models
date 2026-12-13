"""Build the per-part held-out set for scoring a Zorp pretrain (and a seen-in-training twin).

    python -m scamlens.pretrain.heldout --corpus pt-v0 --name eval-v0

Zorp holds out the tail of the token stream, and pt-v0 is written domain,
Hindi, Hinglish, English in that order, so its validation loss is English
only. This builds text the model never trained on for every part:

  en        documents inside the held-out tail (checked by token count)
  hi        Sangraha documents from a shard the corpus never read, normalised
  hinglish  more of the same shard, romanised the way the corpus was
  sms       BharatScamBench validation messages, minus any whose text is in
            the corpus (reported), tagged with language, label and source

and, as split=seen, the same number of documents of each part that the
model did train on. The gap between the two is how much of the loss is
memorisation. Long documents are cut to --max-chars so no part is scored
on a few huge documents.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scamlens.data.importers import origin
from scamlens.data.normalize import normalize_text
from scamlens.eval.data import load
from scamlens.paths import data_root
from scamlens.pretrain.corpus import HELDOUT_SHARD, MIN_DOC_CHARS
from scamlens.pretrain.romanize import casual_romanize
from scamlens.runlog import RunLog

UNUSED_SHARD = HELDOUT_SHARD  # pt-v0 read data-0 and part of data-1; later corpora skip it


def _corpus(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _english_tail(docs: list[dict], tokenizer, val_tokens: int, n: int) -> list[str]:
    """English documents that lie wholly inside the stream's held-out tail."""
    out, used = [], 0
    for d in reversed(docs):
        used += len(tokenizer.encode(d["text"]).ids) + 1  # +1 for the <|endoftext|> after it
        if used > val_tokens:
            break
        out.append(d["text"])
        if len(out) == n:
            break
    return out


def _sangraha(n: int, seed: int) -> tuple[list[str], list[str]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    path = hf_hub_download("ai4bharat/sangraha", UNUSED_SHARD, repo_type="dataset")
    hi, hinglish = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["text"]):
        for raw in batch.column("text").to_pylist():
            if not raw or len(raw) < MIN_DOC_CHARS:
                continue
            text = normalize_text(raw)
            if len(hi) <= len(hinglish):
                hi.append(text)
            else:
                hinglish.append(casual_romanize(text, rng))
            if len(hi) >= n and len(hinglish) >= n:
                return hi[:n], hinglish[:n]
    return hi, hinglish


def build(corpus: str, name: str, n: int, max_chars: int, version: str, seed: int = 0,
          run_name: str = "zorp-sanity-20m") -> dict:
    from tokenizers import Tokenizer

    root = data_root() / "pretrain"
    docs = _corpus(root / corpus / "corpus.jsonl")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer-v0" / "tokenizer.json"))
    # The run whose held-out tail decides which English documents count as unseen.
    run = json.loads((data_root() / "runs" / run_name / "events.jsonl").open().readline())
    val_tokens = run["val_tokens"]
    by_part: dict[str, list[str]] = {}
    for d in docs:
        by_part.setdefault(d["part"], []).append(d["text"])

    rows = []

    def add(texts, part, split, **extra):
        for t in texts:
            rows.append({"text": t[:max_chars], "part": part, "split": split, **extra})

    add(_english_tail(docs, tokenizer, val_tokens, n), "en", "heldout")
    add(by_part["en"][:n], "en", "seen")
    hi, hinglish = _sangraha(n, seed)
    add(hi, "hi", "heldout")
    add(hinglish, "hinglish", "heldout")
    add(by_part["hi"][:n], "hi", "seen")
    add(by_part["hinglish"][:n], "hinglish", "seen")

    seen_sms = set(by_part["domain"])
    _, val = load(version)
    dropped = 0
    for r in val.records:
        if r["content"] in seen_sms:
            dropped += 1
            continue
        rows.append({"text": r["content"], "part": "sms", "split": "heldout", "language": r["language"],
                     "label": r["label"], "source": origin(r)})
    unique_seen = list(dict.fromkeys(by_part["domain"]))
    add(random.Random(seed).sample(unique_seen, min(len(unique_seen), 2 * n)), "sms", "seen")

    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "heldout.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{row['part']}/{row['split']}"
        counts[key] = counts.get(key, 0) + 1
    stats = {"corpus": corpus, "version": version, "max_chars": max_chars, "rows": counts,
             "sms_dropped_in_corpus": dropped, "val_tokens": val_tokens, "run": run_name, "unused_shard": UNUSED_SHARD}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default="pt-v0")
    ap.add_argument("--name", default="eval-v0")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--version", default="bsb-v2")
    ap.add_argument("--run", default="zorp-sanity-20m", help="run directory whose init event gives val_tokens")
    args = ap.parse_args(argv)
    with RunLog("pretrain-heldout", args.name, config=vars(args), dataset=args.version) as log:
        stats = build(args.corpus, args.name, args.n, args.max_chars, args.version, run_name=args.run)
        log.set(**stats)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
