"""Garbled variants of existing records, for robustness (user request, 30 Nov).

Real messages arrive with typos, OCR errors from screenshots, look-alike
letters from other alphabets (a trick scammers use to dodge filters),
inconsistent Hinglish spelling, odd spacing and emoji. Each augmented row
copies its parent's label and split and names it in `derived_from`.

Augmentation is applied to scam and legitimate rows at the same rate. If only
scams were garbled, "messy text" would itself become a scam signal. The one
exception is look-alike letters: a genuine bank or delivery message never
swaps Latin letters for Cyrillic ones, because that trick exists to slip past
filters. Legitimate copies get every other kind of noise but not that one
(bsb-v3; in v2, 10 of the 17 English legitimate messages the fine-tuned 40M
flagged in two or more seeds were such copies).

Mask tokens such as <URL> are never altered.
"""

from __future__ import annotations

import copy
import random
import re

_TAG = re.compile(r"(<[A-Z]+>)")

OCR_CONFUSIONS = [("o", "0"), ("O", "0"), ("l", "1"), ("I", "l"), ("m", "rn"), ("S", "5"), ("B", "8"),
                  ("e", "c"), ("a", "o"), ("i", "!")]
# Latin -> Cyrillic look-alikes
HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "A": "А", "B": "В",
              "E": "Е", "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т"}
HINGLISH_VARIANTS = {
    "aapka": ["apka", "aapkaa", "apkaa"], "aapke": ["apke", "aapki"], "hai": ["h", "he", "hain"],
    "nahi": ["nhi", "nahin", "nai"], "karein": ["kare", "karo", "kren"], "kar": ["kr"],
    "kripya": ["plz", "please", "kirpya"], "turant": ["turnt", "jaldi"], "account": ["acount", "a/c", "acc"],
    "please": ["plz", "pls", "plese"], "bhej": ["bej", "bhejo"], "abhi": ["abi", "abhie"],
    "dear": ["dr", "deer"], "customer": ["custmer", "cust"], "your": ["ur", "yr"], "you": ["u"],
    "immediately": ["immediatly", "imediately"], "update": ["updte", "upd8"],
}
EMOJI = ["🙏", "⚠️", "🔥", "✅", "‼️", "😊", "👉", "🎉"]


def _on_text(s: str, fn) -> str:
    return "".join(part if _TAG.fullmatch(part) else fn(part) for part in _TAG.split(s))


def typos(s: str, rng: random.Random, rate: float = 0.04) -> str:
    def f(t):
        chars = list(t)
        i = 0
        while i < len(chars) - 1:
            if chars[i].isalpha() and rng.random() < rate:
                op = rng.choice(("swap", "drop", "dup"))
                if op == "swap":
                    chars[i], chars[i + 1] = chars[i + 1], chars[i]
                elif op == "drop":
                    del chars[i]
                else:
                    chars.insert(i, chars[i])
                    i += 1
            i += 1
        return "".join(chars)
    return _on_text(s, f)


def ocr_noise(s: str, rng: random.Random, rate: float = 0.06) -> str:
    def f(t):
        for a, b in OCR_CONFUSIONS:
            t = "".join(b if ch == a and rng.random() < rate else ch for ch in t) if len(a) == 1 else t
        return t.replace("m", "rn") if rng.random() < 0.3 else t
    return _on_text(s, f)


def homoglyphs(s: str, rng: random.Random, rate: float = 0.15) -> str:
    return _on_text(s, lambda t: "".join(HOMOGLYPHS[ch] if ch in HOMOGLYPHS and rng.random() < rate else ch
                                         for ch in t))


def spelling(s: str, rng: random.Random) -> str:
    def f(t):
        return re.sub(r"[A-Za-z]+", lambda m: rng.choice(HINGLISH_VARIANTS[m.group(0).lower()])
                      if m.group(0).lower() in HINGLISH_VARIANTS and rng.random() < 0.6 else m.group(0), t)
    return _on_text(s, f)


def spacing_case(s: str, rng: random.Random) -> str:
    choice = rng.choice(("upper", "lower", "nospace", "extraspace"))
    if choice == "upper":
        return _on_text(s, str.upper)
    if choice == "lower":
        return _on_text(s, str.lower)
    if choice == "nospace":
        return _on_text(s, lambda t: re.sub(r"(?<=\w) (?=\w)", lambda m: "" if rng.random() < 0.3 else " ", t))
    return _on_text(s, lambda t: re.sub(r" ", lambda m: "  " if rng.random() < 0.3 else " ", t))


def emoji_punct(s: str, rng: random.Random) -> str:
    words = s.split(" ")
    for _ in range(rng.randint(1, 3)):
        words.insert(rng.randint(0, len(words)), rng.choice(EMOJI + ["!!!", "...", "??"]))
    return " ".join(words)


OPS = {"typos": typos, "ocr_noise": ocr_noise, "homoglyphs": homoglyphs, "spelling": spelling,
       "spacing_case": spacing_case, "emoji_punct": emoji_punct}


SCAM_ONLY_OPS = {"homoglyphs"}


def garble(record: dict, rng: random.Random) -> dict:
    """One garbled copy of `record` with 1-2 random operations (no look-alike letters on legitimate rows)."""
    allowed = sorted(OPS) if record.get("label") == "fraudulent" else sorted(set(OPS) - SCAM_ONLY_OPS)
    ops = rng.sample(allowed, k=rng.randint(1, 2))
    text = record["content"]
    for name in ops:
        text = OPS[name](text, rng)
    new = copy.deepcopy(record)
    new["content"] = re.sub(r"\s+", " ", text).strip()
    new["id"] = f"{record['id']}-aug-{'-'.join(o.replace('_', '') for o in ops)}"
    new["evidence_spans"] = []  # offsets no longer line up with the garbled text
    p = new["provenance"]
    p.update(source="augmented", derived_from=record["id"], dataset=None)
    return new
