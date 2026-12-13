"""Casual romanisation of Devanagari Hindi, for the Hinglish part of the pretraining corpus.

No permissively licensed corpus of real Hinglish exists at scale (Sangraha's
romanised Hindi is translated Wikipedia, which brings share-alike terms), so
the corpus romanises Sangraha's verified Hindi itself. Formal schemes produce
"aapakaa khaataa"; people type "aapka khata". This converts through
Harvard-Kyoto and then applies the rules casual typing follows:

- the inherent vowel is dropped at the end of a word and between consonants
  where Hindi drops it in speech (schwa deletion, approximated);
- long vowels are usually written short (aa -> a, ii -> i, uu -> u), sometimes doubled;
- retroflex and dental letters merge (T/t, D/d, N/n), sh/s merge, v is often w;
- nasalisation becomes n.

It is an approximation of how people write, not a transliteration standard.
The real Hinglish in the in-domain slice (generated and template messages) is
what shows the model actual usage.
"""

from __future__ import annotations

import random
import re

from indic_transliteration import sanscript

# Harvard-Kyoto single letters -> casual Latin. Order matters: longest first.
_HK_TO_CASUAL = [
    ("RRi", "ri"), ("R", "ri"), ("lRi", "li"),
    ("ai", "ai"), ("au", "au"),
    ("kh", "kh"), ("gh", "gh"), ("ch", "chh"), ("jh", "jh"), ("Th", "th"), ("Dh", "dh"),
    ("th", "th"), ("dh", "dh"), ("ph", "ph"), ("bh", "bh"),
    ("G", "n"), ("J", "n"), ("T", "t"), ("D", "d"), ("N", "n"), ("c", "ch"),
    ("z", "sh"), ("S", "sh"), ("M", "n"), ("H", "h"), (".", ""),
]


_HK_V = "aAiIuUeEoO"  # Harvard-Kyoto vowel letters (E = ai, O = au are handled as digraphs below)


def _casual_word(hk: str, rng: random.Random) -> str:
    out = hk.replace("~", "n")  # candrabindu
    # Schwa deletion on the Harvard-Kyoto form, before long vowels are shortened, so only the
    # inherent short 'a' can go: at the end of a word after a consonant (kamala -> kamal), and
    # in the context Hindi drops it in speech, vowel-consonant _ consonant-vowel (sarakAra -> sarkAr).
    if len(out) >= 3 and out.endswith("a") and out[-2] not in _HK_V:
        out = out[:-1]
    out = re.sub(rf"(?<=[{_HK_V}][^{_HK_V}\W])a(?=[^{_HK_V}\W][{_HK_V}])", "", out, count=1)
    # Long vowels: mostly short, sometimes doubled the way people stress them.
    for long, short, doubled in (("A", "a", "aa"), ("I", "i", "ee"), ("U", "u", "oo")):
        out = re.sub(long, lambda _: doubled if rng.random() < 0.25 else short, out)
    for a, b in _HK_TO_CASUAL:
        out = out.replace(a, b)
    if rng.random() < 0.4:
        out = out.replace("v", "w")
    return out


_DEVA_WORD = re.compile(r"[ऀ-ॿ]+")


def casual_romanize(text: str, rng: random.Random) -> str:
    """Romanise every Devanagari word in `text`; Latin text, digits and mask tokens pass through."""
    def word(m: re.Match) -> str:
        hk = sanscript.transliterate(m.group(0), sanscript.DEVANAGARI, sanscript.HK)
        return _casual_word(hk, rng)
    text = text.replace("।", ".").replace("॥", ".")
    return _DEVA_WORD.sub(word, text)
