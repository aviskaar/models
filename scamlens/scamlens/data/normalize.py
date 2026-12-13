"""Text normalisation and masking shared by every data source (doc 03 section 4, doc 06b).

Every source is masked the same way. IMC 2025 arrives with its own mask tags
(<URL>, <PHONE_NUMBER>, ...); other sources arrive raw. If only one source had
mask tokens, a model could learn "<URL> means scam dataset" instead of
anything about scams, so both are mapped onto one vocabulary:

    <URL>  <PHONE>  <EMAIL>  <ACCT>  <DATE>  <NUM>

IMC's entity tags are mapped onto this vocabulary or removed (see _IMC_TAGS).
Any tag that only one source used would be a source marker, not a scam signal.

URLs are masked completely for now because IMC has already dropped the domains.
Keeping defanged domains as evidence (doc 06) needs a source that still has them.
"""

from __future__ import annotations

import re
import unicodedata

import ftfy

# IMC's tags come from an automatic entity detector. Words it tagged as names,
# places or nationalities are removed (no other source has an equivalent);
# the many ID-number tags (often wrong: US driver's licences in Indian SMS)
# are just numbers; card and bank-account tags become <ACCT>.
_IMC_TAGS = {
    "URL": " <URL> ", "IP_ADDRESS": " <URL> ",
    "PHONE_NUMBER": " <PHONE> ",
    "DATE_TIME": " <DATE> ",
    "EMAIL": " <EMAIL> ", "EMAIL_ADDRESS": " <EMAIL> ",
    "CREDIT_CARD": " <ACCT> ", "IBAN_CODE": " <ACCT> ", "US_BANK_NUMBER": " <ACCT> ", "CRYPTO": " <ACCT> ",
    "NAMED_ENTITY": " ", "LOCATION": " ", "NRP": " ",
}
_IMC_TAG = re.compile(r"<([A-Z][A-Z_]{1,30})>")
_OUR_TAGS = {"URL", "PHONE", "EMAIL", "ACCT", "DATE", "NUM"}

_URL = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+"
    r"|\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:com|in|ly|co|net|org|me|link|info|xyz|top|site|io|gl|gd|example)"
    r"(?:/\S*)?"
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
# Masked or partial account/card numbers: XX4417, xxxx1234, A/c no. 123456789
_ACCT = re.compile(r"(?i)\b(?:x{2,}|\*{2,})\d{2,}\b|(\ba/?c\.?\s*(?:no\.?)?\s*)[x*\d]{4,}\b")
# Indian mobiles (+91 optional), toll-free 1800 numbers, and any other 10+ digit run
_PHONE = re.compile(r"(?:\+?91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b|\b1800[\s-]?\d{3}[\s-]?\d{3,4}\b|\b\d{10,}\b")
_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b")
# OTPs, PINs, reference and card-tail numbers: standalone 4-8 digit runs. Amounts with
# separators (12,000 / 499.00) and short numbers are kept.
_NUM = re.compile(r"(?<![\d,.])\b\d{4,8}\b(?![,.]\d)")
_SPACE = re.compile(r"\s+")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# Other Indian scripts that show up in the data (Tamil, Telugu, Bengali, Kannada).
_SCRIPTS = {"ta": re.compile("[஀-௿]"), "te": re.compile("[ఀ-౿]"),
            "bn": re.compile("[ঀ-৿]"), "kn": re.compile("[ಀ-೿]")}
_LATIN = re.compile(r"[A-Za-z]")


def normalize_text(text: str) -> str:
    text = ftfy.fix_text(str(text))
    text = unicodedata.normalize("NFC", text)
    text = _IMC_TAG.sub(lambda m: _IMC_TAGS.get(m.group(1), f" <{m.group(1)}> " if m.group(1) in _OUR_TAGS
                                                   else " <NUM> "), text)
    text = _EMAIL.sub(" <EMAIL> ", text)
    text = _URL.sub(" <URL> ", text)
    text = _ACCT.sub(lambda m: f"{m.group(1) or ' '}<ACCT> ", text)  # keep the "a/c" prefix
    text = _PHONE.sub(" <PHONE> ", text)
    text = _DATE.sub(" <DATE> ", text)
    text = _NUM.sub(" <NUM> ", text)
    return _SPACE.sub(" ", text).strip()


# Function words for telling romanised Indian languages from English. Words that are also
# common English words ("me", "to", "so", "par", "the") are left out on purpose.
_ROMAN_WORDS = {
    "hi-Latn": {"hai", "hain", "ka", "ki", "ke", "ko", "se", "mein", "aap", "aapka", "apka", "aapke", "apke",
                "aapki", "apki", "karo", "karein", "karen", "kare", "kar", "nahi", "nahin", "nhi", "kya", "hoga",
                "jayega", "jaega", "jaayega", "yeh", "ye", "woh", "wo", "tum", "tumhara", "mera", "meri", "mere",
                "bhi", "abhi", "jaldi", "karna", "raha", "rahi", "rahe", "hua", "hui", "gaya", "gayi", "liye",
                "aur", "ji", "bhai", "bhaiya", "didi", "kuch", "sab", "bahut", "kaise", "kyun", "wala", "wali",
                "paisa", "paise", "rupaye", "turant", "kripya", "dijiye", "kijiye", "batao", "bata", "mat", "toh",
                "haan", "accha", "acha", "theek", "thik", "hum", "humara", "uska", "iska", "aaj", "agar", "lekin",
                "pe", "dwara", "hamare", "apna", "apne", "diya", "liya", "milega", "jama", "band", "chahiye"},
    "te-Latn": {"chala", "cheyandi", "lo", "mana", "meeru", "mee", "ee", "avthundi", "kavala", "undi", "ledu",
                "cheyyandi", "meeku", "andi", "ivvandi", "chesi", "ekkada"},
    "ta-Latn": {"unga", "ungal", "ungaluku", "irukku", "pannunga", "illa", "enna", "vanakkam", "naan", "neenga",
                "ungalukku", "seyyunga", "panna", "varum", "pannalam", "pannanum", "ku", "kku", "da", "vaanga",
                "ille", "inniku", "kulla", "aagidum", "aagum"},
    "bn-Latn": {"apnar", "aapnar", "apni", "aapni", "amar", "ami", "korun", "er", "jonno", "theke", "kore", "hobe",
                "ache", "ebong", "apnake", "paben", "taka", "kaj", "ekta", "holo", "jodi", "kono", "bhul", "thake",
                "hoyeche", "korte"},
    "mr-Latn": {"tumcha", "tumchi", "tumche", "aahe", "ahe", "kara", "ani", "mi", "tumhi", "chya", "zala", "zali",
                "karave", "aapla", "tumhala", "lagel", "asel", "karu", "shakta", "shakata", "cha", "chi", "che",
                "tumhe", "nako", "kay"},
}
_ENGLISH_WORDS = {"the", "and", "your", "you", "is", "are", "for", "with", "this", "that", "will", "has", "have",
                  "please", "from", "our", "we", "of", "to", "be", "on", "at", "it", "an", "a", "in", "by", "can",
                  "not", "if", "or", "my", "i", "was", "been"}
_WORD = re.compile(r"[a-z]+")


def latin_language(text: str, declared: str | None) -> str:
    """Language of a Latin-script message, from its words rather than from the source's label.

    Sources declare the language they asked for or assumed (Ridham115 tags English rows as
    Hinglish; IMC tags romanised Hindi as English). A romanised language is kept only when
    at least two distinct function words of it appear and make up a fair share of the text;
    otherwise the message is English.
    """
    words = _WORD.findall(text.casefold())
    if not words:
        return declared or "en"
    english = sum(w in _ENGLISH_WORDS for w in words) / len(words)
    candidates = [declared] if declared in _ROMAN_WORDS else []
    candidates += [lang for lang in _ROMAN_WORDS if lang not in candidates]
    for lang in candidates:
        found = [w for w in words if w in _ROMAN_WORDS[lang]]
        if len(set(found)) >= 2 and len(found) / len(words) >= 0.05 and len(found) / len(words) >= english / 3:
            return lang
    return "en"


def script_language(text: str, declared: str | None = None) -> str:
    """BCP 47 tag from the text itself.

    Devanagari script is `hi`. For Latin script the words decide (latin_language), whatever
    the source declared, so a message tagged Hinglish that is really English, or tagged
    English that is really Hinglish, lands in the right slice.
    """
    latin = len(_LATIN.findall(text))
    # Hindi written in Devanagari is usually mixed with English words ("आपका account hold पर"), so
    # a quarter of the letters in an Indian script is enough, and so is any run of five or more:
    # English text does not contain Devanagari or Tamil script by accident.
    native = {"hi": len(_DEVANAGARI.findall(text))} | {k: len(p.findall(text)) for k, p in _SCRIPTS.items()}
    lang, count = max(native.items(), key=lambda kv: kv[1])
    if count >= 5 or (count and count >= 0.25 * (count + latin)):
        return lang
    return latin_language(text, declared)
