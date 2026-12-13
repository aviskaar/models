import random

import pytest

from scamlens.bench import validate_record
from scamlens.data import adversarial
from scamlens.data.augment import OPS, garble
from scamlens.data.generate import Cell, cells
from scamlens.data.importers import _record
from scamlens.data.normalize import normalize_text, script_language


@pytest.mark.parametrize("raw, expected", [
    ("OTP 482913 for Rs 12,000 at Amazon", "OTP <NUM> for Rs 12,000 at Amazon"),
    ("call +91 98765 43210 or 1800 425 3800", "call <PHONE> or <PHONE>"),
    ("visit https://x.example/a?b=1 now", "visit <URL> now"),
    ("go to sbi-kyc.in today", "go to <URL> today"),
    ("claim at amzn-reward.example now", "claim at <URL> now"),
    ("mail me at a.b@c.com", "mail me at <EMAIL>"),
    ("debited from a/c XX4417", "debited from a/c <ACCT>"),
    ("due 15-12-2026", "due <DATE>"),
    # IMC entity tags: names/places removed, ID numbers become <NUM>, our own tags kept
    ("Dear <NAMED_ENTITY> pay <US_DRIVER_LICENSE> at <LOCATION> <URL>", "Dear pay <NUM> at <URL>"),
    ("<PHONE_NUMBER> on <DATE_TIME>", "<PHONE> on <DATE>"),
])
def test_normalize_masks_consistently(raw, expected):
    assert normalize_text(raw) == expected


def test_normalize_keeps_amounts():
    assert "12,000" in normalize_text("Rs 12,000 credited") and "499.00" in normalize_text("Rs 499.00")


@pytest.mark.parametrize("text, declared, expected", [
    ("आपका खाता बंद", None, "hi"),
    ("aapka account band ho jayega", "hi", "hi-Latn"),
    ("आपका खाता", "hi", "hi"),
    ("hello there", None, "en"),
    # Spot-check rows 27, 29, 30: declared Hinglish, actually English
    ("Final Warning from Reserve Bank of India guidelines: Your bank accounts are flagged for suspicious "
     "activity. Complete mandatory re-KYC within 1 hour to prevent freezing.", "hi-Latn", "en"),
    ("Rs. 1,200.00 debit from your Axis Bank account **** <NUM> at 14:32. Transaction reference: AXB20230926.",
     "hi-Latn", "en"),
    ("Your order from Nykaa (Order No: NYK- <NUM> -58) is on its way. OTP to present: <NUM> .", "hi-Latn", "en"),
    # Real Hinglish stays Hinglish, and Hinglish declared as English moves
    ("aapka packet customs me atka hai, abhi 3,105 INR pay karo: <URL>", "hi-Latn", "hi-Latn"),
    ("Dear customer aapka HDFC account aaj band ho jayega. KYC update karein turant", "en", "hi-Latn"),
    # Romanised Telugu and Bengali are kept; English declared as Telugu is not
    ("Emergency financial help kavala? Ekkada veltharu, mana app dwara 5 mins lo Rs 45,000 credit avthundi.",
     "te-Latn", "te-Latn"),
    ("Apni ekta part-time job offer peyechhen. Amar sathe WhatsApp e contact korun", "bn-Latn", "bn-Latn"),
    ("Your loan of Rs 45,000 is approved. Install the app to receive it.", "te-Latn", "en"),
    # Singapore-English chat from UCI is not mistaken for Hinglish
    ("Yup having my lunch buffet now.. U eat already?", "en", "en"),
    ("Ok lar... Joking wif u oni...", "en", "en"),
    # Cases the first version got wrong
    ("Dear user, aapka ICICI Credit Card statement Rs.15,980.00 due hai. Pay by 05 Oct to avoid late fee.",
     "hi-Latn", "hi-Latn"),
    ("Ji, आपका Punjab National Bank account hold पर डाल दिया गया है। 24 घंटे के अंदर KYC update नहीं किया तो",
     "hi-Latn", "hi"),
    ("Vellaiku ஆள் தேவை! Daily 500 earn pannalam. Part time work from home.", "ta-Latn", "ta"),
    ("Hi! Tumchi parcel delivery success zali ahe. Hope tumhe product avadla asel.", "mr-Latn", "mr-Latn"),
])
def test_script_language(text, declared, expected):
    assert script_language(text, declared) == expected


@pytest.mark.parametrize("op", sorted(OPS))
def test_garble_ops_never_touch_mask_tokens(op):
    text = "Dear customer <URL> pay <NUM> now <PHONE>"
    for seed in range(20):
        out = OPS[op](text, random.Random(seed))
        for tag in ("<URL>", "<NUM>", "<PHONE>"):
            assert tag in out


def _rec(label="fraudulent"):
    return _record(source_key="adv", text="Dear customer your account is blocked, update at sbi-kyc.in",
                   language="en", label=label, category="banking_impersonation" if label == "fraudulent"
                   else "legitimate", dataset=None, source="synthetic", label_source="set_in_code",
                   license="MIT", campaign_id="adv-test")


def test_garbled_copy_is_valid_and_inherits_label_and_split():
    parent = _rec()
    parent["split"] = "validation"
    child = garble(parent, random.Random(1))
    assert validate_record(child) == []
    assert child["label"] == parent["label"] and child["split"] == "validation"
    assert child["provenance"]["derived_from"] == parent["id"] and child["id"] != parent["id"]


def test_adversarial_templates_produce_valid_records_with_fixed_labels():
    seen = set()
    for t, text in adversarial.generate(per_template=2):
        rec = _record(source_key="adv", text=text, language=t.language, label=t.label, category=t.category,
                      dataset=None, source="synthetic", label_source="set_in_code", license="MIT",
                      sender_type=t.sender, campaign_id=f"adv-{t.tid}")
        assert validate_record(rec) == [], (t.tid, validate_record(rec))
        seen.add(t.tid)
    assert len(seen) == len(adversarial.TEMPLATES)
    assert len({t.tid for t in adversarial.TEMPLATES}) == len(adversarial.TEMPLATES)


def test_generation_grid_labels_come_from_family_and_ids_are_stable():
    cs = cells(repeats=2)
    assert len(cs) == 10 * 3 * 7 * 2 * 2
    assert all((c.label == "fraudulent") == c.family.startswith("scam") for c in cs)
    assert len({c.custom_id for c in cs}) == len(cs)
    # repeats share a campaign id, so a cell never straddles splits
    a, b = Cell("employment_scam", "hi", "scam_quiet", "sms", 0), Cell("employment_scam", "hi", "scam_quiet", "sms", 1)
    assert a.cell_id == b.cell_id and a.custom_id != b.custom_id


def test_legitimate_rows_never_get_lookalike_letters():
    import random
    from scamlens.data.augment import HOMOGLYPHS
    cyrillic = set(HOMOGLYPHS.values())
    legit = {"id": "x1", "label": "legitimate", "content": "Your parcel is out for delivery. Track it in the app.",
             "evidence_spans": [], "provenance": {"source": "public_dataset", "derived_from": None, "dataset": "d"}}
    scam = dict(legit, id="x2", label="fraudulent")
    rng = random.Random(0)
    for _ in range(300):
        out = garble(legit, rng)
        assert "homoglyphs" not in out["id"] and not cyrillic & set(out["content"])
    assert any("homoglyphs" in garble(scam, rng)["id"] for _ in range(300))
