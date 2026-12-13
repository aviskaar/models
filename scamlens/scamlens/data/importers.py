"""Import public datasets into BharatScamBench records (tasks B1-B3, doc 06b).

Each importer reads a raw download under paths.raw_dir() and yields records
without a split; build.py assigns splits. Labels are mapped conservatively:
a row is dropped rather than guessed when its source label doesn't mean
"fraud" or "legitimate" in our sense (e.g. marketing "spam").
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from datetime import date
from pathlib import Path
from typing import Iterator

import pandas as pd

from scamlens.core.contracts import SCHEMA_VERSION
from scamlens.data import adversarial
from scamlens.data.normalize import normalize_text, script_language

IMPORT_DATE = date.today().isoformat()

# Brands whose impersonation marks a message as India-linked even when the
# reporting network isn't Indian (doc 06b: ~8,236 India-linked rows).
INDIAN_ENTITIES = {
    "State Bank of India", "Paytm", "HDFC Bank", "Airtel", "electricity office", "Kotak Mahindra Bank",
    "Jio", "ICICI Bank", "Axis Bank", "Punjab National Bank", "Bank of Baroda", "Canara Bank",
    "PhonePe", "Google Pay", "Aadhaar", "Income Tax Department", "BSNL", "Vodafone Idea", "India Post",
    "Union Bank of India", "Yes Bank", "IndusInd Bank", "Bank of India", "IDFC First Bank",
}

# IMC scam_type -> our taxonomy. IMC "spam" (marketing) is dropped; "telecom"
# (SIM-KYC threats) and "others" have no matching category and go to
# social_engineering, so C.category trained on IMC is coarse. C.verdict is
# what these rows are good for.
IMC_CATEGORY = {
    "banking": "banking_impersonation",
    "government": "government_impersonation",
    "delivery": "delivery_parcel_scam",
    "telecom": "social_engineering",
    "others": "social_engineering",
    "wrong number": "social_engineering",
}
IMC_SENDER = {"phone number": "mobile_number", "alphanumeric": "dlt_header", "email": "email"}

RIDHAM_CATEGORY = {
    "fake_kyc": "banking_impersonation",
    "lottery": "social_engineering",
    "courier_customs": "delivery_parcel_scam",
    "job_offer": "employment_scam",
    "electricity_bill": "government_impersonation",
    "loan_offer": "social_engineering",
    "fake_bank_otp": "otp_credential_theft",
}
RIDHAM_LANG = {"hinglish": "hi-Latn", "en": "en", "hi": "hi", "ta_en": "ta-Latn", "te_en": "te-Latn",
               "bn_en": "bn-Latn", "mr_en": "mr-Latn"}


def _rid(source: str, text: str) -> str:
    return f"bsb-{source}-{hashlib.sha1(text.encode()).hexdigest()[:12]}"


def _signal(lure: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", lure.strip().lower()).strip("_")


def _record(*, source_key: str, text: str, language: str, label: str, category: str, dataset: str,
            source: str, label_source: str, license: str, modality: str = "unknown",
            sender_type: str = "unknown", signals: list[str] | None = None,
            collected: str | None = None, campaign_id: str | None = None) -> dict | None:
    content = normalize_text(text)
    if len(content) < 8:
        return None
    signals = sorted({s for s in (signals or []) if re.fullmatch(r"[a-z][a-z0-9_]*", s)})
    return {
        "schema_version": SCHEMA_VERSION,
        "id": _rid(source_key, content),
        "content": content,
        "sender": {"type": sender_type, "header": None},
        "modality": modality,
        "language": script_language(content, language),
        "label": label,
        "category": category,
        "attacker_intent": None,
        "manipulation_signals": signals,
        "evidence_spans": [],
        "provenance": {
            "source": source, "dataset": dataset if source == "public_dataset" else None,
            "derived_from": None, "label_source": label_source, "prelabel_models": [],
            "annotators": [], "human_reviewed": False, "blind_review": False,
        },
        "annotation_confidence": None,
        "collection_date": collected or IMPORT_DATE,
        "license": license,
        "consent_status": "not_required",
        "privacy_review": "pending",
        "split": "train",
        "campaign_id": campaign_id,
    }


def _report_date(value) -> str | None:
    """IMC report times come in dozens of formats, mostly day-first. Unparseable or
    implausible dates (outside 2015 to today) return None."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        when = pd.to_datetime(str(value), errors="coerce", dayfirst=True, format="mixed")
    if pd.isna(when) or not (2015 <= when.year and when.date() <= date.today()):
        return None
    return when.date().isoformat()


def import_imc2025(raw: Path) -> Iterator[dict]:
    """IMC 2025 'Fishing for Smishing' (CC BY 4.0): India-linked real scam SMS."""
    df = pd.read_csv(raw / "imc2025" / "dataset" / "final_dataset_output.csv")
    india = (df.original_network_country == "IND") | df.named_entity.isin(INDIAN_ENTITIES)
    df = df[india & (df.scam_type != "spam")]
    for row in df.itertuples():
        when = _report_date(row.time)
        lang = {"English": "en", "Hindi": "hi"}.get(row.language, "en")
        lures = str(row.lure_principles).split(",") if isinstance(row.lure_principles, str) else []
        rec = _record(
            source_key="imc", text=row.text, language=lang, label="fraudulent",
            category=IMC_CATEGORY.get(row.scam_type, "social_engineering"),
            dataset="imc2025-fishing-for-smishing", source="public_dataset", label_source="source_dataset",
            license="CC-BY-4.0", modality="sms", sender_type=IMC_SENDER.get(row.sender_id, "unknown"),
            signals=[_signal(lure) for lure in lures],
            collected=when,
        )
        if rec:
            yield rec


def import_carnageiron(raw: Path) -> Iterator[dict]:
    """scam-ham-india (Apache-2.0). Only `ham` rows are used.

    Its `spam` label mixes legitimate marketing with real scams and needs
    per-row relabelling by a person (task B2), so those rows are skipped.
    """
    df = pd.read_csv(raw / "carnageiron" / "scam_hum_india.csv")
    for row in df[df.label == "ham"].itertuples():
        rec = _record(source_key="cgi", text=row.text, language="en", label="legitimate",
                      category="legitimate", dataset="carnageiron-scam-ham-india", source="public_dataset",
                      label_source="source_dataset", license="Apache-2.0")
        if rec:
            yield rec


def import_uci(raw: Path) -> Iterator[dict]:
    """UCI SMS Spam Collection (CC BY 4.0). Only `ham` rows: its spam is premium-rate marketing."""
    df = pd.read_csv(raw / "uci" / "SMSSpamCollection", sep="\t", header=None, names=["label", "text"],
                     quoting=3)
    for row in df[df.label == "ham"].itertuples():
        rec = _record(source_key="uci", text=row.text, language="en", label="legitimate",
                      category="legitimate", dataset="uci-sms-spam", source="public_dataset",
                      label_source="source_dataset", license="CC-BY-4.0", modality="sms")
        if rec:
            yield rec


def import_ridham115(raw: Path) -> Iterator[dict]:
    """indian-scam-sms-synthetic-audited (CC BY 4.0). Synthetic, training only.

    Rows whose label was flipped by the audit are dropped: their label was
    decided after generation, not set in code (decision D6).
    """
    df = pd.read_csv(raw / "ridham115" / "data" / "synthetic_audited.csv")
    for row in df[df.audit_action != "flip"].itertuples():
        scam = row.label == "scam"
        rec = _record(
            source_key="rdm", text=row.text, language=RIDHAM_LANG.get(row.language, "en"),
            label="fraudulent" if scam else "legitimate",
            category=RIDHAM_CATEGORY.get(row.scam_type, "social_engineering") if scam else "legitimate",
            dataset=None, source="synthetic", label_source="set_in_code", license="CC-BY-4.0",
        )
        if rec:
            yield rec


def import_adversarial(raw: Path) -> Iterator[dict]:
    """Our own template-generated adversarial set (scamlens.data.adversarial). Labels set in code."""
    for t, text in adversarial.generate():
        rec = _record(source_key="adv", text=text, language=t.language, label=t.label, category=t.category,
                      dataset=None, source="synthetic", label_source="set_in_code", license="MIT",
                      modality="sms", sender_type=t.sender, campaign_id=f"adv-{t.tid}")
        if rec:
            yield rec


def import_generated(raw: Path) -> Iterator[dict]:
    """LLM-generated rows (scamlens.data.generate). Label and category come from the grid cell, set in code.

    Rows from every collected batch are read. Their license marks them as Claude output, which
    stays out of the MIT Track B model until task A4 is resolved.
    """
    from scamlens.data.generate import LICENSE

    for path in sorted((raw / "generated").glob("*.jsonl")) if (raw / "generated").is_dir() else []:
        for line in path.open(encoding="utf-8"):
            cell = json.loads(line)
            category = cell["category"] if cell["label"] == "fraudulent" else "legitimate"
            for text in cell["texts"]:
                rec = _record(source_key="gen", text=text, language=cell["language"], label=cell["label"],
                              category=category, dataset=None, source="synthetic", label_source="set_in_code",
                              license=LICENSE, modality="sms" if cell["channel"] == "sms" else "whatsapp",
                              campaign_id=cell["cell_id"])
                if rec:
                    yield rec


ORIGINS = {"imc": "imc2025", "cgi": "carnageiron", "uci": "uci", "rdm": "synthetic:ridham115",
           "adv": "synthetic:adversarial", "gen": "synthetic:generated"}


def origin(record: dict) -> str:
    """Short name of where a record came from; garbled copies report as 'augmented'."""
    if "-aug-" in record["id"]:
        return "augmented"
    return ORIGINS[record["id"].split("-")[1]]


IMPORTERS = {
    "imc2025": import_imc2025,
    "carnageiron": import_carnageiron,
    "uci": import_uci,
    "ridham115": import_ridham115,
    "adversarial": import_adversarial,
    "generated": import_generated,
}
