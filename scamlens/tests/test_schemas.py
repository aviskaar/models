"""Tests for the output contract and BharatScamBench record validators.

All message text here is invented for testing; none of it is a real collected example.
"""

import copy
import json

import pytest

from scamlens.bench import check_files, split_leaks, validate_record
from scamlens.inference import validate_output

MSG = "Dear customer, your account will be blocked today. Update KYC at http://example.test/kyc"


def _output():
    return {
        "schema_version": "0.1",
        "decision": {
            "classification": "suspicious",
            "category": "banking_impersonation",
            "risk_probability": 0.91,
        },
        "calibration": {"calibrated": False, "method": "none"},
        "signals": ["urgency", "account_suspension_threat", "external_kyc_link"],
        "evidence": [
            {"signal": "account_suspension_threat", "start": 15, "end": 50,
             "text": "your account will be blocked today"},
        ],
        "intent": {"primary": "credential_collection"},
        "uncertainty": {"abstain": False},
        "escalation": {"required": True},
    }


def _fix_span(obj, key, text):
    span = obj[key][0]
    span["start"] = text.index(span["text"])
    span["end"] = span["start"] + len(span["text"])


@pytest.fixture
def output():
    out = _output()
    _fix_span(out, "evidence", MSG)
    return out


def test_valid_output_passes(output):
    assert validate_output(output, input_text=MSG) == []


def test_calibration_block_is_required(output):
    # The spec's illustrative section 8 example omits it; v0.1 requires it.
    del output["calibration"]
    assert any("calibration" in e for e in validate_output(output))


def test_fabricated_evidence_is_rejected(output):
    output["evidence"][0]["text"] = "send your OTP now"
    errors = validate_output(output, input_text=MSG)
    assert any("does not match" in e for e in errors)


def test_evidence_signal_must_be_listed(output):
    output["evidence"][0]["signal"] = "otp_request"
    assert any("not in the listed signals" in e for e in validate_output(output, MSG))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda o: o["decision"].update(risk_probability=1.3),
        lambda o: o["decision"].update(category="crypto"),
        lambda o: o.update(extra_field=1),
        lambda o: o.update(schema_version="0.2"),
        lambda o: o["decision"].update(classification="legitimate"),
        lambda o: o["calibration"].update(method="isotonic"),
    ],
)
def test_invalid_outputs_rejected(output, mutate):
    mutate(output)
    assert validate_output(output, MSG) != []


def _record(**overrides):
    rec = {
        "schema_version": "0.1",
        "id": "bsb-0001",
        "content": MSG,
        "sender": {"type": "mobile_number", "header": "+91 98xxx xxx21"},
        "modality": "sms",
        "language": "en",
        "label": "fraudulent",
        "category": "banking_impersonation",
        "attacker_intent": "credential_collection",
        "manipulation_signals": ["account_suspension_threat"],
        "evidence_spans": [
            {"signal": "account_suspension_threat", "start": 0, "end": 1,
             "text": "your account will be blocked today"},
        ],
        "provenance": {
            "source": "collected",
            "dataset": None,
            "label_source": "human",
            "prelabel_models": ["claude-fable-5-2", "claude-opus-5-5"],
            "annotators": ["ann-01"],
            "human_reviewed": True,
            "blind_review": False,
        },
        "annotation_confidence": 0.9,
        "collection_date": "2026-11-30",
        "license": "CC-BY-4.0",
        "consent_status": "not_required",
        "privacy_review": "approved",
        "split": "train",
        "campaign_id": "camp-kyc-block",
    }
    _fix_span(rec, "evidence_spans", rec["content"])
    rec.update(overrides)
    return rec


def test_valid_record_passes():
    assert validate_record(_record()) == []


def test_hinglish_language_tag_allowed():
    assert validate_record(_record(language="hi-Latn")) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"label": "legitimate"},
        {"label": "fraudulent", "category": "unknown"},
        {"language": "Hindi"},
        {"modality": "email"},
        {"id": "0001"},
        {"split": "dev"},
    ],
)
def test_invalid_records_rejected(overrides):
    assert validate_record(_record(**overrides)) != []


def _prov(**kw):
    base = _record()["provenance"]
    base.update(kw)
    return base


@pytest.mark.parametrize(
    "split, provenance, expected",
    [
        # unreviewed model pre-label: fine in train, rejected in any eval split
        ("train", _prov(label_source="model_prelabel", annotators=[], human_reviewed=False), True),
        ("validation", _prov(label_source="model_prelabel", annotators=[], human_reviewed=False), False),
        # test rows must be human-reviewed AND blind
        ("test", _prov(), False),
        ("test", _prov(blind_review=True), True),
        ("unseen_campaign", _prov(blind_review=True), True),
        # synthetic: train or validation, never test; label set in code
        ("train", _prov(source="synthetic", label_source="set_in_code", annotators=[], human_reviewed=False,
                        prelabel_models=[]), True),
        ("test", _prov(source="synthetic", label_source="set_in_code", blind_review=True), False),
        ("train", _prov(source="synthetic", label_source="model_prelabel", annotators=[], human_reviewed=False),
         False),
        # augmented: must name its parent; never in test
        ("train", _prov(source="augmented", derived_from="bsb-0001"), True),
        ("train", _prov(source="augmented"), False),
        ("test", _prov(source="augmented", derived_from="bsb-0001", blind_review=True), False),
        # bookkeeping consistency
        ("train", _prov(human_reviewed=False), False),
        ("train", _prov(source="public_dataset", dataset=None), False),
        ("train", _prov(source="public_dataset", dataset="imc2025-fishing-for-smishing",
                        label_source="source_dataset"), True),
        # public-dataset labels: fine in validation, never in test
        ("validation", _prov(source="public_dataset", dataset="uci-sms-spam", label_source="source_dataset",
                             annotators=[], human_reviewed=False), True),
        ("test", _prov(source="public_dataset", dataset="uci-sms-spam", label_source="source_dataset",
                       annotators=[], human_reviewed=False, blind_review=False), False),
    ],
)
def test_labelling_rules(split, provenance, expected):
    errors = validate_record(_record(split=split, provenance=provenance))
    assert (errors == []) is expected, errors


def test_sender_type_required():
    rec = _record()
    rec["sender"] = {"header": "VM-HDFCBK"}
    assert validate_record(rec) != []


def test_campaign_split_leak_detected():
    a = _record(id="bsb-a", split="train")
    b = _record(id="bsb-b", split="test", content=MSG + " Call 9876543210.", evidence_spans=[])
    assert any("campaign" in leak for leak in split_leaks([a, b]))


def test_near_duplicate_split_leak_detected_across_digit_changes():
    a = _record(id="bsb-a", split="train", campaign_id=None, content="Pay Rs 499 now", evidence_spans=[])
    b = _record(id="bsb-b", split="test", campaign_id=None, content="Pay  Rs 1999 NOW", evidence_spans=[])
    assert any("near-duplicate" in leak for leak in split_leaks([a, b]))


def test_check_files_end_to_end(tmp_path):
    good = _record()
    dup = copy.deepcopy(good)
    path = tmp_path / "pilot.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (good, dup)) + "\n", encoding="utf-8")
    problems = check_files([path])
    assert any("duplicate id" in p for p in problems)
