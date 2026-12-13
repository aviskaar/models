import pytest

from scamlens.core import (
    CalibrationInfo,
    Category,
    ChoiceQuery,
    ChoiceResult,
    ContractError,
    DecisionModel,
    FRAUD_CATEGORIES,
    NoulQuery,
    NoulResult,
    ScoreQuery,
    ScoreResult,
    ScoreTarget,
)
from scamlens.core.contracts import choice_batch

URGENCY = ScoreTarget(
    name="urgency",
    definition="How strongly the message pressures the reader to act immediately.",
    anchors=((0.0, "no time pressure"), (1.0, "explicit deadline with a threatened consequence")),
)


def test_choice_appends_unknown_by_default():
    q = ChoiceQuery("Which category?", ("banking_impersonation", "upi_payment_fraud"))
    assert q.alternatives[-1] == "unknown"
    assert len(q.alternatives) == 3


def test_choice_does_not_duplicate_unknown_or_add_it_when_disabled():
    assert ChoiceQuery("q", ("a", "unknown")).alternatives == ("a", "unknown")
    assert ChoiceQuery("q", ("a", "b"), include_unknown=False).alternatives == ("a", "b")


@pytest.mark.parametrize("alts", [(), ("a",), ("a", "a"), ("a", " ")])
def test_choice_rejects_bad_alternatives(alts):
    with pytest.raises(ContractError):
        ChoiceQuery("q", alts, include_unknown=False)


def test_choice_result_distribution_and_selection():
    q = ChoiceQuery("q", ("a", "b"))
    r = ChoiceResult(q, (0.7, 0.2, 0.1))
    assert r.selected == "a"
    assert r.confidence == pytest.approx(0.7)
    assert r.distribution == {"a": 0.7, "b": 0.2, "unknown": 0.1}


def test_choice_result_abstain_selects_nothing():
    r = ChoiceResult(ChoiceQuery("q", ("a", "b")), (0.4, 0.35, 0.25), abstain=True)
    assert r.selected is None


@pytest.mark.parametrize("probs", [(0.5, 0.5), (0.5, 0.4, 0.2), (1.2, -0.1, -0.1), (float("nan"), 0.5, 0.5)])
def test_choice_result_rejects_invalid_distributions(probs):
    with pytest.raises(ContractError):
        ChoiceResult(ChoiceQuery("q", ("a", "b")), probs)


def test_score_requires_documented_target():
    with pytest.raises(ContractError):
        ScoreTarget(name="urgency", definition="")
    with pytest.raises(ContractError):
        ScoreTarget(name="x", definition="d", low=1.0, high=1.0)
    with pytest.raises(ContractError):
        ScoreTarget(name="x", definition="d", anchors=((2.0, "too high"),))


def test_score_value_must_be_in_target_range():
    q = ScoreQuery("How urgent is this?", URGENCY)
    assert ScoreResult(q, 0.8).value == 0.8
    with pytest.raises(ContractError):
        ScoreResult(q, 1.5)


def test_noul_probabilities_sum_to_one():
    r = NoulResult(NoulQuery("Is it asking for an OTP?"), 0.83)
    assert r.p_yes + r.p_no == pytest.approx(1.0)
    with pytest.raises(ContractError):
        NoulResult(NoulQuery("q"), 1.01)


def test_calibration_info_consistency():
    CalibrationInfo(calibrated=True, method="temperature", calibration_set="bsb-val-0.1", ece=0.04)
    with pytest.raises(ContractError):
        CalibrationInfo(calibrated=True)
    with pytest.raises(ContractError):
        CalibrationInfo(calibrated=False, method="isotonic")
    with pytest.raises(ContractError):
        CalibrationInfo(calibrated=True, method="platt", ece=0.05)  # ece without its eval set


def test_empty_question_rejected():
    with pytest.raises(ContractError):
        NoulQuery("  ")


def test_taxonomy_has_twelve_categories_ten_fraud():
    assert len(Category) == 12
    assert len(FRAUD_CATEGORIES) == 10


class _StubModel:
    """Minimal DecisionModel used only to check the protocol shape."""

    def __init__(self):
        self.encode_calls = 0

    def encode(self, text):
        self.encode_calls += 1
        return text

    def choice(self, rep, query):
        n = len(query.alternatives)
        return ChoiceResult(query, tuple([1.0 / n] * n))

    def score(self, rep, query):
        return ScoreResult(query, query.target.low)

    def noul(self, rep, query):
        return NoulResult(query, 0.5)


def test_stub_satisfies_protocol_and_batch_encodes_once():
    model = _StubModel()
    assert isinstance(model, DecisionModel)
    results = choice_batch(model, "msg", [ChoiceQuery("q1", ("a", "b")), ChoiceQuery("q2", ("c", "d"))])
    assert len(results) == 2
    assert model.encode_calls == 1
