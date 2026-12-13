"""Decision-primitive contracts: Choice, Score, Noul (specs/architecture.md section 4).

These types define what each primitive accepts and returns. They are
model-agnostic: S1-A, S1-B and S1-C must all return these types, so that
evaluation and the Zorp runtime never depend on a particular model.

Invariants are enforced at construction time, so an invalid result cannot
leave the model boundary:

- Choice returns a full probability distribution over the alternatives asked
  about, including an explicit "unknown" alternative by default.
- Score must name a documented target (definition plus range). A bare
  confidence number is not a valid Score.
- Noul stores only P(yes); P(no) is derived, so P(yes) + P(no) = 1 by
  construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence, runtime_checkable

SCHEMA_VERSION = "0.1"
UNKNOWN_ALTERNATIVE = "unknown"
_PROB_TOL = 1e-6

CalibrationMethod = Literal["none", "temperature", "platt", "isotonic"]


class ContractError(ValueError):
    """A primitive query or result violates its contract."""


def _check_probability(name: str, p: float) -> None:
    if not isinstance(p, (int, float)) or math.isnan(p) or not 0.0 <= p <= 1.0:
        raise ContractError(f"{name} must be a probability in [0, 1], got {p!r}")


def _check_question(question: str) -> None:
    if not isinstance(question, str) or not question.strip():
        raise ContractError("question must be a non-empty string")


@dataclass(frozen=True)
class CalibrationInfo:
    """How far a probability can be trusted.

    `calibrated=False` means the number is a raw model output. `ece` is the
    expected calibration error measured on `calibration_set`, if known.
    """

    calibrated: bool = False
    method: CalibrationMethod = "none"
    calibration_set: str | None = None
    ece: float | None = None

    def __post_init__(self) -> None:
        if self.calibrated and self.method == "none":
            raise ContractError("calibrated=True requires a calibration method")
        if not self.calibrated and self.method != "none":
            raise ContractError("a calibration method was given but calibrated=False")
        if self.ece is not None:
            _check_probability("ece", self.ece)
            if self.calibration_set is None:
                raise ContractError("ece requires the calibration_set it was measured on")


# --------------------------------------------------------------------------- Choice


@dataclass(frozen=True)
class ChoiceQuery:
    """Which alternative best answers `question`?

    With `include_unknown=True` (the default), the "unknown" alternative is
    appended if the caller did not supply it, so the model can always say the
    evidence is insufficient.
    """

    question: str
    alternatives: tuple[str, ...]
    include_unknown: bool = True

    def __post_init__(self) -> None:
        _check_question(self.question)
        alts = tuple(self.alternatives)
        if any(not isinstance(a, str) or not a.strip() for a in alts):
            raise ContractError("alternatives must be non-empty strings")
        if len(set(alts)) != len(alts):
            raise ContractError("alternatives must be unique")
        if self.include_unknown and UNKNOWN_ALTERNATIVE not in alts:
            alts = alts + (UNKNOWN_ALTERNATIVE,)
        if len(alts) < 2:
            raise ContractError("a Choice needs at least two alternatives")
        object.__setattr__(self, "alternatives", alts)


@dataclass(frozen=True)
class ChoiceResult:
    """A probability distribution over a ChoiceQuery's alternatives."""

    query: ChoiceQuery
    probabilities: tuple[float, ...]
    calibration: CalibrationInfo = field(default_factory=CalibrationInfo)
    abstain: bool = False

    def __post_init__(self) -> None:
        probs = tuple(float(p) for p in self.probabilities)
        if len(probs) != len(self.query.alternatives):
            raise ContractError(
                f"expected {len(self.query.alternatives)} probabilities, got {len(probs)}"
            )
        for alt, p in zip(self.query.alternatives, probs):
            _check_probability(f"P({alt})", p)
        if abs(sum(probs) - 1.0) > _PROB_TOL:
            raise ContractError(f"probabilities must sum to 1, got {sum(probs)}")
        object.__setattr__(self, "probabilities", probs)

    @property
    def distribution(self) -> dict[str, float]:
        return dict(zip(self.query.alternatives, self.probabilities))

    @property
    def selected(self) -> str | None:
        """The most probable alternative, or None when the model abstains."""
        if self.abstain:
            return None
        best = max(range(len(self.probabilities)), key=self.probabilities.__getitem__)
        return self.query.alternatives[best]

    @property
    def confidence(self) -> float:
        """Probability of the top alternative (not a calibration guarantee)."""
        return max(self.probabilities)


# --------------------------------------------------------------------------- Score


@dataclass(frozen=True)
class ScoreTarget:
    """A documented property to score.

    `definition` states what the score measures and `anchors` say what
    specific values mean, e.g. {0.0: "no urgency", 1.0: "explicit deadline
    with threatened consequence"}. Every anchor must lie inside [low, high].
    """

    name: str
    definition: str
    low: float = 0.0
    high: float = 1.0
    anchors: tuple[tuple[float, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.definition.strip():
            raise ContractError("a ScoreTarget needs a name and a definition")
        if not self.low < self.high:
            raise ContractError(f"low ({self.low}) must be below high ({self.high})")
        for value, meaning in self.anchors:
            if not self.low <= value <= self.high:
                raise ContractError(f"anchor {value} is outside [{self.low}, {self.high}]")
            if not meaning.strip():
                raise ContractError(f"anchor {value} needs a description")


@dataclass(frozen=True)
class ScoreQuery:
    question: str
    target: ScoreTarget

    def __post_init__(self) -> None:
        _check_question(self.question)


@dataclass(frozen=True)
class ScoreResult:
    query: ScoreQuery
    value: float
    calibration: CalibrationInfo = field(default_factory=CalibrationInfo)
    abstain: bool = False

    def __post_init__(self) -> None:
        t = self.query.target
        if math.isnan(self.value) or not t.low <= self.value <= t.high:
            raise ContractError(f"score {self.value} is outside [{t.low}, {t.high}] for {t.name!r}")


# --------------------------------------------------------------------------- Noul


@dataclass(frozen=True)
class NoulQuery:
    """A yes/no question about the input."""

    question: str

    def __post_init__(self) -> None:
        _check_question(self.question)


@dataclass(frozen=True)
class NoulResult:
    query: NoulQuery
    p_yes: float
    calibration: CalibrationInfo = field(default_factory=CalibrationInfo)
    abstain: bool = False

    def __post_init__(self) -> None:
        _check_probability("p_yes", self.p_yes)

    @property
    def p_no(self) -> float:
        return 1.0 - self.p_yes


# --------------------------------------------------------------------------- model interface


@runtime_checkable
class DecisionModel(Protocol):
    """What every ScamLens candidate (S1-A, S1-B, S1-C) implements.

    `encode` produces the shared representation once; the three primitives
    reuse it, so one input can answer many questions (section 3.3).
    The representation type is model-specific and opaque to callers.
    """

    def encode(self, text: str) -> object: ...

    def choice(self, representation: object, query: ChoiceQuery) -> ChoiceResult: ...

    def score(self, representation: object, query: ScoreQuery) -> ScoreResult: ...

    def noul(self, representation: object, query: NoulQuery) -> NoulResult: ...


def choice_batch(
    model: DecisionModel, text: str, queries: Sequence[ChoiceQuery]
) -> list[ChoiceResult]:
    """Answer several Choice questions over a single encoding of `text`."""
    rep = model.encode(text)
    return [model.choice(rep, q) for q in queries]
