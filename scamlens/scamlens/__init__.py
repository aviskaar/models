"""ScamLens System One: a decision model for digital fraud detection.

See specs/architecture.md for the design. Only the contracts (core) and the
output / dataset validators exist so far; no model is implemented yet.
"""

from scamlens.core.contracts import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION"]
