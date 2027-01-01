"""What the triage layer and a model backend exchange.

A backend sees text pairs and returns integers. It never receives an audit, a rule, a configuration or an
offset, so it has nothing to change and nothing to forge.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

from voice_trust.errors import VoiceTrustError


class TriageUnavailable(VoiceTrustError):
    """Local triage was requested and cannot run. Nothing was audited in its place."""


class BackendFailure(VoiceTrustError):
    """The backend died, ran out of time or returned something malformed in the middle of a run."""


@dataclass(frozen=True, slots=True)
class Pair:
    """Does the premise (call text) entail the hypothesis (a fixed sentence from `labels.toml`)?"""

    premise: str
    hypothesis: str


@dataclass(frozen=True, slots=True)
class BackendIdentity:
    """Everything about a backend that can change a score."""

    backend: str
    model: str
    revision: str
    precision: str
    model_sha256: str
    tokenizer_sha256: str
    config_sha256: str
    runtime: str
    runtime_sha256: str
    provider: str
    threads: int
    scoring: str
    isolation: str

    def as_dict(self) -> dict[str, str | int]:
        return asdict(self)


@runtime_checkable
class TriageBackend(Protocol):
    def open(self) -> BackendIdentity:
        """Load and verify the model, or raise TriageUnavailable."""

    def score(self, pairs: Sequence[Pair], seconds: float) -> Sequence[int | None]:
        """One integer from 0 to 1000 per pair, in order. None means the pair did not fit the model."""

    def close(self) -> None: ...
