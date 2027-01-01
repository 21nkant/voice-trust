"""Backends for tests. They live here on purpose: the command line can only reach the real model."""

import hashlib
from collections.abc import Callable, Sequence

from voice_trust.triage.backend import BackendFailure, BackendIdentity, Pair
from voice_trust.triage.labels import load_labels

LABELS = {x.name: x for x in load_labels()}


def identity(**changes) -> BackendIdentity:
    base = {
        "backend": "fake",
        "model": "fake-model",
        "revision": "r1",
        "precision": "none",
        "model_sha256": "a" * 64,
        "tokenizer_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "runtime": "none",
        "runtime_sha256": "d" * 64,
        "provider": "none",
        "threads": 1,
        "scoring": "fake",
        "isolation": "none",
    }
    return BackendIdentity(**(base | changes))


class Fake:
    """Scores each pair with a function. Records what it was shown."""

    def __init__(self, rule: Callable[[Pair], object] = lambda p: 0, **changes) -> None:
        self.rule, self.changes = rule, changes
        self.seen: list[Pair] = []
        self.calls = 0
        self.closed = False

    def open(self) -> BackendIdentity:
        return identity(**self.changes)

    def score(self, pairs: Sequence[Pair], seconds: float):
        self.calls += 1
        self.seen += pairs
        return [self.rule(p) for p in pairs]

    def close(self) -> None:
        self.closed = True


def texts(*groups) -> set[str]:
    return {s.text for group in groups for s in group}


def flagging(word: str, label: str) -> Callable[[Pair], int]:
    """1000 for one label's statements on any passage with this word, 0 for everything else."""
    item = LABELS[label]
    asked = texts(item.solo, item.context)
    return lambda p: 1000 * (word in p.premise and p.hypothesis in asked)


def noise(seed: int) -> Callable[[Pair], int]:
    def rule(p: Pair) -> int:
        h = hashlib.sha256(f"{seed}|{p.premise}|{p.hypothesis}".encode()).digest()
        return int.from_bytes(h[:4], "big") % 1001

    return rule


class Dying(Fake):
    """Answers `good` requests and then fails."""

    def __init__(self, good: int, exc: Exception | None = None, **kw) -> None:
        super().__init__(**kw)
        self.good, self.exc = good, exc or BackendFailure("gone")

    def score(self, pairs, seconds):
        if self.calls >= self.good:
            raise self.exc
        return super().score(pairs, seconds)
