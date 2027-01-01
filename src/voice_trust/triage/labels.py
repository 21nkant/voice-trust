"""The fixed questions put to the model, from `labels.toml`."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources


@dataclass(frozen=True, slots=True)
class Statement:
    """One sentence the model compares a passage with, and the lowest score that counts."""

    text: str
    threshold: int  # out of 1000


@dataclass(frozen=True, slots=True)
class Label:
    name: str
    rule: str
    speaker: str  # whose words the finding points at
    message: str
    solo: tuple[Statement, ...]  # about a passage on its own
    context: tuple[Statement, ...]  # about a passage shown with the turn before it

    def statements(self, view: str) -> tuple[Statement, ...]:
        return self.context if view in {"context", "carried_context"} else self.solo


def parse_labels(text: str) -> tuple[Label, ...]:
    raw = tomllib.loads(text)
    out = []
    for name, item in raw["labels"].items():
        solo, context = (
            tuple(Statement(text=t, threshold=n) for t, n in item.pop(k, {}).items())
            for k in ("solo", "context")
        )
        label = Label(name=name, solo=solo, context=context, **item)
        thresholds = [s.threshold for s in (*solo, *context)]
        if (
            label.speaker not in {"caller", "agent"}
            or not thresholds
            or not all(0 < t <= 1000 for t in thresholds)
        ):
            raise ValueError(f"label {name}")
        out.append(label)
    return tuple(out)


@lru_cache(maxsize=1)
def load_labels() -> tuple[Label, ...]:
    text = resources.files("voice_trust.triage").joinpath("labels.toml").read_text(encoding="utf-8")
    return parse_labels(text)
