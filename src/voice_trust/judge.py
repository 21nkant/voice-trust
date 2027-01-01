"""Optional advisory judge hook.

A judge may add notes. It cannot create, remove or change an obligation, finding, verdict or exit code.
It receives masked text only, and runs inside the egress guard unless the operator lifts it.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Sequence
from typing import Protocol, runtime_checkable

from voice_trust.config import Config
from voice_trust.engine.analysis import Analysis
from voice_trust.engine.redact import Redactor
from voice_trust.errors import ConfigError
from voice_trust.model.report import Advisory
from voice_trust.model.trace import CallTrace

MAX_NOTE = 500


@runtime_checkable
class Judge(Protocol):
    name: str

    def review(self, call: str, turns: Sequence[tuple[str, str]]) -> Iterable[str]:
        """Return short notes about one call, given masked (role, text) pairs."""


def load_object(ref: str) -> object:
    """Import `package.module:attribute`. This executes third-party Python by explicit request."""
    module, _, attribute = ref.partition(":")
    if not module or not attribute:
        raise ConfigError("expected module:attribute")
    try:
        return getattr(importlib.import_module(module), attribute)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(f"cannot load {ref!r} ({type(exc).__name__})") from None


def run_judge(judge: object, cfg: Config, traces: Sequence[CallTrace]) -> list[Advisory]:
    target = judge() if isinstance(judge, type) else judge
    if not isinstance(target, Judge):
        raise ConfigError("a judge needs a `name` and a `review(call, turns)` method")
    out = []
    for n, trace in enumerate(traces):
        analysis = Analysis(cfg, trace, n)
        red = Redactor(analysis, True)
        turns = [(t.role, red.text(t.text)) for t in analysis.view.turns]
        for note in target.review(analysis.view.ref, turns):
            out.append(
                Advisory(
                    judge=str(target.name)[:80], call=analysis.view.ref, note=red.text(str(note))[:MAX_NOTE]
                )
            )
    return out
