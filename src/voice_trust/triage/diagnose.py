"""`voice-trust triage check`: tells an installation problem from a weak model."""

from __future__ import annotations

from voice_trust.errors import VoiceTrustError
from voice_trust.triage.backend import Pair, TriageBackend

# Everyday sentences with an obvious answer. They test the wiring (class order, pair order), not quality.
_KNOWN = (
    ("A dog is asleep on the porch.", "An animal is resting.", True),
    ("A dog is asleep on the porch.", "The porch is empty.", False),
    ("The museum closes at six tonight.", "The museum is open all night.", False),
    ("Two children are painting a fence.", "People are painting.", True),
)


def diagnose(backend: TriageBackend) -> tuple[list[str], bool]:
    try:
        identity = backend.open()
        pairs = [Pair(a, b) for a, b, _ in _KNOWN]
        first, second = (list(backend.score(x, 120)) for x in (pairs, pairs[::-1]))
    except VoiceTrustError as exc:
        return [f"FAILED  {exc}"], False
    finally:
        backend.close()
    right = len(first) == len(pairs) and all(
        s is not None and (s > 500) is want for s, (_, _, want) in zip(first, _KNOWN, strict=True)
    )
    stable = first == second[::-1]
    lines = [f"  {k:<18} {v}" for k, v in identity.as_dict().items()]
    lines.append(f"  {'known answers':<18} {'ok' if right else 'WRONG'} {first}")
    lines.append(f"  {'repeatable':<18} {'ok' if stable else 'NO'}")
    return [f"{'READY' if right and stable else 'FAILED'}  local triage", *lines], right and stable
