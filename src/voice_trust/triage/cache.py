"""An optional on-disk store of raw scores.

Off by default. Whoever can write to it can hide a finding, and whoever can read it learns which calls
were scored, so it belongs inside the trust boundary, in a folder only the current user can open. It holds
integers and hashes, never call text.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

from voice_trust import canonical
from voice_trust.triage.backend import Pair
from voice_trust.triage.files import is_link, local_path, open_local, private_folder

VERSION = 1


def valid_score(value: object) -> bool:
    return type(value) is int and 0 <= value <= 1000


class ScoreCache:
    """Only a shortcut. Nothing that goes wrong in here may change or stop a result."""

    def __init__(self, folder: Path) -> None:
        # A subfolder of our own, so that the access list of the user's folder is left alone.
        self.folder = local_path(folder, "triage cache") / "voice-trust-scores"

    @staticmethod
    def key(inference_digest: str, trace_digest: str, pairs: Sequence[Pair]) -> str:
        """Binds model, statements and runtime (the inference digest) to the exact texts, in order."""
        texts = canonical.digest([[p.premise, p.hypothesis] for p in pairs])
        return canonical.digest([VERSION, inference_digest, trace_digest, texts, len(pairs)])

    def get(self, key: str, count: int) -> list[int] | None:
        """Scores for exactly `count` pairs. Anything else counts as absent and is computed again."""
        limit = 256 + 16 * count  # more than any entry we write
        try:
            if is_link(os.lstat(self.folder)):
                return None
            with open_local(self.folder / f"{key}.json") as handle:
                data = handle.read(limit + 1)
            raw = json.loads(data) if len(data) <= limit else None
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(raw, dict) or set(raw) != {"version", "key", "scores"}:
            return None
        scores = raw["scores"]
        if raw["version"] != VERSION or raw["key"] != key or not isinstance(scores, list):
            return None
        return scores if len(scores) == count and all(map(valid_score, scores)) else None

    def put(self, key: str, scores: Sequence[int]) -> bool:
        """Keep the scores. False if that failed: a full disk is no reason to lose an audit."""
        try:
            private_folder(self.folder)
            canonical.write_atomic(
                self.folder / f"{key}.json",
                canonical.pretty({"version": VERSION, "key": key, "scores": list(scores)}),
            )
        except Exception:
            return False
        return True
