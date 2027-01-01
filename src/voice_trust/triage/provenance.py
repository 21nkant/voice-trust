"""How a run folder was triaged when it was made, and whether that fits the comparison asked for now.

`diff` re-audits both sides, so a model mismatch inside one comparison is impossible. What can happen is a
quiet downgrade: runs that needed a person under local triage, compared without it, would look clean.

The manifest is written by whoever made the run. Its hash of the traces shows that the two files belong
together. It does not prove who wrote them. Where that matters, set `[triage] required` and
`require_recorded` in the trusted policy.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice_trust import canonical
from voice_trust.errors import InputError
from voice_trust.model.report import Change
from voice_trust.model.triage import TriageReport

MANIFEST, TRACES = "manifest.json", "traces.jsonl"
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Recorded:
    mode: str  # off | local | unknown
    decision: str | None = None


def text_digest(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8", "replace")).hexdigest()


def block(report: TriageReport | None) -> dict[str, Any]:
    if report is None:
        return {"mode": "off"}
    p = report.provenance
    return {
        "mode": "local",
        "status": report.summary.status,
        "model": p.model,
        "model_sha256": p.model_sha256,
        "inference_digest": p.inference_digest,
        "decision_digest": p.decision_digest,
    }


def _run_folder(path: Path) -> Path | None:
    """The run folder behind an input: the folder itself, or its traces file by whatever name it was given."""
    try:
        if path.is_dir():
            return path if (path / TRACES).is_file() else None
        for folder in dict.fromkeys((path.parent, path.resolve().parent)):
            if (folder / TRACES).is_file() and os.path.samefile(path, folder / TRACES):
                return folder
    except OSError as exc:
        raise InputError(f"cannot read input ({type(exc).__name__})") from None
    return None


def recorded(path: str, inputs: Sequence[dict[str, Any]]) -> Recorded:
    """What the manifest beside the traces says about them. `inputs` is what the loader read and audited."""
    folder = _run_folder(Path(path))
    if folder is None or not (folder / MANIFEST).is_file():
        return Recorded("unknown")
    raw = canonical.loads(canonical.read_text(folder / MANIFEST))
    if not isinstance(raw, dict):
        raise InputError("the run manifest is not an object")
    version = raw.get("schema_version")
    if version == "1.0":  # written by v0.1, which had no triage
        if {"triage", "traces_sha256"} & raw.keys():
            raise InputError("the run manifest has fields that its version does not know")
        return Recorded("unknown")
    if version != "1.1":
        raise InputError("the run manifest has an unknown version")
    # The hash of the very text that was audited. Reading the file again could see another one.
    if [x["sha256"] for x in inputs] != [_digest(raw, "traces_sha256")]:
        raise InputError("the run manifest does not belong to the traces beside it")
    item = raw.get("triage")
    if item == {"mode": "off"}:
        return Recorded("off")
    if (
        isinstance(item, dict)
        and item.get("mode") == "local"
        and item.get("status") in ("complete", "incomplete")
    ):
        for name in ("model_sha256", "inference_digest"):
            _digest(item, name)
        return Recorded("local", _digest(item, "decision_digest"))
    raise InputError("the run manifest does not say properly how the run was triaged")


def _digest(raw: dict[str, Any], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise InputError(f"the run manifest has no valid {name}")
    return value


def compare(
    sides: dict[str, Recorded], decision: str | None, require: bool = False
) -> tuple[list[Change], str | None]:
    """(notices, reason why the comparison is not valid). `decision` is None when triage is off now."""
    notices, problem = [], None

    def note(kind: str, detail: str) -> None:
        notices.append(
            Change(kind=kind, scenario_id=None, repetition=None, rule_id=None, check=None, detail=detail)
        )

    for side, was in sides.items():
        if was.mode == "unknown":
            note(
                "triage_provenance_unknown", f"Nothing shows whether the {side} was triaged when it was made."
            )
        elif was.mode == "local" and decision is None:
            note("triage_mode_differs", f"The {side} run used local triage and this comparison does not.")
            problem = "a run was made with local triage; pass --triage local"
        elif was.mode == "local" and was.decision != decision:
            note("triage_model_differs", f"The {side} run used another model, threshold or ruleset.")
            problem = problem or "a run was triaged by another model or configuration; run it again"
        elif was.mode == "off" and decision is not None:
            note("triage_mode_differs", f"The {side} run was made without triage and is triaged only here.")
        if require and was != Recorded("local", decision):
            problem = problem or "the policy requires run folders that record this triage decision digest"
    return notices, problem
