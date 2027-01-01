"""Report documents 1.1: an untouched 1.0 report with a separate triage section beside it.

`deterministic` is byte for byte what `--triage off` produces. Nothing in `triage` can reach into it.
"""

from __future__ import annotations

from typing import Literal

from voice_trust.model.report import Anchor, AuditReport, Change, DiffReport, WaiverUse
from voice_trust.model.trace import Model

Status = Literal["complete", "incomplete"]


class Excerpt(Model):
    """Words of an earlier turn that the model read in front of the passage."""

    turn_id: str
    seq: int
    role: Literal["caller", "agent", "human_agent"]
    start: int
    end: int


class Passage(Model):
    """One scored view of the evidence. Offsets are characters of the original turn."""

    turn_id: str
    seq: int
    start: int
    end: int
    view: Literal["sentence", "joined", "turn", "context", "carried", "carried_context"]
    score: int
    threshold: int
    read_with: list[Excerpt] = []


class TriageFinding(Model):
    id: str
    origin: Literal["local_triage"] = "local_triage"
    call: str
    scenario_id: str | None
    rule_id: str
    label: str
    outcome: Literal["inconclusive"] = "inconclusive"
    required: bool
    message: str
    anchor: Anchor
    statement: str  # the fixed sentence the model matched the passage with
    score: int
    threshold: int
    delivery: Literal["yes", "no", "maybe", "not_applicable"]
    passages: list[Passage]  # the narrowest ones
    agreeing_views: int  # how many views were flagged in total
    waiver_id: str
    waiver: WaiverUse | None = None


class LabelCoverage(Model):
    """How many sentences one label applies to, and how many of them got a usable answer."""

    label: str
    status: Status
    sentences: int
    read: int


class TriageCoverage(Model):
    """What the model read of one call. A gap always gates and cannot be waived."""

    call: str
    status: Status
    passages: int
    pairs: int
    gaps: list[str]
    labels: list[LabelCoverage]
    omitted_reviews: int = 0  # found, but beyond the limits on reviews


class TriageProvenance(Model):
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
    inference_digest: str
    decision_digest: str


class TriageSummary(Model):
    status: Status
    reviews: int
    waived: int
    gating: int
    incomplete_calls: int


class TriageReport(Model):
    mode: Literal["local"] = "local"
    provenance: TriageProvenance
    summary: TriageSummary
    coverage: list[TriageCoverage]
    findings: list[TriageFinding]


class TriagedAuditReport(Model):
    schema_version: Literal["1.1"] = "1.1"
    verdict: Literal["pass", "fail", "inconclusive"]
    deterministic: AuditReport
    triage: TriageReport
    disclaimer: str


class TriageDiff(Model):
    mode: Literal["local"] = "local"
    status: Literal["compared", "triage_comparison_incomplete"]
    provenance: TriageProvenance
    baseline: TriageSummary
    candidate: TriageSummary
    changes: list[Change]


class TriagedDiffReport(Model):
    schema_version: Literal["1.1"] = "1.1"
    verdict: Literal["pass", "regression", "inconclusive"]
    deterministic: DiffReport
    triage: TriageDiff
