"""AuditReport and DiffReport 1.0. Messages and labels never contain observed values."""

from __future__ import annotations

from typing import Any, Literal

from voice_trust.model.trace import Model

REPORT_VERSION = "1.0"

Outcome = Literal["pass", "fail", "not_applicable", "inconclusive"]
Severity = Literal["error", "warning", "info"]


class Anchor(Model):
    seq: int
    turn_id: str | None = None
    tool_call_id: str | None = None
    at_ms: int | None = None
    start: int | None = None
    end: int | None = None
    pointer: str | None = None
    fact: str = ""


class WaiverUse(Model):
    waiver_id: str
    status: Literal["active", "expired"]
    expires: str


class Finding(Model):
    id: str
    rule_id: str
    rule_version: str
    check: str
    severity: Severity
    call: str
    scenario_id: str | None
    obligation: str
    message: str
    subject: str
    recipient: str
    operation: str
    phi_type: str | None = None
    incident: str
    anchor: Anchor
    evidence: list[Anchor]
    state_path: list[str]
    waiver_id: str
    waiver: WaiverUse | None = None


class Obligation(Model):
    """One independently evaluated duty. Rule and call summaries are derived from these."""

    id: str
    rule_id: str
    check: str
    subject: str
    outcome: Outcome
    required: bool
    missing_evidence: list[str] = []
    blocked_by: str | None = None
    finding_ids: list[str] = []


class CallResult(Model):
    call: str
    call_id: str
    scenario_id: str | None
    repetition: int
    trace_digest: str
    adapter: str
    timing_mode: str
    evidence: dict[str, str]
    rules: dict[str, Outcome]
    obligations: list[Obligation]


class LatencyMetrics(Model):
    samples: int
    calls: int
    eligible: int
    missing: int
    overlapped: int
    held: int
    tool_timeouts: int
    p50_ms: int | None
    p95_ms: int | None
    max_ms: int | None
    p95_reliable: bool
    simulated: bool


class Ruleset(Model):
    digest: str
    components: dict[str, str]
    packs: dict[str, str]
    disabled_rules: list[str]
    severity_overrides: dict[str, str]


class Advisory(Model):
    judge: str
    call: str
    note: str


class Summary(Model):
    calls: int
    errors: int
    warnings: int
    waived: int
    inconclusive_required: int
    inconclusive_optional: int


class AuditReport(Model):
    schema_version: Literal["1.0"]
    tool_version: str
    profile: str
    profile_summary: str
    masked: bool
    strict: bool
    ruleset: Ruleset
    as_of: str | None
    as_of_source: Literal["cli", "system_clock", "not_needed"]
    inputs: list[dict[str, Any]]
    run_obligations: list[Obligation]
    calls: list[CallResult]
    findings: list[Finding]
    latency: LatencyMetrics
    advisories: list[Advisory]
    summary: Summary
    verdict: Literal["pass", "fail", "inconclusive"]
    disclaimer: str


class Change(Model):
    kind: str
    scenario_id: str | None
    repetition: int | None
    rule_id: str | None
    check: str | None
    detail: str
    finding_id: str | None = None


class DiffReport(Model):
    schema_version: Literal["1.0"]
    tool_version: str
    profile: str
    ruleset_digest: str
    baseline: dict[str, Any]
    candidate: dict[str, Any]
    regressions: list[Change]
    improvements: list[Change]
    unchanged_failures: list[Change]
    notices: list[Change]
    latency: dict[str, Any]
    inconclusive_required: int
    verdict: Literal["pass", "regression", "inconclusive"]
