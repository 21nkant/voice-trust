"""C = D + T. The deterministic result is copied in whole; triage can only ask for a person.

    D fails                             -> fail
    D inconclusive                      -> inconclusive
    T incomplete or has open reviews    -> inconclusive
    otherwise                           -> pass

`--strict`, waivers of D, its counts and its IDs were all settled before this module runs.
"""

from __future__ import annotations

from collections import Counter

from voice_trust.egress import guard
from voice_trust.engine.audit import Audit
from voice_trust.errors import EgressBlocked, VoiceTrustError
from voice_trust.model.report import AuditReport, Change, DiffReport
from voice_trust.model.triage import TriagedAuditReport, TriagedDiffReport, TriageDiff, TriageFinding
from voice_trust.triage.engine import Overlay, Signal, Triage

DISCLAIMER = (
    "Triage findings are a local model's guesses and only ask a person to look. They never prove a violation, "
    "and silence from the model proves nothing. Scores are not probabilities."
)


def triage_audit(audit: Audit, triage: Triage) -> tuple[Overlay, TriagedAuditReport]:
    """Freeze D as text, build T, and compose from the frozen text, so that nothing in between can edit D.

    D is already decided here. Whatever goes wrong in T becomes a gap, which keeps a violation a violation.
    """
    frozen = audit.report.model_dump_json()
    try:
        with guard():  # a guard of its own: an attempt in here must not cost the caller its audit
            overlay = triage.overlay(audit, audit.today)
    except EgressBlocked:
        overlay = triage.failed(audit, "network_attempt")
    except Exception:  # its message could hold call text, so only the fact is kept
        overlay = triage.failed(audit, "internal_error")
    if audit.report.model_dump_json() != frozen:
        raise RuntimeError("triage changed the deterministic result")
    return overlay, compose(AuditReport.model_validate_json(frozen), overlay)


def triage_diff(
    deterministic: DiffReport, base: Audit, cand: Audit, triage: Triage
) -> tuple[Overlay, Overlay, TriagedDiffReport]:
    frozen = deterministic.model_dump_json()
    before, _ = triage_audit(base, triage)
    after, _ = triage_audit(cand, triage)
    return before, after, compose_diff(DiffReport.model_validate_json(frozen), before, after)


def compose(deterministic: AuditReport, overlay: Overlay) -> TriagedAuditReport:
    verdict = deterministic.verdict
    if verdict == "pass" and overlay.gates:
        verdict = "inconclusive"
    return TriagedAuditReport(
        verdict=verdict, deterministic=deterministic, triage=overlay.report, disclaimer=DISCLAIMER
    )


def _slot(signal: Signal) -> tuple[str | None, int, str]:
    return *signal.scenario, signal.label.name


def compose_diff(deterministic: DiffReport, base: Overlay, cand: Overlay) -> TriagedDiffReport:
    """Compare reviews as multisets per scenario. A review that vanished is a notice, never a fix.

    "New" and "gone" are claims about both sides. They are made only if the other side was read completely
    for that scenario, repetition and label. Otherwise the review counts as not assessed.
    """
    if base.report.provenance != cand.report.provenance:
        raise VoiceTrustError("the two sides were triaged by different models")
    changes = []

    def change(kind: str, detail: str, signal: Signal, finding: TriageFinding) -> None:
        changes.append(
            Change(
                kind=kind,
                scenario_id=finding.scenario_id,
                repetition=signal.scenario[1],
                rule_id=finding.rule_id,
                check=finding.label,
                detail=detail,
                finding_id=finding.id,
            )
        )

    before = Counter(s.key for s, _ in base.signals)
    for signal, finding in cand.signals:
        if before[signal.key]:
            before[signal.key] -= 1
            change("unchanged_review_signal", finding.message, signal, finding)
        elif base.read.get(_slot(signal)):
            change("new_review_signal", finding.message, signal, finding)
        else:
            detail = f"{finding.message} The baseline was not fully read, so this may not be new."
            change("review_signal_unassessed", detail, signal, finding)
    for signal, finding in reversed(base.signals):
        if before[signal.key]:
            before[signal.key] -= 1
            if cand.read.get(_slot(signal)):
                kind = "review_signal_gone"
                detail = "A passage the model flagged in the baseline is no longer flagged. This does not show a fix."
            else:
                kind = "review_signal_unassessed"
                detail = "The model flagged this in the baseline. The candidate was not fully read, so it may still be there."
            change(kind, detail, signal, finding)
    partial = any(x.report.summary.status != "complete" for x in (base, cand))
    verdict = deterministic.verdict
    if verdict == "pass" and (partial or cand.gates):
        verdict = "inconclusive"
    return TriagedDiffReport(
        verdict=verdict,
        deterministic=deterministic,
        triage=TriageDiff(
            status="triage_comparison_incomplete" if partial else "compared",
            provenance=cand.report.provenance,
            baseline=base.report.summary,
            candidate=cand.report.summary,
            changes=changes,
        ),
    )
