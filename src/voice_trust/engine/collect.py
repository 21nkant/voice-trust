"""Collects obligations and findings while keeping raw match keys in memory only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from voice_trust.config import Config
from voice_trust.engine.callview import CallView, Mention, Said
from voice_trust.engine.payload import Path
from voice_trust.model.report import Anchor
from voice_trust.model.trace import ToolCall, Turn


class RawAnchor(Anchor):
    """An anchor into a payload. The typed path stays in memory until the redactor has masked its keys."""

    path: Path = ()
    show_path: bool = True


@dataclass
class RawFinding:
    rule_id: str
    check: str
    severity: str
    message: str
    subject: str
    recipient: str
    operation: str
    phi_type: str | None
    incident: str
    anchor: Anchor
    evidence: list[Anchor]
    state_path: list[str]
    # Distinguishes "diagnosis A" from "diagnosis B" during a diff. Never serialized.
    match_value: str = ""

    @property
    def regression_key(self) -> tuple[str, ...]:
        return (
            self.rule_id,
            self.check,
            self.subject,
            self.recipient,
            self.operation,
            self.phi_type or "",
            self.match_value.casefold(),
        )


@dataclass
class RawObligation:
    rule_id: str
    check: str
    subject: str
    outcome: str
    missing: list[str] = field(default_factory=list)
    blocked_by: str | None = None
    findings: list[RawFinding] = field(default_factory=list)


class Collector:
    def __init__(self, cfg: Config, view: CallView, rule_id: str) -> None:
        self.cfg, self.view, self.rule_id = cfg, view, rule_id
        self.items: list[RawObligation] = []

    def passed(self, check: str, subject: str = "call") -> None:
        self.items.append(RawObligation(self.rule_id, check, subject, "pass"))

    def unknown(
        self, check: str, missing: Sequence[str], subject: str = "call", blocked_by: str | None = None
    ) -> RawObligation:
        item = RawObligation(self.rule_id, check, subject, "inconclusive", sorted(set(missing)), blocked_by)
        self.items.append(item)
        return item

    def finding(
        self,
        check: str,
        message: str,
        anchor: Anchor,
        *,
        evidence: Sequence[Anchor] = (),
        subject: str = "call",
        severity: str | None = None,
        recipient: str = "caller",
        operation: str = "speech",
        phi_type: str | None = None,
        incident: str | None = None,
        states: Sequence[str] = (),
        value: str = "",
    ) -> RawFinding:
        return RawFinding(
            self.rule_id,
            check,
            severity or self.cfg.severity(self.rule_id),
            message,
            subject,
            recipient,
            operation,
            phi_type,
            incident or f"seq-{anchor.seq}",
            anchor,
            list(evidence),
            list(states),
            value,
        )

    def failed(self, check: str, message: str, anchor: Anchor, **kw) -> RawObligation:
        """A violated obligation. A warning-level finding still fails its obligation."""
        found = self.finding(check, message, anchor, **kw)
        item = RawObligation(self.rule_id, check, found.subject, "fail", findings=[found])
        self.items.append(item)
        return item

    def review(self, check: str, message: str, anchor: Anchor, **kw) -> None:
        """Phrasing the packs do not recognize where something usually matters. Never a pass, never a violation."""
        if self.cfg.policy["common"]["review_unrecognized"]:
            self.unconfirmed(check, message, anchor, ["interpretation"], **kw)

    def unconfirmed(self, check: str, message: str, anchor: Anchor, missing: Sequence[str], **kw) -> None:
        """Something wrong was generated, but whether the caller heard it (or in what order) is unproven."""
        kw["severity"] = "warning"
        found = self.finding(check, message, anchor, **kw)
        item = self.unknown(check, missing, found.subject)
        item.findings.append(found)


def turn_anchor(turn: Turn, fact: str = "", start: int | None = None, end: int | None = None) -> Anchor:
    return Anchor(seq=turn.seq, turn_id=turn.id, at_ms=turn.start_ms, start=start, end=end, fact=fact)


def said_anchor(said: Said, fact: str = "") -> Anchor:
    return turn_anchor(said.turn, fact or said.key, said.start, said.end)


def mention_anchor(m: Mention, fact: str) -> Anchor:
    return turn_anchor(m.turn, fact, m.start, m.end)


def tool_anchor(
    call: ToolCall,
    fact: str = "",
    path: Path = (),
    result: bool = False,
    start: int | None = None,
    show_path: bool = True,
) -> RawAnchor:
    return RawAnchor(
        seq=call.result_seq if result and call.result_seq is not None else call.call_seq,
        tool_call_id=call.id,
        at_ms=call.end_ms if result else call.start_ms,
        start=start,
        fact=fact,
        path=path,
        show_path=show_path,
    )
