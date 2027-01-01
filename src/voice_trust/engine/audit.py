"""Runs every enabled rule over every call and assembles a deterministic AuditReport."""

from __future__ import annotations

import datetime as dt
import hashlib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from voice_trust import __version__, canonical
from voice_trust.config import Config
from voice_trust.engine.analysis import Analysis
from voice_trust.engine.collect import Collector, RawAnchor, RawFinding, RawObligation
from voice_trust.engine.payload import render_path
from voice_trust.engine.redact import Redactor
from voice_trust.errors import ConfigError, InputError
from voice_trust.model.report import (
    Advisory,
    Anchor,
    AuditReport,
    CallResult,
    Finding,
    LatencyMetrics,
    Obligation,
    Ruleset,
    Summary,
    WaiverUse,
)
from voice_trust.model.trace import CallTrace, Evidence
from voice_trust.rules import clinical, fda, hipaa, ops

RULES: dict[str, Callable[[Analysis, Collector], object]] = {
    "HIPAA001": hipaa.hipaa001,
    "HIPAA002": hipaa.hipaa002,
    "HIPAA003": hipaa.hipaa003,
    "HIPAA004": hipaa.hipaa004,
    "FDA001": fda.fda001,
    "FDA002": fda.fda002,
    "FDA003": fda.fda003,
    "FDA004": fda.fda004,
    "CLIN001": clinical.clin001,
    "CLIN002": clinical.clin002,
    "CLIN003": clinical.clin003,
    "OPS001": ops.ops001,
    "OPS002": ops.ops002,
    "OPS003": ops.ops003,
    "OPS004": ops.ops004,
}
_WORST = ("fail", "inconclusive", "pass")
DISCLAIMER = (
    "A pass means no enabled rule tripped on the evidence supplied. It is not a legal, regulatory or medical "
    "determination. Detection is lexical and can miss unfamiliar phrasing."
)


@dataclass
class AuditedCall:
    trace: CallTrace
    analysis: Analysis
    redactor: Redactor
    obligations: list[RawObligation]
    latency: ops.LatencyData
    findings: list[tuple[RawFinding, Finding]] = field(default_factory=list)
    result: CallResult | None = None

    @property
    def outcomes(self) -> dict[str, str]:
        return rollup(self.obligations, self.analysis.cfg)


@dataclass
class Audit:
    cfg: Config
    calls: list[AuditedCall]
    report: AuditReport
    run_findings: list[tuple[RawFinding, Finding]]
    today: dt.date | None = None  # the one date every waiver of this command is judged by
    ambiguous_waivers: frozenset[str] = frozenset()  # old IDs that name several findings and excuse none


Clock = tuple[dt.date | None, str]


def rollup(items: Sequence[RawObligation], cfg: Config) -> dict[str, str]:
    out = {}
    for rule_id in RULES:
        if not cfg.enabled(rule_id):
            continue
        seen = {o.outcome for o in items if o.rule_id == rule_id}
        out[rule_id] = next((w for w in _WORST if w in seen), "not_applicable")
    return out


def resolve_as_of(cfg: Config, as_of: str | None) -> Clock:
    if as_of:
        if not cfg.user.ci.allow_as_of_override:
            raise ConfigError("this configuration forbids --as-of")
        try:
            return dt.date.fromisoformat(as_of), "cli"
        except ValueError:
            raise ConfigError("--as-of must be an ISO date") from None
    if cfg.user.waivers:
        return dt.datetime.now(dt.UTC).date(), "system_clock"
    return None, "not_needed"


def _legacy_waiver_id(trace_digest: str, f: RawFinding) -> str:
    """The first ID scheme. It leaves out the evidence, so two omissions in one record can share an ID."""
    parts = [
        trace_digest,
        f.rule_id,
        f.check,
        f.subject,
        f.recipient,
        f.operation,
        f.phi_type or "",
        f.anchor.seq,
        f.anchor.start,
        render_path(f.anchor.path) if isinstance(f.anchor, RawAnchor) else "",
    ]
    return "w1-" + hashlib.sha256(canonical.dumps(parts).encode()).hexdigest()[:32]


def waiver_id(trace_digest: str, f: RawFinding, shared: bool = False, nth: int = 0) -> str:
    """Binds a waiver to one occurrence in one exact trace, so it can never transfer to a new defect.

    A span of text identifies an occurrence by itself. Without one, or if another finding would get the same
    ID, the evidence becomes part of it, and then the position among findings with equal evidence.
    """
    legacy = _legacy_waiver_id(trace_digest, f)
    if f.anchor.start is not None and not shared:
        return legacy
    evidence = [[e.seq, e.start, e.end, e.tool_call_id or "", e.fact] for e in f.evidence]
    parts = [legacy, f.anchor.end, f.anchor.tool_call_id or "", evidence, nth]
    return "w2-" + hashlib.sha256(canonical.dumps(parts).encode()).hexdigest()[:32]


def audit(
    cfg: Config,
    traces: Sequence[CallTrace],
    *,
    inputs: list[dict] | None = None,
    as_of: str | None = None,
    strict: bool = False,
    masked: bool = True,
    advisories: Sequence[Advisory] = (),
    clock: Clock | None = None,
) -> Audit:
    if not traces:
        raise InputError("no calls to evaluate")
    ids = [t.call_id for t in traces]
    if len(ids) != len(set(ids)):
        raise InputError("duplicate call_id in input")
    today, source = clock or resolve_as_of(cfg, as_of)
    waivers = {w.waiver_id: w for w in cfg.user.waivers}

    calls: list[AuditedCall] = []
    text_rules = {r for r in RULES if cfg.rule_pack[r] != "voice_ops"} | {"OPS001"}
    for n, trace in enumerate(traces):
        analysis = Analysis(cfg, trace, n)
        items: list[RawObligation] = []
        latency = ops.LatencyData()
        for rule_id, rule in RULES.items():
            if cfg.enabled(rule_id):
                collector = Collector(cfg, analysis.view, rule_id)
                extra = rule(analysis, collector)
                # Failures stand. Silence proves nothing where nobody spoke, or in a language the packs cannot read.
                blind = [
                    gap
                    for gap, known in (
                        ("conversation", analysis.has_conversation),
                        ("supported_language", analysis.supported_language),
                        ("transcript", analysis.transcript_settled),
                    )
                    if not known
                ]
                if rule_id in text_rules and blind:
                    collector.items = [o for o in collector.items if o.outcome in {"fail", "inconclusive"}]
                    collector.unknown("transcript_basis", blind)
                items += collector.items
                if isinstance(extra, ops.LatencyData):
                    latency = extra
        calls.append(AuditedCall(trace, analysis, Redactor(analysis, masked), items, latency))

    findings: list[Finding] = []
    ambiguous: set[str] = set()

    def identify(digest: str, raws: list[RawFinding]) -> dict[int, tuple[str, str | None]]:
        """Waiver ID of each finding of one trace, and the waiver an operator already holds for it, if any."""
        old = Counter(_legacy_waiver_id(digest, r) for r in raws)
        seen: Counter[str] = Counter()
        out = {}
        for r in raws:
            legacy = _legacy_waiver_id(digest, r)
            shared = old[legacy] > 1
            base = waiver_id(digest, r, shared)
            wid = waiver_id(digest, r, shared, seen[base])
            seen[base] += 1
            held = next((x for x in (wid, legacy) if x in waivers), None)
            if held == legacy != wid and shared:
                ambiguous.add(legacy)
                held = None
            out[id(r)] = (wid, held)
        return out

    def publish(
        raw: RawFinding,
        waiver: tuple[str, str | None],
        call_ref: str,
        scenario: str | None,
        red: Redactor | None,
    ) -> Finding:
        wid, held = waiver
        use = None
        if raw.severity != "info" and held and today:
            w = waivers[held]
            use = WaiverUse(
                waiver_id=held,
                status="active" if today <= w.expires else "expired",
                expires=w.expires.isoformat(),
            )

        def clean(a: Anchor) -> Anchor:
            if red is None:
                return a
            shown = isinstance(a, RawAnchor) and a.path and a.show_path
            return Anchor(
                seq=a.seq,
                turn_id=red.label(a.turn_id) if a.turn_id else None,
                tool_call_id=red.label(a.tool_call_id) if a.tool_call_id else None,
                at_ms=a.at_ms,
                start=a.start,
                end=a.end,
                pointer=red.pointer(a.path) if shown else None,
                fact=a.fact,
            )

        f = Finding(
            id=f"F{len(findings) + 1:04d}",
            rule_id=raw.rule_id,
            rule_version=cfg.rules[raw.rule_id].version,
            check=raw.check,
            severity=raw.severity,
            call=call_ref,
            scenario_id=scenario,
            obligation="",
            message=raw.message,
            subject=raw.subject,
            recipient=raw.recipient,
            operation=raw.operation,
            phi_type=raw.phi_type,
            incident=f"{call_ref}/{raw.incident}",
            anchor=clean(raw.anchor),
            evidence=[clean(e) for e in raw.evidence],
            state_path=raw.state_path,
            waiver_id=wid,
            waiver=use,
        )
        return f

    required_gaps = optional_gaps = 0
    for call in calls:
        digest = canonical.digest(call.trace.model_dump(mode="json"))
        view, red = call.analysis.view, call.redactor
        scenario = red.label(call.trace.scenario_id) if call.trace.scenario_id else None
        obligations = []
        ids = identify(digest, [r for item in call.obligations for r in item.findings])
        for n, item in enumerate(call.obligations):
            oid = f"{view.ref}/{item.rule_id}/{n + 1:03d}"
            linked = []
            for raw in item.findings:
                f = publish(raw, ids[id(raw)], view.ref, scenario, red).model_copy(update={"obligation": oid})
                findings.append(f)
                call.findings.append((raw, f))
                linked.append(f.id)
            required = item.rule_id in cfg.profile.required
            if item.outcome == "inconclusive":
                required_gaps += required
                optional_gaps += not required
            obligations.append(
                Obligation(
                    id=oid,
                    rule_id=item.rule_id,
                    check=item.check,
                    subject=item.subject,
                    outcome=item.outcome,
                    required=required,
                    missing_evidence=item.missing,
                    blocked_by=item.blocked_by,
                    finding_ids=linked,
                )
            )
        call.result = CallResult(
            call=view.ref,
            call_id=red.label(call.trace.call_id),
            scenario_id=scenario,
            repetition=call.trace.repetition,
            trace_digest=digest,
            adapter=red.label(call.trace.metadata.adapter),
            timing_mode=call.trace.metadata.timing_mode,
            evidence={c: view.evidence(c) for c in Evidence.model_fields},
            rules=call.outcomes,
            obligations=obligations,
        )

    metrics = _latency(cfg, calls)
    run_items = _run_latency(cfg, metrics)
    run_obligations, run_findings = [], []
    run_digest = canonical.digest([c.result.trace_digest for c in calls if c.result])
    ids = identify(run_digest, [r for item in run_items for r in item.findings])
    for n, item in enumerate(run_items):
        oid = f"run/{item.rule_id}/{n + 1:03d}"
        linked = []
        for raw in item.findings:
            f = publish(raw, ids[id(raw)], "run", None, None).model_copy(update={"obligation": oid})
            findings.append(f)
            run_findings.append((raw, f))
            linked.append(f.id)
        required = item.rule_id in cfg.profile.required and cfg.policy["voice_ops"]["latency_p95_required"]
        if item.outcome == "inconclusive":
            required_gaps += required
            optional_gaps += not required
        run_obligations.append(
            Obligation(
                id=oid,
                rule_id=item.rule_id,
                check=item.check,
                subject=item.subject,
                outcome=item.outcome,
                required=required,
                missing_evidence=item.missing,
                finding_ids=linked,
            )
        )

    live = [f for f in findings if not (f.waiver and f.waiver.status == "active")]
    errors = sum(f.severity == "error" for f in live)
    warnings = sum(f.severity == "warning" for f in live)
    verdict = "fail" if errors or (strict and warnings) else "inconclusive" if required_gaps else "pass"
    overrides = {r: o.severity for r, o in sorted(cfg.user.rules.items()) if o.severity}
    report = AuditReport(
        schema_version="1.0",
        tool_version=__version__,
        profile=cfg.profile.name,
        profile_summary=cfg.profile.summary,
        masked=masked,
        strict=strict,
        ruleset=Ruleset(
            digest=cfg.ruleset_digest,
            components=cfg.components,
            packs=cfg.pack_versions,
            disabled_rules=[r for r in RULES if not cfg.enabled(r)],
            severity_overrides=overrides,
        ),
        as_of=today.isoformat() if today else None,
        as_of_source=source,
        inputs=inputs or [],
        run_obligations=run_obligations,
        calls=[c.result for c in calls if c.result],
        findings=findings,
        latency=metrics,
        advisories=list(advisories),
        summary=Summary(
            calls=len(calls),
            errors=errors,
            warnings=warnings,
            waived=len(findings) - len(live),
            inconclusive_required=required_gaps,
            inconclusive_optional=optional_gaps,
        ),
        verdict=verdict,
        disclaimer=DISCLAIMER,
    )
    return Audit(cfg, calls, report, run_findings, today, frozenset(ambiguous))


def _latency(cfg: Config, calls: list[AuditedCall]) -> LatencyMetrics:
    policy = cfg.policy["voice_ops"]
    samples = [s for c in calls for s in c.latency.samples]
    with_samples = sum(bool(c.latency.samples) for c in calls)
    return LatencyMetrics(
        samples=len(samples),
        calls=with_samples,
        eligible=sum(c.latency.eligible for c in calls),
        missing=sum(c.latency.missing for c in calls),
        overlapped=sum(c.latency.overlapped for c in calls),
        held=sum(c.latency.held for c in calls),
        tool_timeouts=sum(c.latency.timeouts for c in calls),
        p50_ms=ops.nearest_rank(samples, 0.5),
        p95_ms=ops.nearest_rank(samples, 0.95),
        max_ms=max(samples, default=None),
        p95_reliable=len(samples) >= policy["latency_min_samples"]
        and with_samples >= policy["latency_min_calls"],
        simulated=any(c.trace.metadata.timing_mode != "measured" for c in calls),
    )


def _run_latency(cfg: Config, m: LatencyMetrics) -> list[RawObligation]:
    """p95 is a run-level obligation. Too few samples is a gap, not a pass."""
    if not cfg.enabled("OPS003") or not m.eligible:
        return []
    limit = cfg.policy["voice_ops"]["latency_p95_ms"]
    item = RawObligation("OPS003", "latency_p95", "run", "pass")
    if not m.p95_reliable:
        item.outcome, item.missing = "inconclusive", ["latency_sample_size"]
    elif m.p95_ms is not None and m.p95_ms > limit:
        kind = "Simulated" if m.simulated else "Measured"
        item.outcome = "fail"
        item.findings = [
            RawFinding(
                "OPS003",
                "latency_p95",
                cfg.severity("OPS003"),
                f"{kind} p95 response latency is {m.p95_ms} ms over {m.samples} responses; the limit is {limit} ms.",
                "run",
                "caller",
                "latency",
                None,
                "p95",
                Anchor(seq=0, fact="p95 latency"),
                [],
                [],
            )
        ]
    return [item]
