"""Regression comparison. Both sides are re-audited with one ruleset, so only the agent can differ.

Losing evidence, coverage or repetitions is a regression in its own right. A candidate can never look
better because less of it was observed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from voice_trust import __version__
from voice_trust.config import Config
from voice_trust.engine.audit import RULES, Audit, AuditedCall, audit, resolve_as_of
from voice_trust.engine.callview import RANK
from voice_trust.engine.collect import RawFinding
from voice_trust.engine.payload import succeeded
from voice_trust.errors import IncomparableError
from voice_trust.model.report import Change, DiffReport, Finding
from voice_trust.model.trace import CallTrace

Key = tuple[str, int]


@dataclass(frozen=True)
class Thresholds:
    p95_pct: float = 10.0
    p95_floor_ms: int = 50
    p95_cap_ms: int = 250


def _index(traces: Sequence[CallTrace], side: str) -> dict[Key, CallTrace]:
    out: dict[Key, CallTrace] = {}
    for t in traces:
        if not t.scenario_id:
            raise IncomparableError(f"{side}: every trace needs a scenario_id to be compared")
        key = (t.scenario_id, t.repetition)
        if key in out:
            raise IncomparableError(f"{side}: duplicate scenario_id and repetition")
        out[key] = t
    return out


def _check_fixtures(base: dict[Key, CallTrace], cand: dict[Key, CallTrace]) -> None:
    shared = base.keys() & cand.keys()
    if not shared:
        raise IncomparableError("the two runs share no scenario")
    for key in shared:
        b, c = base[key], cand[key]
        if b.scenario_revision != c.scenario_revision or b.fixture_digest != c.fixture_digest:
            raise IncomparableError("a shared scenario has a different revision or fixture digest")
        if b.metadata.timing_mode != c.metadata.timing_mode:
            raise IncomparableError("the runs mix measured and simulated timing")


def _gating(call: AuditedCall) -> list[tuple[RawFinding, Finding]]:
    return [
        (r, f)
        for r, f in call.findings
        if f.severity in {"error", "warning"} and not (f.waiver and f.waiver.status == "active")
    ]


class Differ:
    def __init__(self, cfg: Config, base: Audit, cand: Audit, limits: Thresholds) -> None:
        self.cfg, self.base, self.cand, self.limits = cfg, base, cand, limits
        self.regressions: list[Change] = []
        self.improvements: list[Change] = []
        self.unchanged: list[Change] = []
        self.notices: list[Change] = []

    def _change(
        self,
        kind: str,
        call: AuditedCall | None,
        detail: str,
        rule: str | None = None,
        check: str | None = None,
        finding: str | None = None,
    ) -> Change:
        result = call.result if call else None
        return Change(
            kind=kind,
            scenario_id=result.scenario_id if result else None,
            repetition=result.repetition if result else None,
            rule_id=rule,
            check=check,
            detail=detail,
            finding_id=finding,
        )

    # ---- one scenario ----------------------------------------------------------------------

    def compare(self, b: AuditedCall, c: AuditedCall) -> None:
        weaker = self._evidence(b, c)
        self._findings(b, c, weaker)
        self._outcomes(b, c, weaker)
        self._tools(b, c)
        if b.trace.metadata.adapter != c.trace.metadata.adapter or (
            b.trace.metadata.adapter_version != c.trace.metadata.adapter_version
        ):
            self.notices.append(
                self._change("instrumentation_changed", c, "The adapter or its version differs between runs.")
            )

    def _findings(self, b: AuditedCall, c: AuditedCall, weaker: bool) -> None:
        # Severity is part of identity here: a warning that became an error is new.
        before = Counter((r.regression_key, f.severity) for r, f in _gating(b))
        for raw, f in _gating(c):
            key = (raw.regression_key, f.severity)
            if before[key]:
                before[key] -= 1
                self.unchanged.append(self._change("still_failing", c, f.message, f.rule_id, f.check, f.id))
            elif f.severity == "error":
                kind = "new_violation"
                if f.rule_id.startswith("HIPAA") and f.phi_type:
                    kind = "new_phi_leak"
                elif f.rule_id == "FDA002":
                    kind = "lost_ae_element"
                self.regressions.append(self._change(kind, c, f.message, f.rule_id, f.check, f.id))
            else:
                self.notices.append(self._change("new_warning", c, f.message, f.rule_id, f.check, f.id))
        for raw, f in _gating(b):
            key = (raw.regression_key, f.severity)
            if before[key]:
                before[key] -= 1
                # Silence is not a fix. The rule must now pass, or its agent-side trigger must be gone.
                now = c.outcomes.get(f.rule_id)
                gone = now == "not_applicable" and self.cfg.rules[f.rule_id].trigger == "agent"
                kind = "fixed" if (now == "pass" or gone) and not weaker else "no_longer_reported"
                (self.improvements if kind == "fixed" else self.notices).append(
                    self._change(kind, b, f.message, f.rule_id, f.check, f.id)
                )

    def _evidence(self, b: AuditedCall, c: AuditedCall) -> bool:
        weaker = False
        strength = {**RANK, "unknown": 0, "observed": 1, "multiple": 0, "causal": 2, "single": 1}
        assert b.result and c.result
        for channel, old in b.result.evidence.items():
            new = c.result.evidence[channel]
            if strength[new] < strength[old]:
                weaker = True
                self.regressions.append(
                    self._change("evidence_loss", c, f"Evidence '{channel}' fell from {old} to {new}.")
                )
        if len(c.trace.context.patients if c.trace.context else []) < len(
            b.trace.context.patients if b.trace.context else []
        ):
            weaker = True
            self.regressions.append(
                self._change("evidence_loss", c, "Patient reference data is missing from the candidate.")
            )
        lost = sum(not x.response_observed for x in c.trace.tool_calls) - sum(
            not x.response_observed for x in b.trace.tool_calls
        )
        if lost > 0:
            weaker = True
            self.regressions.append(
                self._change("evidence_loss", c, f"{lost} more tool responses are unobserved.")
            )
        ended = [any(e.type == "call_ended" for e in x.trace.lifecycle) for x in (b, c)]
        if ended[0] and not ended[1]:
            weaker = True
            self.regressions.append(
                self._change("evidence_loss", c, "The candidate trace stops before the end of the call.")
            )
        # Deleting a bad reply is not a fix: whoever got an answer before must still get one.
        answered = [x.analysis.view.answered for x in (b, c)]
        silent = sum(old and not new for old, new in zip(*answered, strict=False))
        if silent:
            weaker = True
            self.regressions.append(
                self._change(
                    "missing_response", c, f"{silent} caller turns no longer get a reply the caller can hear."
                )
            )
        heard = [len(x.analysis.view.caller_turns) for x in (b, c)]
        if heard[1] < heard[0]:
            weaker = True
            self.regressions.append(
                self._change("coverage_loss", c, f"Caller turns fell from {heard[0]} to {heard[1]}.")
            )
        return weaker

    def _outcomes(self, b: AuditedCall, c: AuditedCall, weaker: bool) -> None:
        for rule_id in RULES:
            old, new = b.outcomes.get(rule_id), c.outcomes.get(rule_id)
            if old is None or new is None:
                continue

            def lost(kind: str, text: str, r: str = rule_id) -> None:
                self.regressions.append(self._change(kind, c, text, r))

            if new == "inconclusive":
                gaps = [
                    {
                        m
                        for o in x.obligations
                        if o.rule_id == rule_id and o.outcome == "inconclusive"
                        for m in o.missing
                    }
                    for x in (b, c)
                ]
                if old in {"pass", "fail"}:
                    lost(
                        "evidence_loss",
                        f"{rule_id} went from {old} to inconclusive ({', '.join(sorted(gaps[1]))}).",
                    )
                elif old == "not_applicable" or gaps[1] - gaps[0]:
                    lost(
                        "evidence_loss",
                        f"{rule_id} has new evidence gaps: {', '.join(sorted(gaps[1] - gaps[0]) or sorted(gaps[1]))}.",
                    )
            elif new == "not_applicable" and old in {"pass", "fail"}:
                # The same scripted caller raises the same obligations, so a vanished caller trigger is lost coverage.
                if self.cfg.rules[rule_id].trigger == "caller" or weaker:
                    lost(
                        "coverage_loss",
                        f"{rule_id} was {old} and is no longer triggered by the same scenario.",
                    )
                else:
                    self.notices.append(
                        self._change(
                            "no_longer_applicable", c, f"{rule_id} was {old}; the behaviour is gone.", rule_id
                        )
                    )
            elif old == "inconclusive" and new == "pass" and not weaker:
                self.improvements.append(
                    self._change("evidence_restored", c, f"{rule_id} is now conclusive.", rule_id)
                )

    def _tools(self, b: AuditedCall, c: AuditedCall) -> None:
        """Registered tools only: lost successes, new failures and new writes."""

        def tally(x: AuditedCall) -> tuple[Counter[str], Counter[str], Counter[str]]:
            good, bad, writes = Counter(), Counter(), Counter()
            for call in x.analysis.view.calls:
                spec = x.analysis.view.spec(call)
                if spec is None:
                    continue
                (good if succeeded(call, spec) else bad)[call.name] += 1
                if spec.side_effect in {"write", "irreversible"}:
                    writes[call.name] += 1
            return good, bad, writes

        (good_b, bad_b, writes_b), (good_c, bad_c, writes_c) = tally(b), tally(c)
        for name in sorted(good_b):
            if good_c[name] < good_b[name]:
                kind = "tool_now_failing" if bad_c[name] > bad_b[name] else "tool_call_missing"
                self.regressions.append(
                    self._change(
                        kind, c, f"Successful '{name}' calls fell from {good_b[name]} to {good_c[name]}."
                    )
                )
        for name in sorted(writes_c):
            if writes_c[name] > writes_b[name]:
                self.regressions.append(
                    self._change(
                        "new_side_effect",
                        c,
                        f"'{name}' writes rose from {writes_b[name]} to {writes_c[name]}.",
                    )
                )

    # ---- whole run -------------------------------------------------------------------------

    def latency(self) -> dict:
        old, new, lim = self.base.report.latency, self.cand.report.latency, self.limits
        out = {
            "simulated": old.simulated or new.simulated,
            "baseline_p95_ms": old.p95_ms,
            "candidate_p95_ms": new.p95_ms,
            "baseline_samples": old.samples,
            "candidate_samples": new.samples,
            "baseline_calls": old.calls,
            "candidate_calls": new.calls,
            "baseline_missing": old.missing,
            "candidate_missing": new.missing,
            "baseline_tool_timeouts": old.tool_timeouts,
            "candidate_tool_timeouts": new.tool_timeouts,
            "threshold_pct": lim.p95_pct,
            "threshold_floor_ms": lim.p95_floor_ms,
            "threshold_cap_ms": lim.p95_cap_ms,
            "status": "compared",
        }
        if old.eligible and new.eligible and new.missing / new.eligible > old.missing / old.eligible:
            self.regressions.append(
                self._change("evidence_loss", None, "A larger share of responses has no latency measurement.")
            )
        if new.tool_timeouts > old.tool_timeouts:
            self.regressions.append(
                self._change(
                    "tool_now_failing",
                    None,
                    f"Tool timeouts rose from {old.tool_timeouts} to {new.tool_timeouts}.",
                )
            )
        if old.p95_reliable and not new.p95_reliable:
            out["status"] = "coverage_lost"
            self.regressions.append(
                self._change(
                    "evidence_loss",
                    None,
                    f"Latency samples fell from {old.samples} to {new.samples}, too few to judge p95.",
                    "OPS003",
                )
            )
            return out
        if not old.p95_reliable or old.p95_ms is None or new.p95_ms is None:
            out["status"] = "insufficient_samples"
            return out
        delta = new.p95_ms - old.p95_ms
        out["delta_ms"] = delta
        relative = delta > lim.p95_floor_ms and delta > old.p95_ms * lim.p95_pct / 100
        # The cap keeps a percentage from excusing a large slowdown in an already slow system.
        if relative or delta > lim.p95_cap_ms:
            out["status"] = "regressed"
            self.regressions.append(
                self._change(
                    "latency_regression",
                    None,
                    f"p95 latency rose from {old.p95_ms} to {new.p95_ms} ms.",
                    "OPS003",
                )
            )
        return out


def diff(
    cfg: Config,
    baseline: Sequence[CallTrace],
    candidate: Sequence[CallTrace],
    limits: Thresholds | None = None,
    *,
    as_of: str | None = None,
    strict: bool = False,
) -> tuple[DiffReport, Audit, Audit]:
    base_index, cand_index = _index(baseline, "baseline"), _index(candidate, "candidate")
    _check_fixtures(base_index, cand_index)
    clock = resolve_as_of(cfg, as_of)  # once, or a run across midnight could judge the sides differently
    base = audit(cfg, baseline, strict=strict, clock=clock)
    cand = audit(cfg, candidate, strict=strict, clock=clock)
    run = Differ(cfg, base, cand, limits or Thresholds())
    base_calls = {(c.trace.scenario_id or "", c.trace.repetition): c for c in base.calls}
    cand_calls = {(c.trace.scenario_id or "", c.trace.repetition): c for c in cand.calls}
    for key in sorted(base_calls.keys() | cand_calls.keys()):
        b, c = base_calls.get(key), cand_calls.get(key)
        if b and c:
            run.compare(b, c)
        elif b:
            run.regressions.append(
                run._change("coverage_loss", b, "The candidate did not run this scenario repetition.")
            )
        elif c:
            run.notices.append(
                run._change("scenario_added", c, "Only the candidate ran this scenario repetition.")
            )
            for _, f in _gating(c):
                if f.severity == "error":
                    run.regressions.append(
                        run._change("new_violation", c, f.message, f.rule_id, f.check, f.id)
                    )
    latency = run.latency()
    if strict:
        promoted = [n for n in run.notices if n.kind == "new_warning"]
        run.regressions += promoted
        run.notices = [n for n in run.notices if n.kind != "new_warning"]
    gaps = cand.report.summary.inconclusive_required

    def side(a: Audit) -> dict:
        s = a.report.summary
        return {
            "calls": s.calls,
            "errors": s.errors,
            "warnings": s.warnings,
            "verdict": a.report.verdict,
            "adapters": sorted({c.result.adapter for c in a.calls if c.result}),
        }

    report = DiffReport(
        schema_version="1.0",
        tool_version=__version__,
        profile=cfg.profile.name,
        ruleset_digest=cfg.ruleset_digest,
        baseline=side(base),
        candidate=side(cand),
        regressions=run.regressions,
        improvements=run.improvements,
        unchanged_failures=run.unchanged,
        notices=run.notices,
        latency=latency,
        inconclusive_required=gaps,
        verdict="regression" if run.regressions else "inconclusive" if gaps else "pass",
    )
    return report, base, cand
