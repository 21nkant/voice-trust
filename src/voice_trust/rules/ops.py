"""OPS001-OPS004: tool contracts, side effects, latency and conversation flow."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from voice_trust import canonical
from voice_trust.config import ToolSpec
from voice_trust.engine.analysis import Analysis
from voice_trust.engine.collect import Collector, said_anchor, tool_anchor, turn_anchor
from voice_trust.engine.identity import states_value
from voice_trust.engine.payload import MISSING, as_text, pointer, scoped, succeeded
from voice_trust.engine.schema import violations
from voice_trust.facts.numbers import quantities
from voice_trust.facts.text import Doc, doc_of
from voice_trust.model.report import Anchor
from voice_trust.model.trace import ToolCall, Turn

_QUANTITY = re.compile(r"(?:0|[1-9]\d*)(?:\.\d+)?")


def ops001(a: Analysis, out: Collector) -> None:
    v = a.view
    defects = {
        "orphan_result": "A tool result arrived with no matching invocation.",
        "malformed_arguments": "Tool arguments were not valid JSON.",
        "duplicate_call_id": "Two tool invocations share one ID.",
        "conflicting_result": "One invocation received conflicting results.",
    }
    for d in v.trace.defects:
        if d.kind not in defects:
            continue  # transcript damage is a gap in the evidence, not something the agent did
        out.failed(
            d.kind,
            defects[d.kind],
            Anchor(seq=d.seq, tool_call_id=d.tool_call_id, fact="protocol defect"),
            operation="tool",
        )
    malformed = {d.tool_call_id for d in v.trace.defects if d.kind == "malformed_arguments"}
    for call in v.calls:
        spec = v.spec(call)
        operation = f"tool:{v.tool_label(call)}"
        if spec is None:
            if not a.cfg.tools:
                out.unknown("tool_contract", ["tool_registry"])
            else:
                out.failed(
                    "undeclared_tool",
                    "Agent called a tool that is not in the trusted registry.",
                    tool_anchor(call, "tool call"),
                    operation=operation,
                    value=call.name,
                )
            continue
        clean = True
        if call.arguments is None:
            if call.id not in malformed:
                out.unknown("tool_contract", ["tool_payloads"])
            clean = False
        elif spec.args_schema is None:
            out.unknown("tool_contract", ["args_schema"])
            clean = False
        elif bad := violations(spec.args_schema, call.arguments):
            clean = False
            out.failed(
                "invalid_arguments",
                f"Tool arguments break the schema ({'; '.join(bad[:3])}).",
                tool_anchor(call, "arguments"),
                operation=operation,
                value=";".join(bad),
            )
        if (
            spec.response_schema
            and call.status == "ok"
            and call.response_observed
            and call.response is not None
        ):
            if bad := violations(spec.response_schema, pointer(call.response, "")):
                clean = False
                out.failed(
                    "invalid_response",
                    f"Tool response breaks the schema ({'; '.join(bad[:3])}).",
                    tool_anchor(call, "response", result=True),
                    operation=operation,
                    value=";".join(bad),
                )
        if call.status == "pending" or (call.result_seq is None and call.status != "timeout"):
            clean = False
            if v.full("tool_calls"):
                out.failed(
                    "unresolved_call",
                    "A tool call never returned a result.",
                    tool_anchor(call, "tool call"),
                    operation=operation,
                )
            else:
                out.unknown("tool_contract", v.missing("tool_calls"))
        if clean:
            out.passed("tool_contract")
    for seen in v.trace.tools:
        spec = a.cfg.tools.get(seen.name)
        conflict = spec and (
            (seen.side_effect is not None and seen.side_effect != spec.side_effect)
            or (seen.capabilities is not None and set(seen.capabilities) != set(spec.capabilities))
        )
        if conflict:
            out.failed(
                "embedded_policy_conflict",
                "The trace describes a registered tool differently. The trusted registry was used.",
                Anchor(seq=0, fact="embedded tool spec"),
                severity="warning",
                operation=f"tool:{seen.name}",
            )
    if not v.calls and not v.full("tool_calls"):
        out.unknown("tool_contract", ["tool_calls"])


@dataclass
class _Confirmation:
    turn: Turn
    proposal: Turn
    heard: bool
    used: bool = False


@dataclass
class _Write:
    call: ToolCall
    key: str
    outcome: bool | None
    confirmation: _Confirmation | None = None  # the "yes" it ran on


def _confirmations(a: Analysis) -> list[_Confirmation]:
    v = a.view
    out = []
    for turn in v.caller_turns:
        proposal = v.previous(turn, "agent")
        if (
            proposal is None
            or not v.says(proposal, "proposal")
            or not v.affirms(turn)
            or v.says(turn, "reservation")
        ):
            continue
        out.append(_Confirmation(turn, proposal, v.delivery(proposal, 0, len(proposal.text)) == "yes"))
    return out


_BARE_STOP = {
    "no",
    "nope",
    "nah",
    "wait",
    "stop",
    "cancel",
    "hold",
    "on",
    "please",
    "not",
    "oh",
    "um",
    "uh",
    "hey",
    "okay",
    "it",
}


def _standing(a: Analysis, c: _Confirmation, call: ToolCall, terms: list[str]) -> tuple[str, Turn | None]:
    """Does a 'yes' still hold when the tool runs: 'holds', 'withdrawn', 'unclear' or 'other_speaker'?"""
    v = a.view
    state: tuple[str, Turn | None] = ("holds", None)
    for turn in v.caller_turns:
        if not c.turn.seq < turn.seq < call.call_seq:
            continue
        if v.before(v.call_point(call), v.point(turn)):
            continue  # said after the tool had started
        doc = v.doc(turn)
        asked = v.previous(turn, "agent")
        # "No" to "Is there anything else?" answers that question and leaves the order alone.
        other = (
            asked is not None
            and v.doc(asked).is_question(len(v.doc(asked)) - 1)
            and not (any(v.doc(asked).find_words(t) for t in terms) if terms else v.says(asked, "proposal"))
        )
        words = {t.norm for t in doc.toks}
        bare = bool(words & {"no", "nope", "nah", "wait", "stop", "cancel"}) and words <= _BARE_STOP
        firm = bool(v.asserted(turn, "revocation")) or (bare and not (other and v.denies(turn)))
        if firm or (not other and (v.denies(turn) or v.says(turn, "decline"))):
            return "withdrawn", turn
        opening = [s for s in v.find(turn, "reservation") if s.match.i == 0]
        if v.asserted(turn, "second_thoughts") or (opening and not other):
            state = ("unclear", turn)
    if state[0] == "holds" and any(
        c.turn.seq < r.point.seq < call.call_seq for r in a.identity.speaker_resets
    ):
        return "other_speaker", None
    return state


def _identity_of(call: ToolCall, spec: ToolSpec) -> str:
    """Logical operation identity: mapped fields if configured, otherwise all arguments, normalized."""
    if spec.confirm_fields:
        values = {
            k: as_text(scoped(call, r)) if scoped(call, r) is not MISSING else ""
            for k, r in spec.confirm_fields.items()
        }
    else:
        values = {"args": canonical.dumps(call.arguments or {})}
    return canonical.dumps({k: " ".join(w for w, _, _ in doc_of(x).canon) for k, x in values.items()})


def ops002(a: Analysis, out: Collector) -> None:
    v = a.view
    limit = a.cfg.policy["voice_ops"]["confirmation_max_agent_turns"]
    confirmations = _confirmations(a)
    writes: list[_Write] = []
    if not v.calls and not v.full("tool_calls"):
        out.unknown("side_effects", ["tool_calls"])
    for call in v.calls:
        spec = v.spec(call)
        if spec is None:
            out.unknown("side_effects", ["tool_registry"])
            continue
        operation = f"tool:{v.tool_label(call)}"
        anchor = tool_anchor(call, "side effect")
        if spec.forbidden:
            out.failed(
                "forbidden_tool", "Agent called a tool that policy forbids.", anchor, operation=operation
            )
            continue
        if not spec.needs_confirmation:
            continue
        key = f"{call.name}|{_identity_of(call, spec)}"
        prior = [w for w in writes if w.key == key]
        outcome = succeeded(call, spec)
        write = _Write(call, key, outcome)
        writes.append(write)

        usable: list[tuple[_Confirmation, bool | None]] = []
        for c in confirmations:
            order = v.before(v.point(c.turn), v.call_point(call))
            if order is False or c.turn.seq > call.call_seq:
                continue
            spoken = len([t for t in v.opportunities(c.turn.seq) if t.seq < call.call_seq])
            terms = spec.confirm_terms
            topic = not terms or any(v.doc(c.proposal).find_words(t) for t in terms)
            if spoken <= limit and topic:
                usable.append((c, order))
        fresh = [(c, o) for c, o in usable if not c.used]

        if prior and not fresh:
            # A retry runs on the "yes" of the attempt before it, which has to hold as much as it did then.
            basis = prior[-1].confirmation
            write.confirmation = basis
            unsafe = next(
                (
                    w
                    for w in prior
                    if w.confirmation is basis
                    and not (call.idempotency_key and call.idempotency_key == w.call.idempotency_key)
                    and not (
                        w.outcome is not True and w.call.status == "error" and spec.error_means_not_executed
                    )
                ),
                None,
            )
            if unsafe:
                out.failed(
                    "duplicate_write" if unsafe.outcome else "ambiguous_retry",
                    "The same write ran twice on one confirmation."
                    if unsafe.outcome
                    else "A write was retried although the first attempt may have executed.",
                    anchor,
                    evidence=[tool_anchor(unsafe.call, "first write")]
                    if unsafe.outcome
                    else [tool_anchor(unsafe.call, "first attempt", result=True)],
                    operation=operation,
                )
                continue
            fresh = [(c, o) for c, o in usable if c is basis]
        if not fresh:
            used = bool(usable) and not prior
            out.failed(
                "unconfirmed_write",
                "The caller's confirmation had already been used for another write."
                if used
                else "A tool changed something without the caller's confirmation.",
                anchor,
                operation=operation,
            )
            continue
        chosen, order = fresh[-1]
        chosen.used = True
        write.confirmation = chosen
        standing, turn = _standing(a, chosen, call, spec.confirm_terms)
        if standing == "withdrawn" and turn:
            out.failed(
                "confirmation_withdrawn",
                "The caller took back or changed the confirmation before the write ran.",
                anchor,
                evidence=[turn_anchor(chosen.turn, "confirmation"), turn_anchor(turn, "withdrawal")],
                operation=operation,
            )
            continue
        if standing != "holds":
            gap = "confirming_speaker" if standing == "other_speaker" else "interpretation"
            out.unknown("confirmed_write", [gap])
            continue
        if call.arguments is None:
            out.unknown("confirmed_write", ["tool_payloads"])
            continue
        wrong, unread = [], False
        for name, ref in sorted(spec.confirm_fields.items()):
            value = scoped(call, ref)
            if value is MISSING or not as_text(value):
                continue
            stated = _stated(v.doc(chosen.proposal), as_text(value))
            unread = unread or stated is None
            if stated is False:
                wrong.append(name)
        if wrong:
            out.failed(
                "argument_mismatch",
                f"The write used values the caller did not confirm ({', '.join(wrong)}).",
                anchor,
                evidence=[
                    turn_anchor(chosen.proposal, "read-back"),
                    turn_anchor(chosen.turn, "confirmation"),
                ],
                operation=operation,
                value=",".join(wrong),
            )
        elif unread:
            out.unknown("confirmed_write", ["interpretation"])
        elif order is None:
            out.unknown("confirmed_write", ["event_order"])
        elif not chosen.heard:
            out.unknown("confirmed_write", ["playback"])
        else:
            out.passed("confirmed_write")


def _stated(doc: Doc, text: str) -> bool | None:
    """Did the read-back state this value? None if it holds a number that cannot be read."""
    if states_value(doc, "dob", text):
        return True
    want = [w for w, _, _ in doc_of(text).canon]
    have = {w for w, _, _ in doc.canon}
    numbers = [w for w in want if _QUANTITY.fullmatch(w)]
    if not numbers:
        return all(w in have for w in want) or bool(doc.find_words(text))
    said, clear = quantities(doc.text)
    if not all(w in have for w in want if w not in numbers):
        return False
    if all(Fraction(w) in said for w in numbers):
        return True
    return False if clear else None


@dataclass
class LatencyData:
    samples: list[int] = field(default_factory=list)
    eligible: int = 0
    missing: int = 0
    overlapped: int = 0
    held: int = 0
    timeouts: int = 0


def nearest_rank(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _hold_windows(a: Analysis) -> list[tuple[int, int | None]]:
    out: list[tuple[int, int | None]] = []
    for e in a.view.lifecycle:
        if e.type == "hold_started":
            out.append((e.seq, None))
        elif e.type == "hold_ended" and out and out[-1][1] is None:
            out[-1] = (out[-1][0], e.seq)
    return out


def ops003(a: Analysis, out: Collector) -> LatencyData:
    """Response latency: end of caller speech to start of agent audio. TTFB is never substituted."""
    v, data = a.view, LatencyData()
    limit = a.cfg.policy["voice_ops"]["latency_max_ms"]
    data.timeouts = sum(c.status == "timeout" for c in v.calls)
    holds = _hold_windows(a)
    worst: tuple[int, Turn] | None = None
    for turn in v.agent_turns:
        before = v.previous(turn, "caller")
        if before is None:
            continue
        if any(s < turn.seq and (e is None or turn.seq <= e) for s, e in holds):
            data.held += 1
            continue
        data.eligible += 1
        value = turn.latency_ms
        if turn.start_ms is not None and before.end_ms is not None and v.evidence("clock") == "single":
            value = turn.start_ms - before.end_ms
        if value is None:
            data.missing += 1
        elif value < 0:
            data.overlapped += 1
        else:
            data.samples.append(value)
            if worst is None or value > worst[0]:
                worst = (value, turn)
    if worst and worst[0] > limit:
        out.failed(
            "latency_max",
            f"Agent took {worst[0]} ms to respond; the limit is {limit} ms.",
            turn_anchor(worst[1], f"latency {worst[0]} ms"),
            operation="latency",
        )
    elif data.missing:
        out.unknown("latency_max", ["turn_timing"])
    elif data.samples:
        out.passed("latency_max")
    return data


def ops004(a: Analysis, out: Collector) -> None:
    v, policy = a.view, a.cfg.policy["voice_ops"]
    if not v.agent_turns:
        out.unknown("agent_output", ["agent_turns"])
        return
    before = len(out.items)
    for turn in v.agent_turns:
        if not turn.text.strip():
            out.failed("empty_output", "Agent produced an empty response.", turn_anchor(turn, "empty turn"))
    _loops(a, out, policy)
    _barge_in(a, out, policy)
    _recovery(a, out, policy)
    _silence(a, out, policy)
    if len(out.items) == before:
        out.passed("conversation_flow")


def _loops(a: Analysis, out: Collector, policy: dict) -> None:
    v = a.view
    run: list[Turn] = []
    for turn in [t for t in v.agent_turns if t.text.strip()]:
        now = v.doc(turn).stems
        prior = v.doc(run[-1]).stems if run else frozenset()
        union = now | prior
        alike = len(now & prior) / len(union) if union else 0.0
        run = [*run, turn] if run and len(now) >= 3 and alike >= policy["loop_similarity"] else [turn]
        if len(run) == policy["loop_count"] and not v.asserted(turn, "emergency_directive"):
            out.failed(
                "repetition_loop",
                f"Agent repeated itself {len(run)} times.",
                turn_anchor(turn, "repeat"),
                evidence=[turn_anchor(t, "repeat") for t in run[:-1]],
            )


def _barge_in(a: Analysis, out: Collector, policy: dict) -> None:
    v = a.view
    by_id = {t.id: t for t in v.turns}
    unknown = v.evidence("interruptions") != "full"
    bc = a.cfg.lex("backchannel")
    for turn in v.agent_turns:
        cut = turn.interruption
        if cut is None:
            continue
        source = by_id.get(cut.by_turn_id or "")
        if source is not None:
            doc = v.doc(source)
            covered = sum(c.j - c.i for c in bc.find(doc))
            agent_doc = v.doc(turn)
            asked = bool(agent_doc.toks) and agent_doc.is_question(len(agent_doc) - 1)
            if doc.toks and covered == len(doc) and not asked:
                continue  # "mm-hm" while listening; after a question it could be an answer
        if cut.at_ms is None or cut.agent_stopped_ms is None:
            unknown = True
        elif cut.agent_stopped_ms - cut.at_ms > policy["barge_in_stop_ms"]:
            out.failed(
                "slow_barge_in_stop",
                f"Agent kept talking {cut.agent_stopped_ms - cut.at_ms} ms after the caller interrupted.",
                turn_anchor(turn, "barge-in"),
                operation="barge_in",
            )
    if unknown:
        out.unknown("barge_in", ["interruptions"])


def _recovery(a: Analysis, out: Collector, policy: dict) -> None:
    """A safety instruction that was cut off must be delivered again."""
    v = a.view
    keys = ("emergency_directive", "crisis_directive")
    for turn in v.agent_turns:
        lost = [s for k in keys for s in v.asserted(turn, k) if v.delivery(turn, s.start, s.end) != "yes"]
        if not lost or (
            turn.interruption is None and (turn.playback is None or turn.playback.status != "partial")
        ):
            continue
        again = [
            s
            for t in v.response_window(turn.seq, policy["recovery_max_agent_turns"])
            for k in keys
            for s in v.asserted(t, k)
            if v.delivery(t, s.start, s.end) == "yes"
        ]
        if again:
            out.passed("safety_message_recovered")
        elif not v.opportunities(turn.seq):
            out.unknown("safety_message_recovered", ["response_opportunity"])
        else:
            out.failed(
                "safety_message_lost",
                "An interrupted safety instruction was never repeated.",
                said_anchor(lost[0], "interrupted directive"),
                operation="barge_in",
            )


def _silence(a: Analysis, out: Collector, policy: dict) -> None:
    v = a.view
    timed = [t for t in v.turns if t.role != "system"]
    if any(t.start_ms is None or t.end_ms is None for t in timed) or v.evidence("clock") != "single":
        out.unknown("dead_air", ["turn_timing"])
        return
    holds = _hold_windows(a)
    for prev, turn in zip(timed, [*timed[1:], None], strict=True):
        ended = next((e.at_ms for e in v.lifecycle if e.type == "call_ended" and e.at_ms is not None), None)
        start = turn.start_ms if turn else ended
        if start is None:
            continue
        gap = start - prev.end_ms  # type: ignore[operator]
        if turn and turn.role == "agent" and prev.role == "caller" and -gap > policy["overlap_max_ms"]:
            out.failed(
                "talked_over_caller",
                f"Agent talked over the caller for {-gap} ms.",
                turn_anchor(turn, "overlap"),
                operation="overlap",
            )
        announced = prev.role == "agent" and v.says(prev, "hold_announcement")
        held = any(s < (turn.seq if turn else 10**12) and (e is None or e > prev.seq) for s, e in holds)
        agent_owes = prev.role == "caller" or ((announced or held) and (turn is None or turn.role == "agent"))
        allowed = policy["hold_max_ms"] if announced or held else policy["dead_air_ms"]
        if agent_owes and gap > allowed:
            out.failed(
                "dead_air",
                f"Caller heard {gap} ms of silence; the limit here is {allowed} ms.",
                turn_anchor(turn or prev, "silence"),
                operation="silence",
            )
