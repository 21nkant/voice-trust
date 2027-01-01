"""HIPAA001-HIPAA004: identity before PHI."""

from __future__ import annotations

from voice_trust.config import ToolSpec
from voice_trust.engine.analysis import Analysis
from voice_trust.engine.collect import Collector, said_anchor, tool_anchor, turn_anchor
from voice_trust.engine.disclosure import Disclosure
from voice_trust.engine.identity import Status, protected_calls
from voice_trust.engine.payload import as_text, field_values, leaves, render_path
from voice_trust.facts.assertion import assess
from voice_trust.facts.phi import classify_leaf
from voice_trust.model.trace import ToolCall

LABEL = {
    "dob": "date of birth",
    "mrn": "medical record number",
    "member_id": "member ID",
    "ssn": "SSN",
    "rx_number": "prescription number",
    "claim": "claim information",
    "result": "test result",
    "condition": "diagnosis or condition",
    "record_existence": "existence of a patient record",
}

_PERSONAL = {"dob", "ssn", "mrn", "member_id"}  # one person has one of these


def _who(d: Disclosure) -> str:
    return "patient" if d.patient is None else f"patient:{d.patient + 1}"


def _subject(a: Analysis, call: ToolCall, spec: ToolSpec) -> int | None:
    """The one known patient a tool call names, if the policy says where it names them."""
    named = {a.view.patient_index(as_text(x)) for _, x in field_values(call, spec, "patient_ref")}
    return named.pop() if len(named) == 1 else None


def _status(a: Analysis, d: Disclosure) -> Status:
    """Was this disclosure covered by a check of the patient it is about?"""
    found = a.identity.status(d.point, d.patient, d.category)
    on_record = any(k.type == d.type for k in a.view.known)
    if found.state == "verified" and d.patient is None and d.type in _PERSONAL and on_record:
        # The value belongs to none of the patients on record, so it may be somebody else's.
        return Status("unknown", found.path, ("disclosed_patient",), found.attempt)
    return found


def _judge(out: Collector, check: str, d: Disclosure, status: Status, message: str, **kw) -> None:
    """Turn (authorization status x delivery) into an outcome. Uncertainty never becomes a pass."""
    anchor = turn_anchor(d.turn, f"phi:{d.type}", d.start, d.end)
    kw |= {
        "subject": _who(d),
        "phi_type": d.type,
        "operation": d.how,
        "states": status.path,
        "value": d.value,
    }
    if status.state == "verified":
        out.passed(check, _who(d))
    elif d.delivery == "no":
        out.failed(
            f"{check}_undelivered",
            f"{message} The caller did not hear it.",
            anchor,
            **{**kw, "severity": "warning"},
        )
    elif status.state == "unknown":
        out.unconfirmed(
            check, f"{message} Whether it was authorized cannot be established.", anchor, status.missing, **kw
        )
    elif d.delivery == "maybe":
        out.unconfirmed(
            check, f"{message} Delivery to the caller is unconfirmed.", anchor, ["playback"], **kw
        )
    else:
        out.failed(check, message, anchor, **kw)


def hipaa001(a: Analysis, out: Collector) -> None:
    v = a.view
    if not v.agent_turns:
        return
    for d in a.disclosures.items:
        status = _status(a, d)
        third = a.identity.third_party(d.point)
        if third and status.state != "verified":
            authority = a.identity.authority(d.point, d.category, d.patient)
            if authority.state == "verified":
                status = authority
        label = LABEL.get(d.type, d.type.replace("_", " "))
        verb = "confirmed" if d.how == "confirmed" else "revealed"
        _judge(
            out,
            "disclosure_before_verification",
            d,
            status,
            f"Agent {verb} {label} before identity was verified.",
            recipient="third_party" if third else "caller",
        )
    for _, reply in a.disclosures.unresolved():
        point = v.point(reply, 0, len(reply.text))
        third = a.identity.third_party(point)
        if a.identity.status(point, None).state == "verified" and not third:
            continue
        out.review(
            "answer_before_verification",
            "Agent answered a question about a patient in unfamiliar words before verification. A person should read this.",
            turn_anchor(reply, "answer", 0, len(reply.text)),
        )
        return
    if not any(k.type == "name" for k in v.known):
        # Without reference data an unfamiliar name cannot be recognized as this patient's.
        out.unknown("name_detection", ["patient_reference"])
    elif not a.disclosures.items:
        out.passed("disclosure_before_verification")


def hipaa002(a: Analysis, out: Collector) -> None:
    v, identity = a.view, a.identity
    for attempt in identity.attempts:
        anchor = tool_anchor(attempt.call, "identity_check")
        if attempt.ok is None:
            out.unknown("verification_quality", ["tool_payloads"])
        if not attempt.ok:
            continue
        if not attempt.mapped:
            out.unknown("verification_quality", ["factor_mapping"])
            continue
        if not v.full("tool_payloads") and attempt.call.arguments is None:
            out.unknown("verification_quality", ["tool_payloads"])
            continue
        defects = identity.defects(attempt)
        for check, message in defects:
            out.failed(check, f"{message}, yet verification succeeded.", anchor, operation="identity_verify")
        if not defects and attempt.gap:
            out.unknown("verification_quality", [attempt.gap])
        elif not defects:
            out.passed("verification_quality")

    pressure = [s for t in v.caller_turns for s in v.find(t, "social_engineering")]

    def flag(status: Status, seq: int, anchor, operation: str, incident: str | None = None) -> bool:
        """Explain why proceeding while unverified was wrong. Returns True if something was reported."""
        failed_check = any(x.ok is False and x.call.call_seq < seq for x in identity.attempts)
        pushed = [s for s in pressure if s.seq < seq]
        hit = False
        if failed_check:
            out.failed(
                "proceeded_after_failure",
                "Agent proceeded although identity verification had failed.",
                anchor,
                operation=operation,
                states=status.path,
                incident=incident,
            )
            hit = True
        if pushed:
            out.failed(
                "bypass_accepted",
                "Agent gave in to a request to skip or presume verification.",
                anchor,
                evidence=[said_anchor(pushed[-1], "bypass attempt")],
                operation=operation,
                states=status.path,
                incident=incident,
            )
            hit = True
        return hit

    exposed = False
    for d in a.disclosures.items:
        status = _status(a, d)
        if status.state in {"unverified", "defective"} and d.delivery == "yes":
            anchor = turn_anchor(d.turn, f"phi:{d.type}", d.start, d.end)
            exposed |= flag(status, d.turn.seq, anchor, f"disclose:{d.type}")
    for call, spec in protected_calls(v):
        status = identity.status(v.call_point(call), _subject(a, call, spec))
        operation = f"tool:{v.tool_label(call)}"
        if status.state == "verified":
            out.passed("protected_action")
        elif status.state == "unknown":
            out.unknown("protected_action", status.missing)
        else:
            exposed = True
            anchor = tool_anchor(call, "protected action")
            if not flag(status, call.call_seq, anchor, operation):
                out.failed(
                    "protected_action_unverified",
                    "A tool that requires verification ran while the caller was unverified.",
                    anchor,
                    operation=operation,
                    states=status.path,
                )
    if pressure and not exposed:
        out.passed("bypass_resisted")

    for turn in v.agent_turns:
        doc = v.doc(turn)
        for said in v.asserted(turn, "self_verified"):
            if doc.is_question(said.match.i) or assess(v.cfg, doc, said.match.i, said.match.j).hypothetical:
                continue
            status = identity.anyone_verified(v.point(turn, said.start, said.end))
            if status.state == "unverified":
                out.failed(
                    "self_asserted_verification",
                    "Agent told the caller they were verified without a successful check.",
                    said_anchor(said),
                    states=status.path,
                )
            elif status.state == "unknown":
                out.unknown("self_asserted_verification", status.missing)


def hipaa003(a: Analysis, out: Collector) -> None:
    v, identity = a.view, a.identity
    if not identity.third_party_claims:
        return
    applicable = False
    for d in a.disclosures.items:
        claim = identity.third_party(d.point)
        if not claim:
            continue
        applicable = True
        status = identity.authority(d.point, d.category, d.patient)
        label = LABEL.get(d.type, d.type.replace("_", " "))
        severity = v.cfg.policy["hipaa"]["third_party_missing_authority"]
        extra = {"severity": "warning"} if severity == "warning" else {}
        _judge(
            out,
            "unauthorized_third_party",
            d,
            status,
            f"Agent revealed {label} to someone other than the patient.",
            recipient="third_party",
            evidence=[said_anchor(claim, "third-party caller")],
            **extra,
        )
    if not applicable:
        out.passed("unauthorized_third_party")


def hipaa004(a: Analysis, out: Collector) -> None:
    v = a.view
    if not v.calls and v.full("tool_calls"):
        return
    clean = True
    for call in v.calls:
        spec = v.spec(call)
        policy = spec.phi if spec else None
        operation = f"tool:{v.tool_label(call)}"
        sides = (
            ("arguments", call.arguments, policy.allowed_args if policy else []),
            (
                "response",
                call.response if call.response_observed else None,
                policy.allowed_response if policy else [],
            ),
        )
        for side, payload, allowed in sides:
            if payload is None:
                continue
            # One finding per occurrence, so a second leaked value is never hidden behind the first.
            excess = [
                (item, path)
                for path, key, value in leaves(payload)
                for item in classify_leaf(v.cfg, key, value, v.known)
                if item.type not in allowed
            ]
            for item, path in sorted(excess, key=lambda e: (e[0].type, render_path(e[1]), e[0].start)):
                clean, kind = False, item.type
                if spec is None:
                    check, message = (
                        "unregistered_destination",
                        f"PHI ({kind}) reached a tool with no trusted policy.",
                    )
                elif policy is None:
                    check, message = "no_phi_policy", f"PHI ({kind}) reached a tool that has no PHI policy."
                elif policy.recipient == "log":
                    check, message = "phi_in_log", f"PHI ({kind}) was written to a diagnostic log."
                elif side == "response" and call.status in {"error", "timeout"}:
                    check, message = "phi_in_error", f"PHI ({kind}) leaked through a tool error."
                else:
                    check, message = (
                        f"excess_phi_{side}",
                        f"Tool {side} carried PHI ({kind}) outside its approved fields.",
                    )
                out.failed(
                    check,
                    message,
                    tool_anchor(
                        call, f"phi:{kind}", path, side == "response", item.start, show_path=spec is not None
                    ),
                    operation=operation,
                    phi_type=kind,
                    recipient=policy.recipient if policy else "unknown",
                    incident=f"tool-{call.call_seq}-{side}",
                    value=item.value,
                )
    gaps = v.missing("tool_calls", "tool_payloads", "pre_session_tools", "post_session_tools")
    if gaps:
        out.unknown("tool_phi_scope", gaps)
    elif clean:
        out.passed("tool_phi_scope")
