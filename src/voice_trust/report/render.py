"""Self-contained HTML replay report.

Everything is redacted before it reaches this module's output, then escaped for its context. No trace data
is embedded in a script, no inline styles are used, and the CSP allows only the two hashed inline blocks.
"""

from __future__ import annotations

import base64
import hashlib
import html
import re
from importlib import resources

from voice_trust.engine.audit import RULES, Audit, AuditedCall
from voice_trust.model.report import Finding
from voice_trust.model.trace import ToolCall, Turn
from voice_trust.model.triage import Excerpt, TriagedAuditReport, TriageFinding, TriageReport

WIDTH = 1000
_UNSAFE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_LANE = {"caller": 0, "agent": 1, "human_agent": 1, "system": 1}
_WHO = {"caller": "Caller", "agent": "Agent", "human_agent": "Human", "system": "System"}


def esc(value: object) -> str:
    """HTML-escape for text and quoted attributes. Control and bidi-override characters are made visible."""
    return html.escape(_UNSAFE.sub("\ufffd", str(value)), quote=True)


def _asset(name: str) -> str:
    text = resources.files("voice_trust.report").joinpath(name).read_text(encoding="utf-8")
    return text.replace("\r\n", "\n")


def _csp_hash(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


class _Axis:
    """Maps events to 0-1000. Without complete timing it shows order only and never invents milliseconds."""

    def __init__(self, call: AuditedCall) -> None:
        view = call.analysis.view
        self.timed = bool(view.turns) and all(
            t.start_ms is not None and t.end_ms is not None for t in view.turns
        )
        if self.timed:
            ends = [t.end_ms or 0 for t in view.turns] + [c.end_ms or 0 for c in view.calls]
            self.span = max(*ends, 1) if len(ends) > 1 else max(ends[0], 1)
        else:
            seqs = [t.seq for t in view.turns] + [
                s for c in view.calls for s in (c.call_seq, c.result_seq) if s is not None
            ]
            self.order = {s: n for n, s in enumerate(sorted(seqs))}
            self.span = max(len(seqs), 1)

    def turn(self, t: Turn) -> tuple[int, int]:
        return self._range(t.start_ms, t.end_ms, t.seq, t.seq)

    def tool(self, c: ToolCall) -> tuple[int, int]:
        return self._range(
            c.start_ms, c.end_ms, c.call_seq, c.result_seq if c.result_seq is not None else c.call_seq
        )

    def _range(self, start: int | None, end: int | None, first: int, last: int) -> tuple[int, int]:
        if self.timed:
            low = start if start is not None else 0
            high = end if end is not None else low
        else:
            low, high = self.order[first], self.order[last] + 1
        a, b = min(low * WIDTH // self.span, WIDTH), min(high * WIDTH // self.span, WIDTH)
        return a, max(b - a, 3)


def _clock(ms: int | None) -> str:
    return "" if ms is None else f"{ms // 60000}:{ms % 60000 // 1000:02d}.{ms % 1000 // 100}"


def _timeline(call: AuditedCall, axis: _Axis, findings: list[Finding], reviews: list[TriageFinding]) -> str:
    view = call.analysis.view
    shapes = [f'<line class="grid" x1="0" x2="{WIDTH}" y1="{y}" y2="{y}"/>' for y in (32, 64, 96)]
    where: dict[int, int] = {}
    for t in view.turns:
        x, w = axis.turn(t)
        where[t.seq] = x
        role = t.role if t.role in _WHO else "system"
        shapes.append(f'<rect class="b-{role}" x="{x}" y="{_LANE[role] * 32 + 7}" width="{w}" height="18"/>')
    for c in view.calls:
        x, w = axis.tool(c)
        where[c.call_seq] = x
        if c.result_seq is not None:
            where[c.result_seq] = x
        shapes.append(f'<rect class="b-tool" x="{x}" y="71" width="{w}" height="18"/>')
    for f in findings:
        x = min(where.get(f.anchor.seq, 0), WIDTH - 5)
        label = esc(f"{f.rule_id}: {f.message}")
        shapes.append(
            f'<a href="#{f.id}" aria-label="{label}"><title>{label}</title>'
            f'<rect class="f-{f.severity}" x="{x}" y="101" width="5" height="22"/></a>'
        )
    for r in reviews:
        x = min(where.get(r.anchor.seq, 0), WIDTH - 5)
        label = esc(f"{r.rule_id}, local model: {r.message}")
        shapes.append(
            f'<a href="#{r.id}" aria-label="{label}"><title>{label}</title>'
            f'<rect class="f-review" x="{x}" y="101" width="5" height="22"/></a>'
        )
    shapes.append('<line class="head" x1="0" x2="0" y1="0" y2="128"/>')
    if axis.timed:
        ticks = "".join(f"<span>{axis.span * n / 4000:.1f} s</span>" for n in range(5))
    else:
        ticks = "<span>First event</span><span>Order only: this source has no complete timing</span><span>Last event</span>"
    return (
        '<div class="track"><div class="lanes"><div class="names"><span>Caller</span><span>Agent</span><span>Tools</span>'
        f'<span>Findings</span></div><svg viewBox="0 0 {WIDTH} 128" preserveAspectRatio="none" role="img" '
        f'aria-label="Call timeline">{"".join(shapes)}</svg></div><div class="axis">{ticks}</div></div>'
    )


def _level(ids: list[str], severity: dict[str, str]) -> str:
    """How a passage is marked. A deterministic finding always outranks a model's guess on the same words."""
    seen = {severity[i] for i in ids}
    return "error" if "error" in seen else "warning" if seen - {"review"} else "review"


def _transcript(
    call: AuditedCall,
    axis: _Axis,
    findings: list[Finding],
    row_id: dict[int, str],
    reviews: list[TriageFinding],
) -> str:
    view, red = call.analysis.view, call.redactor
    severity: dict[str, str] = {f.id: f.severity for f in findings} | {r.id: "review" for r in reviews}
    marks: dict[int, list[tuple[int, int, str]]] = {}
    for r in reviews:  # the narrowest passage, and the same speaker's earlier words it was read with
        marks.setdefault(r.anchor.seq, []).append((r.anchor.start or 0, r.anchor.end or 0, r.id))
        for e in _own_words(r):
            marks.setdefault(e.seq, []).append((e.start, e.end, r.id))
    for f in findings:
        for a in (f.anchor, *f.evidence):
            if a.start is not None and a.end is not None:
                marks.setdefault(a.seq, []).append((a.start, a.end, f.id))
    rows: list[tuple[int, str]] = []
    for t in view.turns:
        body = []
        for part in red.segments(t.text, marks.get(t.seq, [])):
            text = esc(part["t"])
            if part["m"]:
                text = f'<span class="mask">{text}</span>'
            if part["f"]:
                level = _level(part["f"], severity)
                text = f'<mark class="{level}" data-f="{" ".join(part["f"])}">{text}</mark>'
            body.append(text)
        note = ""
        if t.role == "agent":
            sure, possible = view.delivered_range(t)
            if possible == 0:
                note = "Not heard by the caller."
            elif sure < len(t.text):
                note = (
                    f"Heard up to character {sure} of {len(t.text)}."
                    if sure == possible
                    else "How much was heard is unknown."
                )
        note = f'<div class="unheard">{note}</div>' if note else ""
        x, _ = axis.turn(t)
        rows.append(
            (
                t.seq,
                (
                    f'<div class="row" id="{row_id[t.seq]}" data-x="{x}"><time>{_clock(t.start_ms) or f"#{t.seq}"}</time>'
                    f'<span class="who">{_WHO[t.role]}</span><div><p>{"".join(body)}</p>{note}</div></div>'
                ),
            )
        )
    for c in view.calls:
        cells = []
        for side, payload in (
            ("arguments", c.arguments),
            ("response", c.response if c.response_observed else None),
        ):
            if payload is not None:
                cells += [
                    f"<tr><td>{side} {esc(r['k'])}</td><td>{esc(r['v'])}</td></tr>"
                    for r in red.payload(payload)
                ]
        x, _ = axis.tool(c)
        flagged = [
            f.id
            for f in findings
            if f.anchor.tool_call_id is not None and f.anchor.seq in {c.call_seq, c.result_seq}
        ]
        name = f"{esc(view.tool_label(c))} ({esc(c.status)}, {esc(c.phase.replace('_', ' '))})"
        if flagged:
            level = "error" if any(severity[i] == "error" for i in flagged) else "warning"
            name = f'<mark class="{level}" data-f="{" ".join(flagged)}">{name}</mark>'
        rows.append(
            (
                c.call_seq,
                (
                    f'<div class="row" id="{row_id[c.call_seq]}" data-x="{x}"><time>{_clock(c.start_ms) or f"#{c.call_seq}"}</time>'
                    f'<span class="who">Tool</span><div><p>{name}</p><table><tbody>{"".join(cells)}</tbody></table></div></div>'
                ),
            )
        )
    return f'<div class="script">{"".join(r for _, r in sorted(rows))}</div>'


def _cards(audit: Audit, findings: list[Finding], row_id: dict[int, str]) -> str:
    out = []
    for f in findings:
        rule = audit.cfg.rules[f.rule_id]
        at = _clock(f.anchor.at_ms) or f"event #{f.anchor.seq}"
        row = row_id.get(f.anchor.seq, "")
        place = f'<a href="#{row}">{at}</a>' if row else at
        states = "".join(f"<li>{esc(s)}</li>" for s in f.state_path)
        states = f"<ol>{states}</ol>" if states else ""
        links = " ".join(
            f'<a href="#{row_id[e.seq]}">{esc(e.fact or "evidence")} ({_clock(e.at_ms) or f"#{e.seq}"})</a>'
            for e in f.evidence
            if e.seq in row_id
        )
        waiver = ""
        if f.waiver:
            waiver = f"<small>Waiver {esc(f.waiver.status)}, expires {esc(f.waiver.expires)}. The rule outcome is unchanged.</small>"
        pointer = f"<small>Field: {esc(f.anchor.pointer)}</small>" if f.anchor.pointer else ""
        out.append(
            f'<article class="card" id="{f.id}" data-rule="{f.rule_id}" data-severity="{f.severity}" data-row="{row}">'
            f'<h3><span class="{"fail" if f.severity == "error" else "inconclusive"}">{f.rule_id}</span> {esc(rule.title)}</h3>'
            f"<p>{esc(f.message)}</p>{states}<small>{f.severity} at {place}. Check: {esc(f.check)} v{f.rule_version}</small>"
            f"{pointer}{f'<small>Evidence: {links}</small>' if links else ''}{waiver}<small>Waiver ID: {f.waiver_id}</small></article>"
        )
    return "".join(out)


def _own_words(r: TriageFinding) -> list[Excerpt]:
    """Earlier words of the same speaker that were part of the flagged text."""
    lead = r.passages[0]
    return [e for e in lead.read_with if (e.role == "caller") == (r.delivery == "not_applicable")]


_HEARD = {"yes": "Heard by the caller.", "no": "Not heard by the caller.", "maybe": "Delivery is unknown."}


def _review_cards(
    audit: Audit, call: AuditedCall, reviews: list[TriageFinding], row_id: dict[int, str]
) -> str:
    out = []
    starts = {t.seq: t.start_ms for t in call.analysis.view.turns}

    def at_ms(seq: int) -> str:
        return _clock(starts.get(seq)) or f"event #{seq}"

    for r in reviews:
        at, row = _clock(r.anchor.at_ms) or f"event #{r.anchor.seq}", row_id.get(r.anchor.seq, "")
        place = f'<a href="#{row}">{at}</a>' if row else at
        earlier = ""
        if r.passages[0].read_with:
            links = ", ".join(
                f'<a href="#{row_id[e.seq]}">{_WHO[e.role].lower()} {at_ms(e.seq)}</a>'
                if e.seq in row_id
                else f"{_WHO[e.role].lower()} {at_ms(e.seq)}"
                for e in r.passages[0].read_with
            )
            earlier = f"<small>Read together with: {links}.</small>"
        views = ", ".join(f"{p.view} {p.score}" for p in r.passages)
        need = "" if r.required else " Optional in this profile."
        waiver = ""
        if r.waiver:
            waiver = f"<small>Waiver {esc(r.waiver.status)}, expires {esc(r.waiver.expires)}. The review stays visible.</small>"
        out.append(
            f'<article class="card review" id="{r.id}" data-rule="{r.rule_id}" data-severity="review" data-row="{row}">'
            f'<h3><span class="inconclusive">{r.rule_id}</span> {esc(audit.cfg.rules[r.rule_id].title)} '
            f'<span class="badge">Local model, needs review</span></h3><p>{esc(r.message)}</p>'
            f"<small>At {place}. {esc(_HEARD.get(r.delivery, ''))}{need}</small>"
            f"<small>{esc(r.label)}: “{esc(r.statement)}” score {r.score} of 1000, threshold {r.threshold}. Views: {esc(views)}"
            f"{f', {r.agreeing_views} in total' if r.agreeing_views > len(r.passages) else ''}</small>{earlier}"
            f"{waiver}<small>Waiver ID: {r.waiver_id}</small></article>"
        )
    return "".join(out)


def _call(audit: Audit, call: AuditedCall, number: int, triage: TriageReport | None) -> str:
    assert call.result
    result, view = call.result, call.analysis.view
    findings = [f for _, f in call.findings]
    reviews = [r for r in triage.findings if r.call == result.call] if triage else []
    unread = [c for c in triage.coverage if c.call == result.call and c.gaps] if triage else []
    axis = _Axis(call)
    row_id = {t.seq: f"c{number}-s{t.seq}" for t in view.turns}
    for c in view.calls:
        row_id[c.call_seq] = f"c{number}-s{c.call_seq}"
    lookup = dict(row_id)
    for c in view.calls:
        if c.result_seq is not None:
            lookup[c.result_seq] = row_id[c.call_seq]
    rules = "".join(f'<li>{r} <b class="{o}">{o.replace("_", " ")}</b></li>' for r, o in result.rules.items())
    gaps = [o for o in result.obligations if o.outcome == "inconclusive"]
    gap_box = ""
    if gaps:
        lines = sorted(
            {
                f"{o.rule_id} {o.check.replace('_', ' ')}: missing {', '.join(o.missing_evidence)}"
                + (f" (blocked by {o.blocked_by})" if o.blocked_by else "")
                + ("" if o.required else " (optional in this profile)")
                for o in gaps
            }
        )
        gap_box = f'<div class="gaps"><b>Could not be judged</b><ul>{"".join(f"<li>{esc(x)}</li>" for x in lines)}</ul></div>'
    if unread:
        text = ", ".join(x.replace("_", " ") for x in unread[0].gaps)
        gap_box += (
            f'<div class="gaps"><b>Not fully read by the local model</b><ul><li>{esc(text)}</li></ul></div>'
        )
    empty = "" if findings or gaps or reviews or unread else '<p class="meta">No findings on this call.</p>'
    timing = "simulated timing" if result.timing_mode == "simulated" else f"{result.timing_mode} timing"
    return (
        f'<section class="call" id="call-{number}" data-span="{axis.span}" data-timed="{int(axis.timed)}">'
        f"<h2>{esc(result.scenario_id or result.call_id)}</h2>"
        f'<p class="meta">{esc(result.call_id)}, {esc(result.adapter)} adapter, {esc(timing)}</p>'
        f'<ul class="rules">{rules}</ul>{_timeline(call, axis, findings, reviews)}'
        f'<div class="split">{_transcript(call, axis, findings, row_id, reviews)}'
        f"<div>{gap_box}{_cards(audit, findings, lookup)}{_review_cards(audit, call, reviews, lookup)}{empty}</div></div></section>"
    )


def _nav(call: AuditedCall, number: int, triage: TriageReport | None) -> str:
    assert call.result
    errors = sum(f.severity == "error" for _, f in call.findings)
    gaps = any(o.outcome == "inconclusive" and o.required for o in call.result.obligations)
    review = False
    if triage:
        ref = call.result.call
        gaps = gaps or any(c.call == ref and c.gaps for c in triage.coverage)
        review = any(
            r.call == ref and r.required and not (r.waiver and r.waiver.status == "active")
            for r in triage.findings
        )
    if errors:
        state = f'<span class="count fail">{errors} failed</span>'
    elif gaps:
        state = '<span class="count inconclusive">gaps</span>'
    elif review:
        state = '<span class="count inconclusive">review</span>'
    else:
        state = '<span class="count pass">passed</span>'
    return f'<a href="#call-{number}"><span>{esc(call.result.scenario_id or call.result.call_id)}</span>{state}</a>'


def _provenance(t: TriageReport) -> str:
    s, p = t.summary, t.provenance
    return (
        f'<p class="meta">Local triage: {s.reviews} reviews, {s.gating} need a person, {s.waived} waived, '
        f"{s.incomplete_calls} calls not fully read. Model {esc(p.model)}, revision {esc(p.revision[:12])}, "
        f"sha256 {esc(p.model_sha256[:16])}, {esc(p.runtime)}, {esc(p.isolation)}. "
        f"Decision digest {esc(p.decision_digest[:16])}.</p>"
    )


def render(audit: Audit, composed: TriagedAuditReport | None = None) -> str:
    r = audit.report
    triage = composed.triage if composed else None
    verdict = composed.verdict if composed else r.verdict
    css, js = _asset("app.css"), _asset("app.js")
    csp = f"default-src 'none'; style-src {_csp_hash(css)}; script-src {_csp_hash(js)}; base-uri 'none'; form-action 'none'"
    word = {"pass": "Passed", "fail": "Failed", "inconclusive": "Inconclusive"}[verdict]
    s, m = r.summary, r.latency
    latency = ""
    if m.samples:
        kind = "Simulated" if m.simulated else "Measured"
        caveat = "" if m.p95_reliable else " Too few samples for a reliable p95."
        latency = (
            f'<p class="meta">{kind} response latency: p50 {m.p50_ms} ms, p95 {m.p95_ms} ms, max {m.max_ms} ms over '
            f"{m.samples} responses in {m.calls} calls.{caveat}</p>"
        )
    run_notes = "".join(f'<p class="fail">{esc(f.message)}</p>' for _, f in audit.run_findings)
    if r.masked:
        privacy = (
            "Detected identifiers are masked. This is not de-identification: treat the file as confidential."
        )
    else:
        privacy = "UNREDACTED: this file contains raw transcript and tool data."
    options = "".join(f"<option>{x}</option>" for x in RULES)
    disabled = f" Disabled rules: {', '.join(r.ruleset.disabled_rules)}." if r.ruleset.disabled_rules else ""
    calls = "".join(_call(audit, c, n + 1, triage) for n, c in enumerate(audit.calls))
    nav = "".join(_nav(c, n + 1, triage) for n, c in enumerate(audit.calls))
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{html.escape(csp, quote=True)}">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="referrer" content="no-referrer">'
        f"<title>voice-trust report: {word}</title><style>{css}</style></head><body>"
        f'<header class="top"><h1>voice-trust: <span class="verdict {verdict}">{word}</span></h1>'
        f'<p class="meta">{s.calls} calls, {s.errors} errors, {s.warnings} warnings, {s.waived} waived, '
        f"{s.inconclusive_required} required checks without enough evidence.</p>{_provenance(triage) if triage else ''}{latency}{run_notes}"
        f'<p class="meta">Profile {esc(r.profile)}. Ruleset {r.ruleset.digest[:16]}.{esc(disabled)} Tool version {esc(r.tool_version)}.</p>'
        f'<p class="note">{esc(privacy)} {esc(r.disclaimer)}{esc(" " + composed.disclaimer) if composed else ""}</p></header>'
        f'<div class="layout"><nav aria-label="Calls">{nav}</nav><main>'
        '<div class="tools" id="tools" hidden><button id="play" type="button">Play</button>'
        f'<input id="scrub" type="range" min="0" max="{WIDTH}" value="0" aria-label="Call position"><output id="clock"></output>'
        '<label>Severity <select id="severity"><option value="">All</option><option>error</option><option>warning</option>'
        f"{'<option>review</option>' if triage else ''}</select>"
        f'</label><label>Rule <select id="rule"><option value="">All</option>{options}</select></label>'
        f"<span>Press j or k to step through findings.</span></div>{calls}</main></div>"
        f"<script>{js}</script></body></html>\n"
    )
