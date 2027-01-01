"""Vendor mappings, checked against public SDK types and docs on 2026-12-31.

All are experimental until exercised with scrubbed real exports. Each states what its source cannot show.
"""

from __future__ import annotations

from typing import Any

from voice_trust.adapters.base import Adapter, Builder, as_ms, items, need
from voice_trust.errors import InputError
from voice_trust.model.trace import CallTrace

VERSION = "0.1.0"


def _obj(raw: Any) -> dict[str, Any]:
    first = raw[0] if isinstance(raw, list) and raw else raw
    return first if isinstance(first, dict) else {}


# ---- Retell: GET /v2/get-call -------------------------------------------------------------------


def _retell_detect(raw: Any) -> bool:
    o = _obj(raw)
    return "transcript_with_tool_calls" in o or ("transcript_object" in o and "call_id" in o)


def _retell(raw: Any) -> list[CallTrace]:
    out = []
    for call in items(raw):
        need(call, dict, "Retell call")
        b = Builder("retell", VERSION, str(call.get("call_id", "")))
        if call.get("direction") in {"inbound", "outbound"}:
            b.metadata["direction"] = call["direction"]
        woven = call.get("transcript_with_tool_calls")
        main = woven if woven is not None else call.get("transcript_object")
        need(main, list, "Retell transcript")
        ended = call.get("end_timestamp") is not None
        pre, post = (
            call.get("pre_session_transcript_with_tool_calls"),
            call.get("post_session_transcript_with_tool_calls"),
        )
        timed = True
        for phase, entries in (
            ("pre_session", pre or []),
            ("in_session", main),
            ("post_session", post or []),
        ):
            for e in entries:
                need(e, dict, "Retell transcript entry")
                role = e.get("role")
                if role in {"agent", "user", "transfer_target"}:
                    words = [w for w in e.get("words") or [] if isinstance(w, dict)]
                    start = as_ms(words[0].get("start")) if words else None
                    end = as_ms(words[-1].get("end")) if words else None
                    timed &= start is not None and end is not None
                    if start is not None and end is not None and end < start:
                        start = end = None
                        timed = False
                    meta = e.get("metadata") or {}
                    extra: dict[str, Any] = {"start_ms": start, "end_ms": end}
                    if role == "agent" and meta.get("interrupted") is True:
                        # The export says it was cut off, not where.
                        extra |= {"playback": {"status": "partial"}, "interruption": {}}
                    b.turn(
                        {"agent": "agent", "user": "caller", "transfer_target": "human_agent"}[role],
                        str(e.get("content", "")),
                        **extra,
                    )
                elif role == "tool_call_invocation":
                    b.invoke(str(e.get("tool_call_id")), str(e.get("name")), e.get("arguments"), phase=phase)
                elif role == "tool_call_result":
                    flag = e.get("successful")
                    b.result(
                        str(e.get("tool_call_id")),
                        e.get("content"),
                        {True: "ok", False: "error"}.get(flag, "unknown"),
                    )
        out.append(
            b.build(
                {
                    # Word times are documented as approximate, so order and time are observed, not causal.
                    "ordering": "observed",
                    "clock": "unknown",
                    "turn_timing": "full" if timed else "partial",
                    "tool_calls": "full" if woven is not None else "none",
                    "tool_payloads": "full" if woven is not None else "none",
                    # These channels appear only after the call ends, and only if such tools ran.
                    "pre_session_tools": "full" if pre is not None or ended else "none",
                    "post_session_tools": "full" if post is not None else "partial" if ended else "none",
                    "tool_timing": "none",
                    "playback": "partial",
                    "interruptions": "partial",
                    "speakers": "none",
                    "lifecycle": "none",
                }
            )
        )
    return out


# ---- Vapi: GET /call/{id} -----------------------------------------------------------------------


def _vapi_messages(o: dict[str, Any]) -> Any:
    artifact = o.get("artifact")
    return artifact.get("messages") if isinstance(artifact, dict) else o.get("messages")


def _vapi_detect(raw: Any) -> bool:
    messages = _vapi_messages(_obj(raw))
    return isinstance(messages, list) and any(
        isinstance(m, dict) and "secondsFromStart" in m for m in messages
    )


def _vapi(raw: Any) -> list[CallTrace]:
    out = []
    for call in items(raw):
        need(call, dict, "Vapi call")
        b = Builder("vapi", VERSION, str(call.get("id", "")))
        timed = True
        for m in need(_vapi_messages(call), list, "Vapi artifact.messages"):
            need(m, dict, "Vapi message")
            role = m.get("role")
            start = as_ms(m.get("secondsFromStart"))
            if role in {"bot", "assistant", "user"}:
                length = as_ms(m.get("duration"))
                end = start + length if start is not None and length is not None else None
                timed &= end is not None
                # A security filter may rewrite caller text; audit what the caller actually said.
                text = m.get("originalMessage") if m.get("isFiltered") is True else None
                # `time` and `endTime` have no documented unit, and BotMessage has no `interrupted` field.
                b.turn(
                    "caller" if role == "user" else "agent",
                    str(text or m.get("message", "")),
                    start_ms=start,
                    end_ms=end,
                    speaker_id=m.get("speakerLabel") if role == "user" else m.get("assistantId"),
                )
            elif isinstance(m.get("toolCalls"), list):
                for c in m["toolCalls"]:
                    fn = c.get("function") if isinstance(c, dict) else None
                    if not isinstance(fn, dict):
                        raise InputError("Vapi tool call has no function object")
                    b.invoke(str(c.get("id")), str(fn.get("name")), fn.get("arguments"), start_ms=start)
            elif "toolCallId" in m:
                b.result(str(m["toolCallId"]), m.get("result"), "unknown", end_ms=start)
        out.append(
            b.build(
                {
                    "ordering": "observed",
                    "clock": "single" if timed else "unknown",
                    "turn_timing": "full" if timed else "partial",
                    "tool_calls": "full",
                    "tool_payloads": "full",
                    "tool_timing": "partial",
                    "pre_session_tools": "none",
                    "post_session_tools": "none",
                    "playback": "none",
                    "interruptions": "none",
                    "speakers": "partial",
                    "lifecycle": "none",
                }
            )
        )
    return out


# ---- LiveKit Agents: SessionReport.to_dict() ----------------------------------------------------


def _livekit_detect(raw: Any) -> bool:
    history = _obj(raw).get("chat_history")
    return isinstance(history, dict) and isinstance(history.get("items"), list)


def _livekit(raw: Any) -> list[CallTrace]:
    out = []
    for report in items(raw):
        need(report, dict, "LiveKit session report")
        b = Builder("livekit", VERSION, str(report.get("job_id") or report.get("room_id") or ""))
        entries = need(
            need(report.get("chat_history"), dict, "LiveKit chat_history").get("items"), list, "LiveKit items"
        )
        stamps = [
            v
            for e in entries
            if isinstance(e, dict)
            for v in (e.get("created_at"), *(e.get("metrics") or {}).values())
            if isinstance(v, int | float) and not isinstance(v, bool) and v > 1e9
        ]
        origin = min(stamps, default=0.0)

        def offset(value: Any, origin: float = origin) -> int | None:
            return as_ms(value - origin) if isinstance(value, int | float) and value > 1e9 else None

        timed = flagged = True
        for e in entries:
            need(e, dict, "LiveKit item")
            kind = e.get("type")
            if kind == "message" and e.get("role") in {"user", "assistant"}:
                metrics = e.get("metrics") or {}
                text = " ".join(c for c in e.get("content") or [] if isinstance(c, str))
                start, end = (
                    offset(metrics.get("started_speaking_at")),
                    offset(metrics.get("stopped_speaking_at")),
                )
                timed &= start is not None and end is not None
                extra: dict[str, Any] = {"start_ms": start, "end_ms": end}
                if e["role"] == "assistant":
                    # Only e2e_latency spans "caller stopped" to "agent began". TTFT/TTFB measure other things.
                    extra |= {
                        "latency_ms": as_ms(metrics.get("e2e_latency")),
                        "ttfb_ms": as_ms(metrics.get("tts_node_ttfb")),
                    }
                    if e.get("interrupted") is True:
                        extra |= {"playback": {"status": "partial"}, "interruption": {}}
                    elif e.get("interrupted") is False:
                        extra["playback"] = {"status": "complete"}
                    else:  # an older or trimmed export: absence of the flag says nothing
                        flagged = False
                        extra["playback"] = {"status": "unknown"}
                b.turn("caller" if e["role"] == "user" else "agent", text, **extra)
            elif kind == "function_call":
                b.invoke(str(e.get("call_id")), str(e.get("name")), e.get("arguments"))
            elif kind == "function_call_output":
                flag = e.get("is_error")
                b.result(
                    str(e.get("call_id")), e.get("output"), {True: "error", False: "ok"}.get(flag, "unknown")
                )
        out.append(
            b.build(
                {
                    "ordering": "observed",
                    "clock": "single" if stamps else "unknown",
                    "turn_timing": "full" if timed else "partial",
                    "tool_calls": "full",
                    "tool_payloads": "full",
                    "tool_timing": "none",
                    "pre_session_tools": "none",
                    "post_session_tools": "none",
                    "playback": "full" if flagged else "partial",
                    "interruptions": "partial",
                    "speakers": "none",
                    "lifecycle": "none",
                }
            )
        )
    return out


# ---- Recorder envelope: {"t_ms": 0, "direction": "in"|"out", "payload": {...}} per line ----------


def _envelopes(raw: Any) -> list[dict[str, Any]]:
    ok = (
        isinstance(raw, list)
        and raw
        and all(isinstance(e, dict) and isinstance(e.get("payload"), dict) for e in raw)
    )
    return raw if ok else []


def _stamp(e: dict[str, Any]) -> int | None:
    t = e.get("t_ms")
    return t if isinstance(t, int) and not isinstance(t, bool) and t >= 0 else None


def _openai_detect(raw: Any) -> bool:
    kinds = {str(e["payload"].get("type", "")) for e in _envelopes(raw)}
    return any(
        k.startswith(("conversation.item.", "input_audio_buffer.", "response.", "session.")) for k in kinds
    )


def _openai(raw: Any) -> list[CallTrace]:
    """Correlates items by ID. Events can arrive in any order, so whichever comes first opens the entry."""
    log = _envelopes(raw)
    session = next(
        (
            e["payload"].get("session", {}).get("id")
            for e in log
            if isinstance(e["payload"].get("session"), dict)
        ),
        None,
    )
    b = Builder("openai_realtime", VERSION, str(session or "openai-session"))
    order: list[str] = []
    seen: dict[str, dict[str, Any]] = {}
    speech: dict[str, dict[str, int | None]] = {}

    def item_text(item: dict[str, Any]) -> str:
        parts = [
            c.get("transcript") or c.get("text") or ""
            for c in item.get("content") or []
            if isinstance(c, dict)
        ]
        return " ".join(p for p in parts if p)

    def entry_for(key: str, at: int | None, role: str = "") -> dict[str, Any]:
        if key not in seen:
            order.append(key)
            seen[key] = {"at": at, "texts": [], "cut": False, "item": None, "role": role}
        return seen[key]

    def heard(entry: dict[str, Any], text: str) -> None:
        if text and (not entry["texts"] or entry["texts"][-1] != text):
            entry["texts"].append(text)

    for e in log:
        p, at = e["payload"], _stamp(e)
        kind = str(p.get("type", ""))
        item = p.get("item")
        if (
            isinstance(item, dict)
            and item.get("id")
            and (
                kind
                in {
                    "conversation.item.added",
                    "conversation.item.created",
                    "conversation.item.done",
                    "conversation.item.create",
                    "response.output_item.done",
                }
            )
        ):
            entry = entry_for(str(item["id"]), at)
            entry["item"] = item
            heard(entry, item_text(item))
            if item.get("type") == "function_call_output":
                entry["at"] = at
        key = str(p.get("item_id") or "")
        if kind == "conversation.item.input_audio_transcription.completed" and key:
            heard(entry_for(key, at, "user"), str(p.get("transcript", "")))
        elif kind in {"response.output_audio_transcript.done", "response.audio_transcript.done"} and key:
            heard(entry_for(key, at, "assistant"), str(p.get("transcript", "")))
        elif kind == "conversation.item.truncated" and key:
            # audio_end_ms is an offset into this item's audio. It does not identify the words heard.
            entry_for(key, at, "assistant")["cut"] = True
        elif kind == "input_audio_buffer.speech_started":
            speech.setdefault(key, {})["start"] = p.get("audio_start_ms")
        elif kind == "input_audio_buffer.speech_stopped":
            speech.setdefault(key, {})["end"] = p.get("audio_end_ms")
    for key in order:
        entry = seen[key]
        # A transcript whose item was never logged is still something that was said.
        item = entry["item"] or {"type": "message", "role": entry["role"]}
        kind = item.get("type")
        if kind == "message" and item.get("role") in {"user", "assistant"}:
            extra: dict[str, Any] = {}
            if item["role"] == "assistant":
                extra["playback"] = {"status": "partial" if entry["cut"] else "unknown"}
                if entry["cut"]:
                    extra["interruption"] = {}
            role = "caller" if item["role"] == "user" else "agent"
            b.spoken(role, entry["texts"], entry["item"] is not None, **extra)
        elif kind == "function_call":
            b.invoke(
                str(item.get("call_id")), str(item.get("name")), item.get("arguments"), start_ms=entry["at"]
            )
        elif kind == "function_call_output":
            # The client wrote this output. The protocol carries no execution status.
            b.result(str(item.get("call_id")), item.get("output"), "unknown", end_ms=entry["at"])
    return [
        b.build(
            {
                "ordering": "observed",
                # Buffer offsets, truncation offsets and recorder time are three clocks.
                "clock": "multiple",
                "turn_timing": "none",
                "tool_calls": "full",
                "tool_payloads": "full",
                "tool_timing": "partial",
                "pre_session_tools": "none",
                "post_session_tools": "none",
                "playback": "partial",
                "interruptions": "partial",
                "speakers": "none",
                "lifecycle": "none",
            }
        )
    ]


def _twilio_detect(raw: Any) -> bool:
    kinds = {str(e["payload"].get("type", "")) for e in _envelopes(raw)}
    return "setup" in kinds or "prompt" in kinds


def _twilio(raw: Any) -> list[CallTrace]:
    """ConversationRelay messages. Tools appear only if the application logs `tool_call`/`tool_result`.

    Twilio does not document whether partial prompts accumulate. The final prompt stands. Any partial it does
    not extend is kept as a revision, and the call cannot pass on words the source itself disagreed about.
    """
    log = _envelopes(raw)
    call_id = next((e["payload"].get("callSid") for e in log if e["payload"].get("type") == "setup"), None)
    b = Builder("twilio", VERSION, str(call_id or "twilio-session"))
    tokens: list[str] = []
    prompt: list[str] = []
    tools = False

    def flush() -> None:
        nonlocal tokens
        if tokens:
            b.turn("agent", "".join(tokens), playback={"status": "unknown"})
            tokens = []

    for e in log:
        p, at = e["payload"], _stamp(e)
        kind = p.get("type")
        if kind == "prompt":
            flush()
            # Partial prompts are one caller turn, and the final one replaces them.
            prompt.append(str(p.get("voicePrompt", "")))
            if p.get("last", True):
                b.spoken("caller", prompt)
                prompt = []
        elif kind == "text" and e.get("direction") == "out":
            tokens.append(str(p.get("token", "")))
            if p.get("last"):
                flush()
        elif kind == "interrupt":
            flush()
            agent = next((t for t in reversed(b.turns) if t["role"] == "agent"), None)
            if agent:
                agent["playback"] = {"status": "partial"}
                if isinstance(p.get("utteranceUntilInterrupt"), str):
                    agent["playback"]["delivered_text"] = p["utteranceUntilInterrupt"]
                # durationUntilInterruptMs is relative to playback start, so it is not mapped to call time.
                agent["interruption"] = {}
        elif kind == "tool_call":
            tools = True
            flush()
            b.invoke(str(p.get("id")), str(p.get("name")), p.get("arguments"), start_ms=at)
        elif kind == "tool_result":
            tools = True
            status = p.get("status")
            b.result(
                str(p.get("id")),
                p.get("response"),
                status if status in {"ok", "error", "timeout"} else "unknown",
                end_ms=at,
            )
    if prompt:
        b.spoken("caller", prompt, finished=False)
    flush()
    return [
        b.build(
            {
                "ordering": "observed",
                "clock": "unknown",
                "turn_timing": "none",
                "tool_calls": "partial" if tools else "none",
                "tool_payloads": "partial" if tools else "none",
                "tool_timing": "partial" if tools else "none",
                "pre_session_tools": "none",
                "post_session_tools": "none",
                "playback": "partial",
                "interruptions": "full",
                "speakers": "none",
                "lifecycle": "none",
            }
        )
    ]


VENDORS = (
    Adapter("retell", VERSION, "experimental", _retell_detect, _retell),
    Adapter("vapi", VERSION, "experimental", _vapi_detect, _vapi),
    Adapter("livekit", VERSION, "experimental", _livekit_detect, _livekit),
    Adapter("openai_realtime", VERSION, "experimental", _openai_detect, _openai),
    Adapter("twilio", VERSION, "experimental", _twilio_detect, _twilio),
)
