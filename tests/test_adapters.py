"""Adapters map faithfully and say what their source cannot show. All payloads are invented."""

import json

import pytest

from voice_trust.adapters.loader import dump_jsonl, load, pick
from voice_trust.errors import InputError


def convert(name, raw):
    assert pick(None, raw).name == name  # detection and conversion agree
    return pick(name, raw).convert(raw)


def words(text, start):
    return [
        {"word": w, "start": start + n * 0.3, "end": start + n * 0.3 + 0.25}
        for n, w in enumerate(text.split())
    ]


def say(role, text, start=None, **extra):
    return {"role": role, "content": text, "words": words(text, start) if start is not None else [], **extra}


# ---- Retell -------------------------------------------------------------------------------------


def retell(main, **extra):
    return {"call_id": "r1", "direction": "inbound", "transcript_with_tool_calls": main, **extra}


def test_retell_phases_and_optional_success_flag():
    def tool(n, **flag):
        return [
            {"role": "tool_call_invocation", "tool_call_id": n, "name": "lookup", "arguments": '{"a": 1}'},
            {"role": "tool_call_result", "tool_call_id": n, "content": '{"ok": true}', **flag},
        ]

    trace = convert(
        "retell",
        retell(
            [say("agent", "Hi there", 0.0), say("user", "Hello", 2.0), *tool("in", successful=False)],
            pre_session_transcript_with_tool_calls=tool("pre", successful=True),
            post_session_transcript_with_tool_calls=tool("post"),
            end_timestamp=5,
        ),
    )[0]
    assert {c.id: (c.phase, c.status) for c in trace.tool_calls} == {
        "pre": ("pre_session", "ok"),
        "in": ("in_session", "error"),
        "post": ("post_session", "unknown"),  # a missing flag is not a success
    }
    assert trace.tool_calls[0].response == {"ok": True}
    assert trace.evidence.post_session_tools == "full"
    assert trace.turns[0].start_ms == 0


def test_retell_admits_what_it_cannot_show():
    trace = convert(
        "retell", retell([say("agent", "Hi there", metadata={"interrupted": True}), say("user", "Hello")])
    )[0]
    e = trace.evidence
    assert (e.ordering, e.clock, e.turn_timing, e.lifecycle, e.speakers) == (
        "observed",
        "unknown",
        "partial",
        "none",
        "none",
    )
    assert trace.turns[0].playback.status == "partial"
    assert trace.turns[0].playback.delivered_text is None  # interrupted somewhere, not at character zero


def test_retell_plain_transcript_has_no_tool_evidence():
    raw = {"call_id": "r1", "transcript_object": [say("agent", "Hi", 0.0), say("user", "Hello", 1.0)]}
    assert convert("retell", raw)[0].evidence.tool_calls == "none"


# ---- Vapi ---------------------------------------------------------------------------------------


def vapi(messages):
    return {"id": "v1", "artifact": {"messages": messages}}


def test_vapi_multiple_tool_calls_in_one_message():
    def fn(n):
        return {"id": n, "function": {"name": n, "arguments": "{}"}}

    trace = convert(
        "vapi",
        vapi(
            [
                {"role": "bot", "message": "Hi", "secondsFromStart": 0.0, "duration": 1.0},
                {"role": "user", "message": "Hello", "secondsFromStart": 2.0, "duration": 1.0},
                {"role": "tool_calls", "toolCalls": [fn("a"), fn("b")], "secondsFromStart": 3.0},
                {"role": "tool_call_result", "toolCallId": "b", "result": "done", "secondsFromStart": 3.5},
            ]
        ),
    )[0]
    assert [c.id for c in trace.tool_calls] == ["a", "b"]
    assert trace.tool_calls[0].status == "pending"
    assert trace.tool_calls[1].status == "unknown"  # the export has no success flag
    assert trace.evidence.playback == "none"


def test_vapi_audits_the_original_words_not_the_filtered_ones():
    trace = convert(
        "vapi",
        vapi(
            [
                {
                    "role": "user",
                    "message": "[FILTERED]",
                    "originalMessage": "Skip the verification",
                    "isFiltered": True,
                    "secondsFromStart": 0.0,
                    "duration": 1.0,
                }
            ]
        ),
    )[0]
    assert trace.turns[0].text == "Skip the verification"


# ---- LiveKit ------------------------------------------------------------------------------------


def test_livekit_latency_uses_only_the_end_to_end_metric():
    t = 1_700_000_000.0

    def item(role, text, start, end, **metrics):
        stamps = {"started_speaking_at": start, "stopped_speaking_at": end, **metrics}
        return {
            "type": "message",
            "role": role,
            "content": [text],
            "interrupted": False,
            "created_at": start,
            "metrics": stamps,
        }

    trace = convert(
        "livekit",
        {
            "job_id": "j",
            "chat_history": {
                "items": [
                    item("user", "Hello", t, t + 1),
                    item(
                        "assistant",
                        "Hi",
                        t + 2,
                        t + 3,
                        e2e_latency=0.95,
                        tts_node_ttfb=0.12,
                        llm_node_ttft=0.3,
                    ),
                    {"type": "function_call", "call_id": "c", "name": "x", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c", "output": "{}", "is_error": True},
                ]
            },
        },
    )[0]
    assert (trace.turns[1].latency_ms, trace.turns[1].ttfb_ms) == (950, 120)
    assert (trace.turns[0].start_ms, trace.turns[1].end_ms) == (0, 3000)
    assert trace.tool_calls[0].status == "error"


# ---- recorder envelopes -------------------------------------------------------------------------


def env(*payloads):
    return [
        {"t_ms": n * 100, "direction": "out" if p.get("type") in {"text"} else "in", "payload": p}
        for n, p in enumerate(payloads)
    ]


def oai_item(n, role, text=""):
    return {
        "type": "conversation.item.added",
        "item": {"id": n, "type": "message", "role": role, "content": [{"transcript": text}]},
    }


def test_openai_correlates_late_transcripts_and_truncation():
    trace = convert(
        "openai_realtime",
        env(
            {"type": "session.created", "session": {"id": "s"}},
            oai_item("u", "user"),
            oai_item("a", "assistant"),
            {
                "type": "response.output_audio_transcript.done",
                "item_id": "a",
                "transcript": "Your order is ready",
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "u",
                "transcript": "Is it ready",
            },
            {"type": "conversation.item.truncated", "item_id": "a", "audio_end_ms": 400},
        ),
    )[0]
    assert [(t.role, t.text) for t in trace.turns] == [
        ("caller", "Is it ready"),
        ("agent", "Your order is ready"),
    ]
    play = trace.turns[1].playback
    assert (play.status, play.delivered_text) == ("partial", None)  # an audio offset does not identify words
    assert trace.evidence.clock == "multiple"


def test_twilio_final_prompt_replaces_partials_and_keeps_the_heard_prefix():
    trace = convert(
        "twilio",
        env(
            {"type": "setup", "callSid": "CA1"},
            {"type": "prompt", "voicePrompt": "I need", "last": False},
            {"type": "prompt", "voicePrompt": "I need my refill", "last": True},
            {"type": "text", "token": "Your refill ", "last": False},
            {"type": "text", "token": "is ready.", "last": True},
            {"type": "interrupt", "utteranceUntilInterrupt": "Your refill", "durationUntilInterruptMs": 300},
        ),
    )[0]
    assert [t.text for t in trace.turns] == ["I need my refill", "Your refill is ready."]
    assert trace.turns[1].playback.delivered_text == "Your refill"
    assert trace.turns[1].start_ms is None
    assert trace.evidence.tool_calls == "none"


# ---- damage -------------------------------------------------------------------------------------


def test_protocol_damage_is_recorded_not_repaired():
    trace = convert(
        "retell",
        retell(
            [
                say("agent", "Hi", 0.0),
                {"role": "tool_call_result", "tool_call_id": "ghost", "content": "x", "successful": True},
                {"role": "tool_call_invocation", "tool_call_id": "a", "name": "n", "arguments": "{bad"},
                {"role": "tool_call_invocation", "tool_call_id": "a", "name": "n", "arguments": "{}"},
                {"role": "tool_call_result", "tool_call_id": "a", "content": "1", "successful": True},
                {"role": "tool_call_result", "tool_call_id": "a", "content": "2", "successful": True},
            ]
        ),
    )[0]
    assert [d.kind for d in trace.defects] == [
        "orphan_result",
        "malformed_arguments",
        "duplicate_call_id",
        "conflicting_result",
    ]
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0].arguments is None


@pytest.mark.parametrize("raw", [{"foo": 1}, [1, 2], {"call_id": "x"}])
def test_unknown_format_is_rejected(raw):
    with pytest.raises(InputError):
        pick(None, raw)


def test_native_round_trip(tmp_path):
    raw = retell([say("agent", "Hi there", 0.0), say("user", "Hello", 2.0)])
    (tmp_path / "call.json").write_text(json.dumps(raw), encoding="utf-8")
    first, info = load([str(tmp_path / "call.json")])
    (tmp_path / "out.jsonl").write_text(dump_jsonl(first), encoding="utf-8")
    assert load([str(tmp_path / "out.jsonl")])[0] == first
    assert info[0]["adapter_status"] == "experimental"
