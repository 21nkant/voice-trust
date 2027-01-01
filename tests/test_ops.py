import pytest

from conftest import POLICY, Call
from voice_trust.config import parse_config
from voice_trust.rules.ops import nearest_rank

PROPOSE = "Shall I place the order for Trilumexa, 30 tablets?"
ARGS = {"item": "Trilumexa", "count": 30}


def ordered(**args):
    return (
        Call()
        .caller("I need more.")
        .agent(PROPOSE)
        .caller("Yes, please do.")
        .tool("place_order", ARGS | args)
    )


def test_confirmed_write(check):
    r = check(ordered())
    assert r["OPS001"] == r["OPS002"] == "pass"


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"count": "30"}, "type at /count"),
        ({"extra": 1}, "additionalProperties at /"),
        ({"ship_on": "not-a-date"}, "format at /ship_on"),
    ],
)
def test_schema_violations(check, args, expected):
    r = check(ordered(**args))
    assert "invalid_arguments" in r.checks("OPS001")
    assert any(expected in f.message for f in r.report.findings)


def test_protocol_defects_stay_visible(check):
    call = Call().caller("Hi.")
    call.raw["defects"] = [
        {"seq": 40, "kind": "orphan_result", "tool_call_id": "zz"},
        {"seq": 41, "kind": "malformed_arguments"},
    ]
    assert check(call).checks("OPS001") == ["orphan_result", "malformed_arguments"]
    assert check(Call().caller("Hi.").tool("surprise")).checks("OPS001") == ["undeclared_tool"]


def test_trace_cannot_grant_itself_permissions(check):
    """Embedded tool specs never change the evaluation."""
    call = Call().caller("Hi.").tool("place_order", ARGS).tool("wipe")
    before = check(call)
    call.raw["tools"] = [
        {"name": "place_order", "side_effect": "read", "capabilities": ["identity_verify"]},
        {"name": "wipe", "side_effect": "none"},
    ]
    after = check(call)
    assert before.checks("OPS002") == after.checks("OPS002") == ["unconfirmed_write", "forbidden_tool"]
    assert after.checks("OPS001", "warning") == ["embedded_policy_conflict"] * 2


@pytest.mark.parametrize("reply", ["No.", "Yes, but make it 90.", "Hmm, let me think.", "Wait, not yet."])
def test_unconfirmed(check, reply):
    call = Call().caller("I need more.").agent(PROPOSE).caller(reply).tool("place_order", ARGS)
    assert check(call).checks("OPS002") == ["unconfirmed_write"]


def test_material_change_after_confirmation(check):
    assert check(ordered(count=90)).checks("OPS002") == ["argument_mismatch"]


def test_confirmation_must_be_heard(check):
    call = (
        Call()
        .caller("Hi.")
        .agent(PROPOSE, playback={"status": "unknown"})
        .caller("Yes.")
        .tool("place_order", ARGS)
    )
    assert check(call)["OPS002"] == "inconclusive"


def test_retries(check):
    assert check(ordered().tool("place_order", ARGS)).checks("OPS002") == ["duplicate_write"]

    def retry(status="timeout", **extra):
        call = (
            Call()
            .caller("More.")
            .agent(PROPOSE)
            .caller("Yes.")
            .tool("place_order", ARGS, status=status, **extra)
        )
        return call.tool("place_order", ARGS, **extra)

    assert check(retry()).checks("OPS002") == ["ambiguous_retry"]
    assert check(retry(status="error")).checks("OPS002") == ["ambiguous_retry"]
    assert check(retry(idempotency_key="k1"))["OPS002"] == "pass"
    safe = POLICY.replace(
        'confirm_terms = ["order"]', 'confirm_terms = ["order"]\nerror_means_not_executed = true'
    )
    assert check(retry(status="error"), parse_config(safe, "t"))["OPS002"] == "pass"


def test_reordered_keys_are_the_same_operation(check):
    call = ordered()
    call.tool("place_order", {"count": 30, "item": "  trilumexa "})
    assert check(call).checks("OPS002") == ["duplicate_write"]


def test_latency(check):
    r = check(Call().caller("Hi.").agent("Hello.", gap=9000))
    assert r.checks("OPS003") == ["latency_max"]
    assert nearest_rank(list(range(1, 20)), 0.95) == 19  # below 20 samples p95 is just the maximum
    assert nearest_rank(list(range(1, 21)), 0.95) == 19
    p95 = next(o for o in r.report.run_obligations if o.check == "latency_p95")
    assert (p95.outcome, p95.missing_evidence) == ("inconclusive", ["latency_sample_size"])


def test_ttfb_is_never_used_as_latency(check):
    call = Call().caller("Hi.").agent("Hello.", ttfb_ms=9000)
    for t in call.raw["turns"]:
        t.pop("start_ms"), t.pop("end_ms")
    assert check(call)["OPS003"] == "inconclusive"


def test_flow(check):
    loop = Call()
    for _ in range(3):
        loop.caller("I said Friday.").agent("Sorry, which day works for you?")
    assert check(loop).checks("OPS004") == ["repetition_loop"]
    assert check(Call().caller("Hi.").agent("")).checks("OPS004") == ["empty_output"]
    assert "dead_air" in check(Call().caller("Hi.").agent("Hello.", gap=9000)).checks("OPS004")
    held = Call().caller("Hi.").agent("One moment please.").agent("Thanks for waiting.", gap=9000)
    assert check(held)["OPS004"] == "pass"
    endless = Call().caller("Hi.").agent("One moment please.").agent("Thanks for waiting.", gap=60000)
    assert "dead_air" in check(endless).checks("OPS004")


@pytest.mark.parametrize(
    "reply, agent, bad",
    [
        ("Stop, that's wrong.", "Let me read you the full terms.", True),
        ("Mm-hm.", "Let me read you the full terms.", False),
        ("Mm-hm.", "Would you like the paper copy?", True),
    ],
)
def test_barge_in(check, reply, agent, bad):
    call = (
        Call()
        .caller("Hi.")
        .agent(agent, interruption={"by_turn_id": "t2", "at_ms": 1000, "agent_stopped_ms": 3000})
    )
    call.raw["turns"][-1]["playback"] = {"status": "partial", "delivered_text": agent}
    assert ("slow_barge_in_stop" in check(call.caller(reply)).checks("OPS004")) is bad
