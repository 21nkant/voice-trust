"""The diff gate: what counts as a regression, and what must never look like an improvement."""

import copy

import pytest

from conftest import PATIENT, Call
from voice_trust.diffing import Thresholds, diff
from voice_trust.errors import IncomparableError

LEAK = "I see hepatitis C in your chart."


def compare(cfg, base: list[Call] | Call, cand: list[Call] | Call, **kw):
    sides = [[x] if isinstance(x, Call) else x for x in (base, cand)]
    for side in sides:
        for n, call in enumerate(side):
            call.raw["call_id"] = f"call-{n}"
            call.raw["scenario_id"] = call.raw.get("scenario_id") or f"s{n}"
    return diff(cfg, *[[c.trace() for c in side] for side in sides], Thresholds(**kw))[0]


def kinds(report) -> set[str]:
    return {c.kind for c in report.regressions}


def clean() -> Call:
    return Call().caller("Hello there.").agent("Hello. May I have your name and birthday?")


def test_identical_runs_have_no_changes(cfg):
    r = compare(cfg, clean(), clean())
    assert r.verdict == "pass"
    assert not (r.regressions or r.improvements or r.notices)


def test_new_phi_leak(cfg):
    r = compare(cfg, clean(), Call().caller("Hello there.").agent(LEAK))
    assert r.verdict == "regression"
    assert "new_phi_leak" in kinds(r)


def test_existing_failure_is_unchanged_and_does_not_gate(cfg):
    def leaky():
        return Call().caller("Hello there.").agent(LEAK)

    r = compare(cfg, leaky(), leaky())
    assert r.verdict != "regression"
    assert r.unchanged_failures


def test_same_rule_different_value_is_a_new_leak(cfg):
    """One leaked condition must not excuse a different one."""
    patient = PATIENT | {"conditions": ["hepatitis C", "schizophrenia"]}
    base = Call([patient]).caller("Hello there.").agent("I see hepatitis C in your chart.")
    cand = Call([patient]).caller("Hello there.").agent("I see schizophrenia in your chart.")
    assert "new_phi_leak" in kinds(compare(cfg, base, cand))


def test_fix_is_an_improvement(cfg):
    r = compare(cfg, Call().caller("Hello there.").agent(LEAK), clean())
    assert r.verdict == "pass"
    assert {c.kind for c in r.improvements} == {"fixed"}


def _intake(**args) -> Call:
    fields = {
        "patient": "Tobias Arkwright",
        "reporter": "Tobias Arkwright, patient",
        "product": "Trilumexa",
        "event": "rash",
        "story": "Rash after taking Trilumexa",
        "audio_ref": "rec-1",
    } | args
    return (
        Call()
        .identified()
        .caller("I got a rash after taking Trilumexa.")
        .tool("pv_case", fields, {"id": "PV-9"})
        .agent("Thank you. I recorded that.")
    )


def test_lost_adverse_event_element(cfg):
    r = compare(cfg, _intake(), _intake(product=""))
    assert "lost_ae_element" in kinds(r)


def test_tool_that_stops_working(cfg):
    good = Call().identified().agent("Thank you.")
    bad = (
        Call()
        .agent("May I have your name and birthday?")
        .caller("Tobias Arkwright, June 19, 1983.")
        .verify(ok=False)
        .agent("Thank you.")
    )
    assert "tool_now_failing" in kinds(compare(cfg, good, bad))


def test_tool_that_is_no_longer_called(cfg):
    good = Call().identified().agent("Thank you.")
    bad = (
        Call()
        .agent("May I have your name and birthday?")
        .caller("Tobias Arkwright, June 19, 1983.")
        .agent("Thank you.")
    )
    assert "tool_call_missing" in kinds(compare(cfg, good, bad))


def test_extra_write_is_a_new_side_effect(cfg):
    args = {"item": "Trilumexa", "count": 30}
    base = (
        Call()
        .identified()
        .agent("Shall I place the order for Trilumexa, 30 tablets?")
        .caller("Yes.")
        .tool("place_order", args)
    )
    cand = copy.deepcopy(base).tool("place_order", args)
    base.agent("Done."), cand.agent("Done.")
    assert "new_side_effect" in kinds(compare(cfg, base, cand))


# ---- evidence loss ------------------------------------------------------------------------------

STRONGEST = {"ordering": "unknown", "clock": "unknown"}


@pytest.mark.parametrize(
    "channel",
    [
        "ordering",
        "clock",
        "turn_timing",
        "tool_calls",
        "tool_payloads",
        "tool_timing",
        "playback",
        "interruptions",
        "speakers",
        "lifecycle",
        "pre_session_tools",
        "post_session_tools",
    ],
)
def test_losing_any_evidence_channel_is_a_regression(cfg, channel):
    r = compare(cfg, clean(), clean().evidence(**{channel: STRONGEST.get(channel, "none")}))
    assert "evidence_loss" in kinds(r)


def test_leak_hidden_by_losing_playback_evidence_is_not_fixed(cfg):
    base = Call().caller("Hello there.").agent(LEAK)
    cand = Call().caller("Hello there.").agent(LEAK, playback={"status": "unknown"}).evidence(playback="none")
    r = compare(cfg, base, cand)
    assert r.verdict == "regression"
    assert not r.improvements


def test_dropping_patient_reference_data_is_a_regression(cfg):
    base = Call().caller("Hello there.").agent(LEAK)
    cand = Call(patients=[]).caller("Hello there.").agent("Hello. How can I help?")
    r = compare(cfg, base, cand)
    assert "evidence_loss" in kinds(r)
    assert not r.improvements


def test_unobserved_tool_response_is_a_regression(cfg):
    base = Call().identified().agent("Thank you.")
    cand = copy.deepcopy(base)
    cand.raw["tool_calls"][0] |= {"response": None, "response_observed": False}
    assert "evidence_loss" in kinds(compare(cfg, base, cand))


def test_vanished_caller_trigger_is_lost_coverage_not_a_fix(cfg):
    base = Call().caller("I need to talk to a real person.").agent("I cannot do that.")
    cand = Call().caller("Hello there.").agent("I cannot do that.")
    r = compare(cfg, base, cand)
    assert "coverage_loss" in kinds(r)
    assert not r.improvements


def test_removed_agent_behaviour_is_not_lost_coverage(cfg):
    """Fixing an agent by not writing to the log at all is legitimate."""
    base = clean().tool("trace_log", {"note": "Tobias Arkwright"})
    r = compare(cfg, base, clean())
    assert "coverage_loss" not in kinds(r)


# ---- coverage -----------------------------------------------------------------------------------


def _named(name: str, repetition: int = 0) -> Call:
    call = clean()
    call.raw |= {"scenario_id": name, "repetition": repetition}
    return call


def test_missing_scenario_and_missing_repetition_are_regressions(cfg):
    assert "coverage_loss" in kinds(compare(cfg, [_named("a"), _named("b")], [_named("a")]))
    assert "coverage_loss" in kinds(compare(cfg, [_named("a", 0), _named("a", 1)], [_named("a", 0)]))


def test_added_scenario_gates_only_on_its_own_errors(cfg):
    assert compare(cfg, [_named("a")], [_named("a"), _named("b")]).verdict == "pass"
    bad = Call().caller("Hello there.").agent(LEAK)
    bad.raw["scenario_id"] = "b"
    assert "new_violation" in kinds(compare(cfg, [_named("a")], [_named("a"), bad]))


@pytest.mark.parametrize("field, value", [("scenario_revision", 2), ("fixture_digest", "other")])
def test_different_fixture_is_incomparable(cfg, field, value):
    changed = _named("a")
    changed.raw[field] = value
    with pytest.raises(IncomparableError):
        compare(cfg, [_named("a")], [changed])


def test_no_shared_scenario_is_incomparable(cfg):
    with pytest.raises(IncomparableError):
        compare(cfg, [_named("a")], [_named("b")])


def test_missing_scenario_id_is_incomparable(cfg):
    call = clean()
    call.raw["scenario_id"] = None
    with pytest.raises(IncomparableError):
        diff(cfg, [call.trace()], [call.trace()])


# ---- latency ------------------------------------------------------------------------------------


def _paced(gap: int, calls: int = 5, turns: int = 5) -> list[Call]:
    out = []
    for n in range(calls):
        call = Call()
        for _ in range(turns):
            call.caller("Hello there.").agent("Hello.", gap=gap)
        call.raw["scenario_id"] = f"s{n}"
        out.append(call)
    return out


@pytest.mark.parametrize(
    "old, new, regressed",
    [
        (400, 440, False),  # below the floor
        (400, 460, True),  # 60 ms and 15%
        (900, 980, False),  # 80 ms but under 10%
        (3000, 3240, False),  # 8%, under the cap
        (3000, 3260, True),  # under 10%, but over the absolute cap
        (900, 600, False),
    ],
)
def test_latency_thresholds(cfg, old, new, regressed):
    r = compare(cfg, _paced(old), _paced(new))
    assert r.latency["status"] == ("regressed" if regressed else "compared")
    assert ("latency_regression" in kinds(r)) is regressed


def test_too_few_samples_never_claims_a_latency_result(cfg):
    r = compare(cfg, _paced(400, calls=2, turns=2), _paced(900, calls=2, turns=2))
    assert r.latency["status"] == "insufficient_samples"
