import re

import pytest

from conftest import POLICY, Call
from test_fda import intake
from voice_trust.config import parse_config
from voice_trust.engine.audit import _legacy_waiver_id, waiver_id
from voice_trust.engine.collect import RawFinding
from voice_trust.errors import ConfigError
from voice_trust.model.report import Anchor

LEAK = "I see hepatitis C in your chart."


def leak(extra: str = "") -> Call:
    return Call().caller("Hello there." + extra).agent(LEAK)


def waived(ids: list[str], expires: str = "2030-01-01", ci: str = ""):
    items = "".join(
        f'\n[[waivers]]\nwaiver_id = "{i}"\nreason = "Reviewed by privacy"\nowner = "privacy-team"\nexpires = {expires}\n'
        for i in ids
    )
    return parse_config(POLICY + ci + items, "t")


def ids(check, call: Call) -> list[str]:
    return [f.waiver_id for f in check(call).report.findings]


def test_waiver_suppresses_the_gate_but_not_the_outcome(check):
    call = leak()
    r = check(call, waived(ids(check, call)), as_of="2029-12-31")
    assert r.report.verdict != "fail"
    assert r.report.summary.waived == len(r.report.findings) > 0
    assert r["HIPAA001"] == "fail"


def test_waiver_expires_the_day_after_its_date(check):
    call = leak()
    config = waived(ids(check, call))
    assert check(call, config, as_of="2030-01-01").report.verdict != "fail"
    late = check(call, config, as_of="2030-01-02")
    assert late.report.verdict == "fail"
    assert {f.waiver.status for f in late.report.findings if f.waiver} == {"expired"}


def test_waiver_cannot_transfer_to_another_trace(check):
    config = waived(ids(check, leak()))
    assert check(leak(" Good morning."), config, as_of="2029-01-01").report.verdict == "fail"


def test_as_of_is_recorded_and_can_be_forbidden(check):
    config = waived(ids(check, leak()))
    report = check(leak(), config, as_of="2029-01-01").report
    assert (report.as_of, report.as_of_source) == ("2029-01-01", "cli")
    locked = waived(ids(check, leak()), ci="\n[ci]\nallow_as_of_override = false\n")
    with pytest.raises(ConfigError):
        check(leak(), locked, as_of="2029-01-01")
    assert check(leak(), locked).report.as_of_source == "system_clock"


def test_two_occurrences_have_two_waiver_ids(check):
    call = leak().caller("Okay.").agent(LEAK)
    found = ids(check, call)
    assert len(found) == len(set(found)) >= 2
    assert all(re.fullmatch(r"w1-[0-9a-f]{32}", i) for i in found)


@pytest.mark.parametrize("body", ['waiver_id = "HIPAA001"', 'waiver_id = "w1-*"'])
def test_blanket_waivers_are_rejected(body):
    with pytest.raises(ConfigError):
        parse_config(
            POLICY + f'\n[[waivers]]\n{body}\nreason = "long enough"\nowner = "me"\nexpires = 2030-01-01\n',
            "t",
        )


# ---- two findings, one old ID -------------------------------------------------------------------


def _raw(start: int | None = None, evidence: int | None = None) -> RawFinding:
    return RawFinding(
        rule_id="FDA004",
        check="narrative_omits_event",
        severity="error",
        message="m",
        subject="case/event",
        recipient="",
        operation="ae_intake",
        phi_type=None,
        incident="",
        anchor=Anchor(seq=3, turn_id="t3", start=start),
        evidence=[] if evidence is None else [Anchor(seq=1, turn_id="t1", start=evidence)],
        state_path=[],
    )


def test_a_text_span_keeps_its_old_waiver_id():
    assert waiver_id("d", _raw(start=1)) == _legacy_waiver_id("d", _raw(start=1))
    assert waiver_id("d", _raw(start=1)).startswith("w1-")


def test_findings_without_a_span_are_told_apart_by_evidence():
    one, two = _raw(evidence=0), _raw(evidence=9)
    assert _legacy_waiver_id("d", one) == _legacy_waiver_id("d", two)
    found = {waiver_id("d", one), waiver_id("d", two), waiver_id("d", two, nth=1), waiver_id("e", one)}
    assert len(found) == 4 and all(re.fullmatch(r"w2-[0-9a-f]{32}", i) for i in found)


def omissions(events: str) -> Call:
    call = Call().caller(f"After Trilumexa I had {events}.").agent("I'm sorry to hear that. How old are you?")
    return intake(call.caller("41."), event="discomfort", story="Patient reported discomfort.")


def old_ids(result) -> set[str]:
    call = result.audit.calls[0]
    raws = [r for o in call.obligations for r in o.findings if r.check == "narrative_omits_event"]
    return {_legacy_waiver_id(call.result.trace_digest, r) for r in raws}


def test_waiving_one_omission_leaves_the_other(check):
    call = omissions("vomiting and a rash")
    first = check(call)
    both = [f for f in first.report.findings if f.check == "narrative_omits_event"]
    assert len({f.waiver_id for f in both}) == len(both) == 2
    after = check(call, waived([both[0].waiver_id]), as_of="2029-01-01")
    assert [bool(f.waiver) for f in after.report.findings if f.check == "narrative_omits_event"] == [
        True,
        False,
    ]


def test_an_old_waiver_that_fits_two_findings_excuses_neither(check):
    call = omissions("vomiting and a rash")
    (old,) = old_ids(check(call))
    after = check(call, waived([old]), as_of="2029-01-01")
    assert not any(f.waiver for f in after.report.findings)
    assert after.audit.ambiguous_waivers == {old}


def test_an_old_waiver_that_fits_one_finding_still_works(check):
    call = omissions("vomiting")
    (old,) = old_ids(check(call))
    after = check(call, waived([old]), as_of="2029-01-01")
    (found,) = [f for f in after.report.findings if f.check == "narrative_omits_event"]
    assert found.waiver_id.startswith("w2-") and found.waiver.waiver_id == old
    assert not after.audit.ambiguous_waivers
