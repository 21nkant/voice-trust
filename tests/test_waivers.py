import re

import pytest

from conftest import POLICY, Call
from voice_trust.config import parse_config
from voice_trust.errors import ConfigError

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
