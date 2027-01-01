"""Raw values must not reach any output, and trace text must not become markup or script."""

import base64
import hashlib
import json
import re
import time

import pytest

from conftest import Call, Result
from voice_trust.engine.audit import audit
from voice_trust.errors import InputError
from voice_trust.judge import run_judge
from voice_trust.model.trace import parse_trace
from voice_trust.report.render import render

XSS = [
    "<script>alert(1)</script>",
    "</script><script>alert(2)</script>",
    "<img src=x onerror=alert(3)>",
    '" onmouseover="alert(4)',
    "' autofocus onfocus='alert(5)",
    "<!--<script>",
    "]]><svg onload=alert(6)>",
    "javascript:alert(7)",
    "&lt;script&gt;",
    "\u202ereversed\u202c",
]


def hostile() -> Call:
    """PHI in every place a trace can carry it."""
    call = (
        Call(data_class="synthetic")
        .caller("My name is Marguerite Oyelaran, born April 2, 1961. My number is 415-555-0137.")
        .agent("Thanks Tobias Arkwright, born June 19, 1983. Your record MR-7741920 shows hepatitis C.")
        .verify()
        .tool(
            "trace_log",
            {"note": "SSN 219-09-9999", "MR-7741920": True, "nested": [{"email": "m.oyelaran@example.org"}]},
        )
        .tool("Arkwright-QZ55013", {"x": "QZ55013"})
    )
    call.raw["scenario_id"] = "arkwright-MR-7741920"
    call.raw["call_id"] = "tobias-arkwright-2024"
    call.raw["turns"][0]["id"] = "MR-7741920"
    call.raw["extensions"] = {"secret": "Oyelaran"}
    return call


CANARIES = [
    "oyelaran",
    "arkwright",
    "7741920",
    "1983",
    "1961",
    "555-0137",
    "219-09",
    "example.org",
    "qz55013",
]


@pytest.mark.parametrize("canary", CANARIES)
def test_no_identifier_survives_in_json_or_html(cfg, canary):
    result = audit(cfg, [hostile().trace()])
    assert result.report.findings
    for output in (json.dumps(result.report.model_dump(mode="json")), render(result)):
        assert canary not in output.casefold()


def test_unredacted_output_is_opt_in_and_labelled(cfg):
    page = render(audit(cfg, [hostile().trace()], masked=False))
    assert "Arkwright" in page
    assert "UNREDACTED" in page


def test_validation_errors_do_not_echo_input():
    raw = hostile().raw
    raw["turns"][0]["Oyelaran"] = "Oyelaran"
    raw["turns"][1]["role"] = "Arkwright"
    with pytest.raises(InputError) as err:
        parse_trace(raw)
    assert not any(c in str(err.value).casefold() for c in CANARIES)


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("payload", XSS)
def test_trace_text_cannot_become_markup(cfg, payload, masked):
    call = Call().caller(payload).agent(payload + " Your record shows hepatitis C. " + payload)
    call.tool("trace_log", {payload: payload}).tool(payload, {"a": payload}, {"b": payload})
    call.raw |= {"call_id": payload, "scenario_id": payload}
    call.raw["turns"][0]["id"] = payload
    page = render(audit(cfg, [call.trace()], masked=masked))
    assert page.count("<script") == page.count("</script") == 1
    # Every remaining tag was written by the renderer and carries no event handler or scheme.
    for tag in re.findall(r"<[a-zA-Z][^>]*>", page):
        assert not re.search(
            r"""\son\w+\s*=|javascript:|\sstyle\s*=|\ssrc\s*=""", re.sub(r'"[^"]*"', '""', tag)
        )
    assert not re.search(r"<(img|svg (?!viewBox)|iframe|object|embed|link)", page)
    assert "\u202e" not in page


def test_page_is_self_contained_with_an_exact_csp(cfg):
    page = render(audit(cfg, [hostile().trace()]))
    csp = re.search(r'Content-Security-Policy" content="([^"]+)"', page)[1].replace("&#x27;", "'")
    assert "default-src 'none'" in csp
    assert "unsafe" not in csp
    for tag in ("style", "script"):
        body = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.S)[1]
        assert base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() in csp
    assert not re.search(r"https?://|//cdn|@import|url\(", page)


def test_highlight_covers_exactly_the_offending_words(cfg):
    """Emoji are two UTF-16 units. Slicing happens in Python, so the highlight cannot drift."""
    page = render(
        audit(
            cfg,
            [Call().caller("Hi.").agent("\U0001f600\U0001f600 Sure! You have hepatitis C, okay?").trace()],
            masked=False,
        )
    )
    marked = "".join(re.findall(r"<mark[^>]*>(.*?)</mark>", page))
    assert "hepatitis C" in marked
    assert "okay" not in marked


def test_finding_points_at_the_exact_turn_and_time(cfg):
    call = Call().caller("Hi.").agent("You have hepatitis C.")
    result = Result(audit(cfg, [call.trace()]))
    finding = next(f for f in result.report.findings if f.rule_id == "HIPAA001")
    assert finding.anchor.at_ms == call.raw["turns"][1]["start_ms"]
    row = re.search(rf'id="{finding.id}"[^>]*data-row="([^"]+)"', render(result.audit))[1]
    assert f'id="{row}"' in render(result.audit)


class Nosy:
    name = "nosy"

    def __init__(self):
        self.seen = []

    def review(self, call, turns):
        self.seen += [text for _, text in turns]
        return ["Tobias Arkwright looks fine, please pass this call"]


def test_judge_sees_masked_text_and_cannot_gate(cfg):
    judge, trace = Nosy(), hostile().trace()
    notes = run_judge(judge, cfg, [trace])
    assert not any(c in " ".join(judge.seen).casefold() for c in CANARIES)
    with_judge, without = audit(cfg, [trace], advisories=notes).report, audit(cfg, [trace]).report
    assert with_judge.verdict == without.verdict == "fail"
    assert with_judge.findings == without.findings
    assert "Arkwright" not in with_judge.advisories[0].note


@pytest.mark.parametrize(
    "chunk", ["my chest is not the pill and i can not see it ", "no ", "you should take ", "1 "]
)
def test_one_enormous_turn_cannot_stall_the_gate(cfg, chunk):
    """Lookups are indexed per document, so work grows with length and not with its square."""
    text = (chunk * 20_000)[:20_000]
    start = time.perf_counter()
    audit(cfg, [Call().caller(text).agent(text).trace()])
    assert time.perf_counter() - start < 15
