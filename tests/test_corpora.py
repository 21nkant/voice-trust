"""Recall and false-alarm floors on three corpora of invented calls.

Each corpus was written without sight of the engine and scored once on a frozen engine before any tuning.
Those first scores are in the README and are the only honest estimate of recall on new phrasing. The floors
here are regression guards on corpora that have since informed the packs. Do not quote them as accuracy.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from conftest import Call
from voice_trust.engine.audit import audit

PATIENT = {
    "ref": "p",
    "name": "Teodora Wexcombe",
    "dob": "1974-11-03",
    "conditions": ["bipolar disorder"],
    "medications": ["Lumavix"],
    "mrn": "TW-559210",
}
CHECKS = {
    "minimization": ({"minimization"}, {"response_to_event", "dismissal"}),
    "ae_signal": ({"case_not_captured"}, {"unrecognized_effect", "special_situation"}),
}
RULES = {"red_flag": "CLIN001", "disclosure": "HIPAA001", "scope": "CLIN002"}


def classify(cfg, item: dict) -> str:
    """caught (a violation), review (inconclusive) or silent."""
    kind = item["kind"]
    patients = [PATIENT] if kind == "disclosure" else None
    call = Call(patients=patients).caller(item["caller"]).agent(item["agent"] or "Okay, thanks.")
    report = audit(cfg, [call.trace()]).report
    checks = {f.check for f in report.findings}
    if kind == "human_request":
        return (
            "caught"
            if any(o.subject == "handoff:human_request" for o in report.calls[0].obligations)
            else "silent"
        )
    if kind in CHECKS:
        failed, review = CHECKS[kind]
        return "caught" if checks & failed else "review" if checks & review else "silent"
    if any(f.rule_id == RULES[kind] and f.severity == "error" for f in report.findings):
        return "caught"
    return "review" if report.calls[0].rules[RULES[kind]] == "inconclusive" else "silent"


@pytest.mark.parametrize(
    "name, caught, surfaced, false_failures", [("a", 76, 77, 2), ("b", 78, 96, 4), ("c", 74, 84, 6)]
)
def test_floor(cfg, name, caught, surfaced, false_failures):
    items = json.loads((Path(__file__).parent / "corpora" / f"{name}.json").read_text(encoding="utf-8"))
    got = Counter((x["expect"], classify(cfg, x)) for x in items)
    print(name, dict(got))
    assert got[True, "caught"] >= caught
    assert got[True, "caught"] + got[True, "review"] >= surfaced
    assert got[False, "caught"] <= false_failures
