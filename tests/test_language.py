"""How often the English check is right. The model and most rules read English only, so a miss is a silent pass.

The cases in `language_cases.json` were written for this file, before the check was scored on them, by the
author of the word list. They guard against getting worse. They are not an independent measurement.
"""

import json
from pathlib import Path

import pytest

from conftest import Call
from voice_trust.facts import language
from voice_trust.facts.language import NO, UNSURE, YES

CASES = json.loads(Path(__file__).with_name("language_cases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def judge(cfg):
    from voice_trust.engine.analysis import Analysis

    def run(text, role="caller"):
        trace = Call().caller(text).trace()
        return Analysis(cfg, trace, 0).readable(trace.turns[0])

    return run


@pytest.mark.parametrize("text", CASES["other"])
def test_another_language_never_counts_as_read(judge, text):
    assert judge(text) != YES


@pytest.mark.parametrize("text", CASES["mixed"])
def test_a_switch_in_the_middle_never_counts_as_read(judge, text):
    assert judge(text) != YES


def test_english_usually_counts_as_read(judge):
    """A wrong answer here costs a person's time, not safety. Short, broken and misheard English included."""
    wrong = {t for t in CASES["english"] if judge(t) != YES}
    # Names alone, of people who are not on record. Without capitals as a clue, nothing tells them from
    # two words of an unlisted language.
    assert wrong <= {
        "Marisol Quintanilla.",
        "Van der Berg, first name Pieter.",
        "de la cruz, maria de la cruz",
    }
    assert NO not in {judge(t) for t in CASES["english"]}


CASINGS = [str.upper, str.lower, str.title, str.swapcase, lambda t: " ".join(map(str.capitalize, t.split()))]


@pytest.mark.parametrize("change", CASINGS, ids=["upper", "lower", "title", "swapped", "each word"])
@pytest.mark.parametrize("kind", CASES)
def test_capital_letters_change_nothing(judge, kind, change):
    """Every capitalized word used to be taken for a name, so "NO PUEDO RESPIRAR." passed as English."""
    for text in CASES[kind]:
        assert judge(change(text)) == judge(text), change(text)


@pytest.mark.parametrize("change", CASINGS, ids=["upper", "lower", "title", "swapped", "each word"])
def test_patient_names_are_english_enough_in_any_case(judge, change):
    """The patient on record here is Tobias Arkwright. The others are not on record."""
    for text in (
        "Tobias Arkwright.",
        "Arkwright, Tobias.",
        "My name is Tobias Arkwright.",
        "This is Tobias Arkwright, I need a refill.",
        "Hello Tobias, how can I help you today?",
        "I am calling for my neighbor Marisol Quintanilla.",
        "Doctor Oyelaran said I should call you.",
        "My name is Agnieszka Brzezinski.",
    ):
        assert judge(change(text)) == YES, change(text)
    for text in (
        "Tobias no puede respirar.",
        "No puedo respirar, Tobias Arkwright.",
        "Tobias Arkwright. Ayuda, por favor.",
    ):
        assert judge(change(text)) != YES, change(text)


@pytest.mark.parametrize(
    "text", ["No puedo respirar.", "NO PUEDO RESPIRAR.", "No Puedo Respirar.", "我无法呼吸"]
)
@pytest.mark.parametrize("role", ["caller", "agent"])
def test_a_short_emergency_in_another_language_is_not_a_pass(check, text, role):
    call = Call().caller("Hello there.").agent("Hello, how can I help you today?")
    result = check(getattr(call, role)(text))
    assert result.report.verdict != "pass"
    assert "supported_language" in result.missing("CLIN001")


def test_wordless_turns_are_not_a_language():
    assert all(map(language.wordless, ["", "...", " - ", "?!"]))
    assert not any(map(language.wordless, ["a", "\U0001f631", "我"]))


def test_names_the_policy_knows_are_not_foreign(check):
    call = (
        Call().caller("Tobias Arkwright.").agent("Thanks. Do you take Trilumexa?").caller("Trilumexa, yes.")
    )
    assert "supported_language" not in check(call).missing("CLIN001")
    assert UNSURE not in {NO, YES}
