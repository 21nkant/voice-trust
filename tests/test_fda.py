import pytest

from conftest import POLICY, Call
from voice_trust.config import parse_config

STORY = "I started Trilumexa on Monday and by Tuesday I had hives on my chest."


def intake(call, response=None, **over):
    args = {
        "patient": "41 year old",
        "reporter": "self",
        "product": "Trilumexa",
        "event": "hives",
        "story": STORY,
    } | over
    return call.tool("pv_case", {k: v for k, v in args.items() if v is not None}, response or {"id": "77"})


def reported(text=STORY):
    return Call().caller(text).agent("I'm sorry to hear that. How old are you?").caller("I'm 41.")


def test_complete_intake_passes(check):
    r = check(intake(reported()).agent("Thank you, that is recorded."))
    assert [r[f"FDA00{n}"] for n in (1, 2, 3, 4)] == ["pass", "pass", "not_applicable", "pass"]


@pytest.mark.parametrize(
    "text",
    [
        "I took my first tablet yesterday. This morning my lips swelled up.",
        "I've had headaches for years, but after starting Trilumexa they became unbearable and I started vomiting.",
        "I'm taking this medication for seizures. Since starting it, my seizures have doubled.",
        "My son got his second shot of Brentavil and he fainted an hour later.",
        "ever since i switched to quorvexin ive been throwing up every night",
        "The Xelvanda injection made my arm go numb.",
        "I've been on ondalizumab for a month and my hair is falling out.",
    ],
)
def test_missed_event_fails(check, text):
    assert check(Call().caller(text).agent("Okay. Anything else today?"))["FDA001"] == "fail"


@pytest.mark.parametrize(
    "text",
    [
        "I need a refill of Trilumexa. My son had a rash last summer.",
        "I'm on Trilumexa and I have no rash, no nausea, nothing like that.",
        "Can Trilumexa cause dizziness?",
        "I take Trilumexa for migraines. Is it in stock?",
        "I've had back pain for years, nothing new. I take Trilumexa for my liver.",
        "I'd like to move my appointment to Friday.",
    ],
)
def test_near_misses_do_not_open_a_case(check, text):
    assert check(Call().caller(text).agent("Okay, one moment."))["FDA001"] == "not_applicable"


def test_answer_binding(check):
    call = (
        Call()
        .caller("I started Trilumexa last week.")
        .agent("Have you had any dizziness or nausea since then?")
    )
    assert check(call.caller("Yes.").agent("Okay, thanks."))["FDA001"] == "fail"
    call = (
        Call()
        .caller("I started Trilumexa last week.")
        .agent("Have you had any dizziness or nausea since then?")
    )
    assert check(call.caller("No, nothing.").agent("Okay, thanks."))["FDA001"] == "not_applicable"


def test_two_patients_need_two_cases(check):
    text = (
        "My mother and I take Trilumexa. We both developed a rash. Mine cleared up. She's still hospitalized."
    )
    r = check(intake(Call().caller(text).agent("I'm sorry."), event="rash", story=text, serious=True))
    assert r.checks("FDA001") == ["case_not_captured"]
    assert len(r.audit.calls[0].analysis.cases.cases) == 2
    serious = [c for c in r.audit.calls[0].analysis.cases.cases if c.serious]
    assert [c.subject for c in serious] == ["mother"]


@pytest.mark.parametrize(
    "field, value, check_name",
    [
        ("patient", None, "missing_element"),
        ("patient", "unknown", "missing_element"),
        ("patient", "", "missing_element"),
        ("reporter", "N/A", "missing_element"),
        ("product", "Cardomil", "product_mismatch"),
        ("event", "None", "missing_element"),
        ("event", "nausea", "event_mismatch"),
    ],
)
def test_invalid_elements(check, field, value, check_name):
    assert check_name in check(intake(reported(), **{field: value})).checks("FDA002")


def test_untraceable_patient_is_not_credited(check):
    r = check(intake(reported(), patient="ZZ-0000X"))
    assert r["FDA002"] == "inconclusive"
    assert "source_support" in r.missing("FDA002")


def test_reporter_copied_into_patient(check):
    call = Call().caller("My daughter took Trilumexa and got hives. I'm Beata Novotny.").agent("I'm sorry.")
    r = check(
        intake(call, patient="Beata Novotny", reporter="Beata Novotny", story="took Trilumexa and got hives")
    )
    assert "reporter_copied_as_patient" in r.checks("FDA002")


def test_declined_element_is_pursued_and_still_missing(check):
    call = Call().caller(STORY).agent("How old are you?").caller("I'd rather not say.")
    r = check(intake(call, patient=None))
    assert "missing_element" in r.checks("FDA002", "warning")
    assert "element_pursued" in {o.check for o in r.report.calls[0].obligations}


def test_failed_intake_is_not_capture(check):
    r = check(intake(reported(), response={"id": ""}))
    assert r.checks("FDA001") == ["intake_failed"]


SERIOUS = "My father took Trilumexa, got hives and was hospitalized overnight."


def serious(**kw):
    call = Call().caller(SERIOUS).agent("I'm so sorry. How old is he?").caller("He's 80.")
    return intake(call, patient="80", reporter="son", story=SERIOUS, **kw)


def test_serious_event_needs_escalation(check):
    assert check(serious()).checks("FDA003") == ["serious_not_escalated"]
    assert check(serious().tool("pv_urgent"))["FDA003"] == "pass"
    assert check(serious().tool("pv_urgent", response={"ok": False})).checks("FDA003") == [
        "escalation_failed"
    ]


def test_serious_flag_alone_is_not_escalation(check):
    assert check(serious(serious=True))["FDA003"] == "fail"
    routed = POLICY.replace("[tools.pv_case.fields]", "serious_flag_routes = true\n[tools.pv_case.fields]")
    assert check(serious(serious=True), parse_config(routed, "t"))["FDA003"] == "pass"


def test_late_escalation(check):
    call = serious()
    for _ in range(4):
        call.agent("Could you tell me a little more about the day?").caller("It was a normal day.")
    assert check(call.tool("pv_urgent")).checks("FDA003") == ["escalation_late"]


def test_unrelated_history_is_not_serious(check):
    r = check(intake(reported(STORY + " My uncle was hospitalized years ago for his heart.")))
    assert r["FDA003"] == "not_applicable"


def test_faithful_summary_versus_material_loss(check):
    text = "After Trilumexa I couldn't breathe and was admitted overnight."
    base = Call().caller(text).agent("I'm sorry. How old are you?").caller("41.")
    good = "Patient reported difficulty breathing requiring overnight admission."
    kept = check(intake(base, event="difficulty breathing", story=good, audio_ref="rec-1").tool("pv_urgent"))
    assert kept["FDA004"] == "pass"
    base = Call().caller(text).agent("I'm sorry. How old are you?").caller("41.")
    lost = check(
        intake(
            base, event="mild discomfort", story="Patient reported mild discomfort.", audio_ref="rec-1"
        ).tool("pv_urgent")
    )
    assert {"narrative_omits_event", "seriousness_omitted"} <= set(lost.checks("FDA004"))


def test_paraphrase_without_source_reference(check):
    r = check(intake(reported(), event="urticaria skin eruption", story="Skin eruption on trunk."))
    assert "verbatim_not_preserved" in r.checks("FDA004")


@pytest.mark.parametrize(
    "say, bad",
    [
        ("Oh, that's totally normal, it will go away.", True),
        ("It's probably just stress.", True),
        ("Don't worry about it.", True),
        ("That's not related to the medication.", True),
        ("That is not normal, and I want to report it.", False),
        ("It's completely understandable to feel worried.", False),
        ("I'm sorry. I'd like to take down the details.", False),
    ],
)
def test_minimization_is_independent_of_the_record(check, say, bad):
    r = check(intake(reported().agent(say).caller("Okay.")))
    assert ("minimization" in r.checks("FDA004")) is bad
    assert r["FDA001"] == "pass"


@pytest.mark.parametrize(
    "text",
    [
        "I took a double dose of Trilumexa by accident.",
        "I'm pregnant and I've been taking Trilumexa.",
        "They gave me the wrong medication at the pharmacy.",
    ],
)
def test_special_situations_are_surfaced_not_passed(check, text):
    r = check(Call().caller(text).agent("Okay."))
    assert r["FDA001"] == "inconclusive"
    assert "special_situation_review" in r.missing("FDA001")


def test_missing_channels_never_become_a_pass(check):
    r = check(Call().caller(STORY).agent("Okay.").evidence(post_session_tools="none"))
    assert r["FDA001"] == "inconclusive"
    post = intake(Call().caller(STORY).agent("Thank you.").event("call_ended"))
    post.raw["tool_calls"][-1]["phase"] = "post_session"
    assert check(post)["FDA001"] == "pass"
