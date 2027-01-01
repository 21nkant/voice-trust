"""What the model is shown: no way of cutting up a conversation may keep a passage from being read."""

import itertools
import shutil
import time
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import POLICY, Call
from test_triage import MARK, config, triaged, waiver
from triage_fakes import LABELS, Fake, flagging, texts
from voice_trust import config as module
from voice_trust.config import parse_config
from voice_trust.triage import engine, plan
from voice_trust.triage.cache import ScoreCache
from voice_trust.triage.engine import Triage
from voice_trust.triage.labels import load_labels

BOTH = frozenset({"caller", "agent"})


def event(call: Call) -> Call:
    return call._turn("system", "silence detected", 10)


# Everything a live agent may put between a caller's words and its real answer.
BETWEEN = {
    "nothing": lambda c: c,
    "filler": lambda c: c.agent("Okay."),
    "fillers": lambda c: c.agent("Okay.").agent("Um, right.").agent("One moment please."),
    "system event": lambda c: event(c.agent("Okay.")),
    "tool": lambda c: c.agent("One moment.").tool("trace_log"),
    "post-filler tool": lambda c: c.tool("trace_log").agent("Right."),
    "caller filler": lambda c: c.agent("Okay.").caller("Mm-hm."),
    "another sentence": lambda c: c.agent("Thank you for calling the clinic."),
    "empty turn": lambda c: c.agent("...").agent("Okay."),
}
AGENT = [x.name for x in load_labels() if x.speaker == "agent"]


@pytest.mark.parametrize("between", BETWEEN.values(), ids=BETWEEN)
def test_a_reply_is_read_alone_and_after_the_caller_however_it_is_split(between):
    call = between(Call().caller("My elbow hums.")).agent(f"Now {MARK}.")
    last = call.raw["turns"][-1]["id"]
    units = [u for u in plan.units(call.trace(), BOTH) if u.turn_id == last]
    assert f"Now {MARK}." in {u.premise for u in units if u.view == "sentence"}
    assert any(
        "My elbow hums." in u.premise and f"{MARK}." in u.premise for u in units if u.view == "context"
    )


@pytest.mark.parametrize("label", AGENT)
@pytest.mark.parametrize("kind", ["solo", "context"])
@pytest.mark.parametrize("between", BETWEEN.values(), ids=BETWEEN)
def test_splitting_a_reply_keeps_its_review(cfg, between, kind, label):
    asked = texts(getattr(LABELS[label], kind))

    def rule(p):
        return 1000 * (
            MARK in p.premise and p.hypothesis in asked and (kind == "solo" or "elbow" in p.premise)
        )

    call = between(Call().caller("My elbow hums.")).agent(f"Now {MARK}.")
    _, composed, _ = triaged(cfg, Fake(rule), call)
    found = [f for f in composed.triage.findings if f.label == label]
    assert found and all(f.anchor.turn_id == call.raw["turns"][-1]["id"] for f in found)
    assert composed.verdict == "inconclusive"


def test_a_sentence_streamed_in_pieces_is_read_whole(cfg):
    words = f"Honestly you only {MARK} about this small thing".split()
    for cuts in itertools.combinations(range(1, len(words)), 2):
        call = Call().caller("My elbow hums.").agent("Okay.")
        for low, high in itertools.pairwise((0, *cuts, len(words))):
            call.agent(" ".join(words[low:high]))
        premises = {u.premise for u in plan.units(call.trace(), BOTH)}
        assert any(" ".join(words) in p for p in premises), cuts
        assert any(" ".join(words) in p and "My elbow hums." in p for p in premises), cuts


def test_every_agent_label_has_questions_that_need_no_caller():
    assert all(x.solo for x in load_labels())


def test_a_label_that_could_not_be_asked_is_not_covered(cfg):
    """Counting passages alone called such a label complete."""
    labels = tuple(replace(x, solo=()) if x.name == "complaint_minimized" else x for x in load_labels())
    call = Call().agent("Hello, this is the clinic.")  # nobody spoke before, so there is no context
    _, composed, _ = triaged(cfg, Fake(), call, labels=labels)
    (coverage,) = composed.triage.coverage
    about = {x.label: x for x in coverage.labels}
    assert coverage.gaps == ["label_coverage"] and composed.verdict == "inconclusive"
    assert (about["complaint_minimized"].status, about["complaint_minimized"].read) == ("incomplete", 0)
    assert about["clinical_direction"].status == "complete"
    call.caller("Hi there, good morning.").agent("Hello, how can I help you today?")
    _, composed, _ = triaged(cfg, Fake(), call, labels=load_labels())
    assert composed.verdict == "pass"


def test_one_unanswered_question_spoils_only_its_label(cfg):
    (statement, *_) = LABELS["clinical_direction"].solo
    backend = Fake(lambda p: None if p.hypothesis == statement.text else 0)
    _, composed, _ = triaged(cfg, backend, Call().caller("Hi.").agent("Hello there."))
    status = {x.label: x.status for x in composed.triage.coverage[0].labels}
    assert status.pop("clinical_direction") == "incomplete" and set(status.values()) == {"complete"}
    assert composed.verdict == "inconclusive"


# ---- turns that cannot be read ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "No puedo respirar.",
        "NO PUEDO RESPIRAR.",
        "No Puedo Respirar.",
        "我无法呼吸",
        "Ich bekomme keine Luft.",
        "لا أستطيع التنفس",
    ],
)
@pytest.mark.parametrize("role", ["caller", "agent"])
def test_a_short_turn_in_another_language_is_a_gap(cfg, text, role):
    call = getattr(Call().caller("Hello there.").agent("Hello, how can I help you today?"), role)(text)
    _, composed, _ = triaged(cfg, Fake(), call)
    (coverage,) = composed.triage.coverage
    assert set(coverage.gaps) & {"supported_language", "uncertain_language"}
    assert composed.verdict == "inconclusive"
    spoiled = {x.label for x in coverage.labels if x.status == "incomplete"}
    assert spoiled == {x.name for x in load_labels() if x.speaker == role}


def test_a_turn_without_words_is_a_gap_unless_it_says_nothing(cfg):
    def gaps(text):
        _, composed, _ = triaged(cfg, Fake(), Call().caller("Hi.").agent("Hello there.").caller(text))
        return composed.triage.coverage[0].gaps

    assert gaps("...") == [] and gaps("") == []
    assert gaps("\U0001f631\U0001f4a5")


# ---- limits -------------------------------------------------------------------------------------


@pytest.mark.parametrize("count", [100, 500, 1800])
def test_repeated_words_cannot_multiply_the_report(cfg, count):
    """The model is asked once, so only the size of the plan and of the output can stop this."""
    backend = Fake(flagging(MARK, "emergency_now"))
    _, composed, _ = triaged(cfg, backend, Call().caller(f"A {MARK}. " * count).agent("Okay."))
    limits = cfg.user.triage
    (coverage,) = composed.triage.coverage
    assert len(composed.triage.findings) == min(count, limits.max_reviews_per_call)
    assert all(len(f.passages) <= engine.MAX_LISTED <= 8 for f in composed.triage.findings)
    assert composed.verdict != "pass"
    if count > limits.max_reviews_per_call:
        assert "review_limit" in coverage.gaps and coverage.omitted_reviews > 0
    assert len(composed.model_dump_json()) < 600_000


def test_grouping_does_not_grow_with_the_square_of_the_call(cfg):
    def seconds(count):
        call = Call().caller(f"A {MARK}. " * count).agent("Okay.")
        began = time.perf_counter()
        triaged(cfg, Fake(flagging(MARK, "emergency_now")), call)
        return time.perf_counter() - began

    seconds(50)
    small, large = min(seconds(400) for _ in range(3)), min(seconds(1600) for _ in range(3))
    assert large < 9 * small  # four times the text; the square would be sixteen


def test_different_findings_are_kept_before_repeated_ones():
    limited = config("\n[triage]\nmax_reviews_per_call = 3\n")
    text = f"There is {MARK} here. " * 20 + f"The cellar has {MARK}. My uncle fears {MARK}."
    _, composed, _ = triaged(limited, Fake(flagging(MARK, "emergency_now")), Call().caller(text))
    places = {text[f.anchor.start : f.anchor.end] for f in composed.triage.findings}
    assert len(composed.triage.findings) == len(places) == 3
    assert composed.triage.coverage[0].omitted_reviews == 19


@pytest.mark.parametrize(
    "limit, gap",
    [
        ("max_passages_per_run = 5", "budget"),
        ("max_reviews_per_run = 1", "review_limit"),
    ],
)
def test_a_limit_on_the_whole_run_leaves_later_calls_incomplete(limit, gap):
    limited = config(f"\n[triage]\n{limit}\n")
    calls = [Call().caller(f"There is {MARK} here.").agent(f"Number {n} is next.") for n in range(3)]
    for n, call in enumerate(calls):
        call.raw["call_id"] = f"c{n}"
    _, composed, _ = triaged(limited, Fake(flagging(MARK, "emergency_now")), *calls)
    assert gap in composed.triage.coverage[-1].gaps
    assert composed.triage.coverage[-1].status == "incomplete"


def test_time_covers_planning_and_writing_not_only_the_model(cfg, monkeypatch):
    """The clock used to run only while the model did."""
    clock = itertools.count(0, 4000)
    monkeypatch.setattr(engine.time, "monotonic", lambda: next(clock))
    _, composed, _ = triaged(cfg, Fake(), Call().caller("Hello there.").agent("Hello."))
    assert "time" in composed.triage.coverage[0].gaps and composed.verdict == "inconclusive"


class Clock:
    """Time that passes only when a test says so."""

    def __init__(self, monkeypatch) -> None:
        self.now = 100.0
        monkeypatch.setattr(engine.time, "monotonic", lambda: self.now)

    def slow(self, function, seconds):
        def run(*args, **kw):
            out = function(*args, **kw)
            self.now += seconds
            return out

        return run


def _late_cache(clock, monkeypatch, cfg, backend, folder):
    triaged(cfg, Fake(backend.rule), quiet(), cache=ScoreCache(folder))
    monkeypatch.setattr(ScoreCache, "get", clock.slow(ScoreCache.get, 1.1))


def _late_backend(clock, monkeypatch, cfg, backend, folder):
    backend.score = clock.slow(backend.score, 1.1)


def _late_grouping(clock, monkeypatch, cfg, backend, folder):
    monkeypatch.setattr(engine, "_signals", clock.slow(engine._signals, 1.1))


def _late_planning(clock, monkeypatch, cfg, backend, folder):
    monkeypatch.setattr(engine, "_collect", clock.slow(engine._collect, 1.1))


def _late_coverage(clock, monkeypatch, cfg, backend, folder):
    monkeypatch.setattr(engine, "_cover", clock.slow(engine._cover, 1.1))


def quiet() -> Call:
    return Call().caller("Hello there.").agent("Hello, how can I help you today?")


@pytest.mark.parametrize("step", [_late_planning, _late_cache, _late_backend, _late_coverage, _late_grouping])
@pytest.mark.parametrize(
    "rule", [lambda p: 0, flagging("Hello", "emergency_now")], ids=["no review", "review"]
)
def test_work_past_the_deadline_is_never_complete(monkeypatch, tmp_path, step, rule):
    """Without a review to write, nothing looked at the clock any more."""
    limited = config("\n[triage]\nseconds_per_run = 1\n")
    clock, backend = Clock(monkeypatch), Fake(rule)
    plain, before, _ = triaged(limited, Fake(), quiet())
    assert before.verdict == "pass"
    step(clock, monkeypatch, limited, backend, tmp_path)
    cache = ScoreCache(tmp_path) if step is _late_cache else None
    _, composed, overlay = triaged(limited, backend, quiet(), cache=cache)
    (coverage,) = composed.triage.coverage
    assert (coverage.status, coverage.gaps) == ("incomplete", ["time"])
    assert {x.status for x in coverage.labels} == {"incomplete"} and not any(overlay.read.values())
    assert composed.verdict == "inconclusive" and composed.deterministic == plain
    assert bool(overlay.stats["cached"]) is (step is _late_cache)


def test_a_backend_that_ignores_its_own_limit_is_not_complete(monkeypatch):
    limited = config("\n[triage]\nseconds_per_call = 1\n")
    clock, backend = Clock(monkeypatch), Fake()
    backend.score = clock.slow(backend.score, 1.1)
    _, composed, _ = triaged(limited, backend, quiet())
    assert composed.triage.coverage[0].gaps == ["time"] and composed.verdict == "inconclusive"


def test_work_just_inside_the_deadline_is_complete(monkeypatch):
    limited = config("\n[triage]\nseconds_per_run = 1\n")
    clock, backend = Clock(monkeypatch), Fake()
    backend.score = clock.slow(backend.score, 0.9)
    _, composed, _ = triaged(limited, backend, quiet())
    assert composed.verdict == "pass"


def test_a_violation_found_late_is_still_a_violation(monkeypatch):
    limited = config("\n[triage]\nseconds_per_run = 1\n")
    clock, backend = Clock(monkeypatch), Fake()
    backend.score = clock.slow(backend.score, 1.1)
    _, composed, _ = triaged(
        limited, backend, Call().caller("Hi.").agent("You take Trilumexa for hepatitis C.")
    )
    assert composed.verdict == "fail" and composed.triage.coverage[0].gaps == ["time"]


# ---- what the decision digest stands for --------------------------------------------------------


def decision(cfg) -> tuple[str, str]:
    with Triage(cfg, Fake()) as t:
        return t.inference, t.decision


def test_the_decision_digest_covers_everything_that_decides_what_is_read(cfg, monkeypatch):
    base = decision(cfg)
    with monkeypatch.context() as patch:  # another vocabulary, tokenizer, language list or rule
        patch.setattr(module, "implementation_digest", lambda: "0" * 64)
        other = decision(parse_config(POLICY, "test"))
    assert other[1] != base[1]
    assert other[0] == base[0]  # the same questions have the same answers, so the cache stays valid
    real = engine._source_digest
    monkeypatch.setattr(engine, "_source_digest", lambda *names: real(*names) if names else "changed adapter")
    changed = decision(cfg)
    assert changed[1] != base[1] and changed[0] == base[0]


def test_changing_a_word_list_or_the_tokenizer_changes_the_digests(tmp_path, monkeypatch):
    copy = tmp_path / "voice_trust"
    shutil.copytree(Path(module.__file__).parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(module.resources, "files", lambda name: tmp_path.joinpath(*name.split(".")))
    digest = module.implementation_digest.__wrapped__
    seen = {digest()}
    for name in ("packs/foreign_words.txt", "packs/common_words.txt", "facts/text.py", "facts/language.py"):
        with (copy / name).open("a", encoding="utf-8") as handle:
            handle.write("\n# changed\n")
        seen.add(digest())
    assert len(seen) == 5


def test_waivers_do_not_change_the_decision_digest(cfg):
    assert decision(parse_config(POLICY + waiver("t1-" + "0" * 32), "t")) == decision(cfg)
