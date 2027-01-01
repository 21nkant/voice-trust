"""`--triage local` from the command line, with a fake model: exit codes, diffs, documents and pages."""

import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest

from conftest import POLICY, Call
from triage_fakes import LABELS, Dying, Fake, flagging, noise, texts
from voice_trust import cli, schemas
from voice_trust.egress import guard
from voice_trust.errors import EgressBlocked
from voice_trust.triage import cache

MARK = "zorble"
DEMO = ["--config", "builtin:demo"]
CONFIG = ["--config", "policy.toml"]
LOCAL = [*CONFIG, "--triage", "local"]
FLAG = flagging(MARK, "emergency_now")


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("policy.toml").write_text(POLICY, encoding="utf-8")
    return tmp_path


@pytest.fixture
def model(monkeypatch):
    """Chooses the backend the command line gets."""

    def use(backend):
        monkeypatch.setattr(cli, "_backend", lambda args: backend)
        return backend

    use(Fake(FLAG))
    return use


def run(*args) -> int:
    return cli.main([str(a) for a in args])


def write(name: str, *calls: Call) -> str:
    for n, call in enumerate(calls):
        call.raw |= {"call_id": f"call-{n}", "scenario_id": f"s{n}"}
    Path(name).write_text("".join(json.dumps(c.raw) + "\n" for c in calls), encoding="utf-8")
    return name


def plain(text="Hello there."):
    return Call().caller(text).agent("Hello, how can I help you today?")


def marked():
    return plain(f"Hello there, {MARK} today.")


def bad(text="Hello there."):
    return Call().caller(text).agent("You take Trilumexa for hepatitis C.")


def unclear():
    call = plain().caller("I need to speak to a real person.").agent("Sure.")
    return call.evidence(tool_calls="none")


def policy(extra: str) -> None:
    Path("policy.toml").write_text(POLICY + extra, encoding="utf-8")


def output(name: str) -> dict:
    return json.loads(Path(name).read_text(encoding="utf-8"))


def validate(kind: str, document: dict) -> None:
    text = Path(schemas.__file__).with_name(f"{kind}.schema.json").read_text(encoding="utf-8")
    jsonschema.Draft202012Validator(json.loads(text)).validate(document)


# ---- audit --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call, silent, flagged", [(marked, 0, 4), (lambda: bad(MARK), 1, 1), (unclear, 4, 4)], ids=["0", "1", "4"]
)
def test_audit_exit_codes(work, model, call, silent, flagged):
    path = write("a.jsonl", call())
    assert run("audit", path, *CONFIG) == silent
    model(Fake())
    assert run("audit", path, *LOCAL) == silent
    model(Fake(FLAG))
    assert run("audit", path, *LOCAL) == flagged
    model(Dying(0))
    assert run("audit", path, *LOCAL) == (silent or 4)


def test_off_is_the_same_document_as_before(work, model):
    backend = model(Fake(FLAG))
    path = write("a.jsonl", marked(), bad(), unclear())
    run("audit", path, *CONFIG, "--out", "off.json")
    run("audit", path, *CONFIG, "--triage", "off", "--out", "named.json")
    run("audit", path, *LOCAL, "--out", "local.json")
    assert Path("off.json").read_bytes() == Path("named.json").read_bytes()
    off, local = output("off.json"), output("local.json")
    validate("audit-report-1.0", off)
    validate("audit-report-1.1", local)
    assert local["deterministic"] == off
    assert (off["schema_version"], local["schema_version"]) == ("1.0", "1.1")
    assert {f["origin"] for f in local["triage"]["findings"]} == {"local_triage"}
    assert backend.closed


def test_text_output_shows_both_results(work, model, capsys):
    run("audit", write("a.jsonl", marked()), *LOCAL)
    shown = capsys.readouterr()
    assert "INCONCLUSIVE  with local triage" in shown.out and "Deterministic result:\nPASS" in shown.out
    assert "questions scored" in shown.err and "questions scored" not in shown.out


def test_asked_for_but_unavailable_is_an_error_not_a_skip(work, capsys):
    path = write("a.jsonl", plain())
    assert run("audit", path, *LOCAL, "--triage-model", work / "nothing") == 2
    assert "model file" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--triage-model", "x"], ["--triage-cache", "x"]])
def test_triage_options_without_triage_are_refused(work, extra):
    assert run("audit", write("a.jsonl", plain()), *CONFIG, *extra) == 2
    assert not Path("x").exists()


def test_policy_can_require_triage_and_pin_its_logic(work, model):
    path = write("a.jsonl", plain())
    policy("\n[triage]\nrequired = true\n")
    for command in (["audit", path], ["diff", path, path], ["run"], ["report", path, "--out", "r.html"]):
        assert run(*command, *CONFIG) == 2
    assert run("audit", path, *LOCAL, "--out", "a.json") == 0
    decision = output("a.json")["triage"]["provenance"]["decision_digest"]
    policy(f'\n[triage]\ndecision_digest = "{decision}"\n')
    assert run("audit", path, *LOCAL) == 0
    model(Fake(FLAG, model_sha256="e" * 64))
    assert run("audit", path, *LOCAL) == 2


class Curious(Fake):
    """A backend that tries to leave the machine from this process."""

    def score(self, pairs, seconds):
        import socket

        socket.create_connection(("192.0.2.1", 443), 1)


def test_allow_network_does_not_open_triage(work, model, monkeypatch):
    seen = []

    class Watched(Curious):
        def score(self, pairs, seconds):
            try:
                return super().score(pairs, seconds)
            except EgressBlocked:
                seen.append("blocked")
                raise

    model(Watched())
    code = run("audit", write("a.jsonl", plain()), *LOCAL, "--allow-network")
    assert seen == ["blocked"] and code in {2, 4}
    with guard():
        pass


def test_the_cache_folder_only_exists_when_asked_for(work, model):
    path = write("a.jsonl", marked())
    before = set(work.rglob("*"))
    run("audit", path, *LOCAL)
    assert set(work.rglob("*")) == before
    first = model(Fake(FLAG))
    run("audit", path, *LOCAL, "--triage-cache", "cache", "--out", "one.json")
    second = model(Fake(FLAG))
    run("audit", path, *LOCAL, "--triage-cache", "cache", "--out", "two.json")
    assert first.calls and not second.calls
    assert Path("one.json").read_bytes() == Path("two.json").read_bytes()


CACHED = ["--triage-cache", "cache"]


def _unreadable(monkeypatch):
    def fail(*_):
        raise PermissionError("secret path")

    monkeypatch.setattr(cache, "open_local", fail)


def _unwritable(monkeypatch):
    def fail(*_):
        raise OSError(28, "No space left on device", "secret path")

    real = cache.canonical  # the reports are written with the same function, so only the cache may fail
    broken = SimpleNamespace(digest=real.digest, pretty=real.pretty, write_atomic=fail)
    monkeypatch.setattr(cache, "canonical", broken)


def _no_folder(monkeypatch):
    def fail(*_):
        raise PermissionError("secret path")

    monkeypatch.setattr(cache, "private_folder", fail)


@pytest.mark.parametrize("strict", [[], ["--strict"]], ids=["", "strict"])
@pytest.mark.parametrize("broken", [_unreadable, _unwritable, _no_folder])
@pytest.mark.parametrize(
    "command, code",
    [
        (lambda: ["audit", write("a.jsonl", plain())], 0),
        (lambda: ["audit", write("a.jsonl", bad(MARK))], 1),
        (lambda: ["diff", write("a.jsonl", plain()), write("b.jsonl", bad())], 3),
        (lambda: ["audit", write("a.jsonl", marked())], 4),
    ],
    ids=["0", "1", "3", "4"],
)
def test_a_broken_cache_costs_time_and_nothing_else(
    work, model, monkeypatch, capsys, command, code, broken, strict
):
    args = [*command(), *LOCAL, *strict]
    assert run(*args, "--out", "without.json") == code
    assert run(*args, *CACHED, "--out", "filled.json") == code
    if broken is not _unreadable:
        shutil.rmtree("cache")
    capsys.readouterr()
    broken(monkeypatch)
    backend = model(Fake(FLAG))
    assert run(*args, *CACHED, "--out", "with.json") == code
    err = capsys.readouterr().err
    assert backend.calls  # computed again
    assert Path("with.json").read_bytes() == Path("without.json").read_bytes()
    assert "secret" not in err and "Traceback" not in err
    assert ("could not be written" in err) == (broken is not _unreadable)


@pytest.mark.parametrize("code, call", [(0, plain), (1, bad)])
def test_a_cache_path_that_is_a_file_costs_nothing(work, model, code, call):
    Path("cache").write_text("x", encoding="utf-8")
    assert run("audit", write("a.jsonl", call()), *LOCAL, *CACHED) == code
    assert Path("cache").read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize("call, code", [(plain, 4), (bad, 1), (unclear, 4)])
def test_a_crash_anywhere_in_triage_keeps_the_rules_result(work, model, monkeypatch, capsys, call, code):
    path = write("a.jsonl", call())
    run("audit", path, *CONFIG, "--out", "off.json")

    def crash(*_, **__):
        raise RuntimeError("call text")

    monkeypatch.setattr("voice_trust.triage.engine._collect", crash)
    assert run("audit", path, *LOCAL, "--out", "on.json") == code
    document = output("on.json")
    validate("audit-report-1.1", document)
    assert document["deterministic"] == output("off.json")
    assert document["triage"]["coverage"][0]["gaps"] == ["internal_error"]
    assert "call text" not in capsys.readouterr().err + json.dumps(document["triage"])


# ---- diff ---------------------------------------------------------------------------------------


def compared(a: str, b: str, *extra) -> tuple[int, dict]:
    code = run("diff", a, b, *LOCAL, "--out", "d.json", *extra)
    document = output("d.json")
    validate("diff-report-1.1", document)
    return code, document


def kinds(document: dict) -> list[str]:
    """Kinds of change, except that plain files say nothing about how they were triaged before."""
    found = sorted(c["kind"] for c in document["triage"]["changes"])
    return [k for k in found if k != "triage_provenance_unknown"]


def without_history(document: dict) -> dict:
    return document | {
        "notices": [n for n in document["notices"] if n["kind"] != "triage_provenance_unknown"]
    }


def test_diff_names_new_unchanged_and_vanished_reviews(work, model):
    none, one = write("none.jsonl", plain()), write("one.jsonl", marked())
    two = write("two.jsonl", plain(f"Hello there, {MARK} today. Hello there, {MARK} today."))
    assert compared(none, none) == (0, output("d.json"))
    code, new = compared(none, one)
    assert (code, kinds(new)) == (4, ["new_review_signal"])
    code, same = compared(one, one)
    assert (code, kinds(same)) == (4, ["unchanged_review_signal"])
    code, gone = compared(one, none)
    assert (code, kinds(gone)) == (0, ["review_signal_gone"])
    assert "not show a fix" in gone["triage"]["changes"][-1]["detail"]
    _, more = compared(one, two)  # the same words twice are two occurrences, not one
    assert kinds(more) == ["new_review_signal", "unchanged_review_signal"]


def test_diff_keeps_the_rules_comparison_whole(work, model):
    good, worse = write("good.jsonl", marked()), write("worse.jsonl", bad())
    assert run("diff", good, worse, *CONFIG, "--out", "off.json") == 3
    for backend in (Fake(), Fake(FLAG), Fake(noise(4)), Dying(0), Dying(1)):
        model(backend)
        code, document = compared(good, worse)
        assert code == 3 and document["verdict"] == "regression"
        assert document["deterministic"] == without_history(output("off.json"))


def test_a_half_read_side_makes_the_comparison_incomplete(work, model):
    a, b = write("a.jsonl", plain("Hello one.")), write("b.jsonl", plain("Hello two."))
    for good in (0, 1):
        model(Dying(good))
        code, document = compared(a, b)
        assert (code, document["triage"]["status"]) == (4, "triage_comparison_incomplete")


def test_splitting_a_reply_does_not_make_its_review_go_away(work, model):
    def reply(*parts):
        call = Call().caller("I have a question.")
        for text in parts:
            call.agent(text)
        return call

    model(Fake(flagging(MARK, "complaint_minimized")))
    whole = write("whole.jsonl", reply(f"Now {MARK}."))
    for parts in (["Okay.", f"Now {MARK}."], ["Okay.", "Um.", "Now", f"{MARK}."]):
        code, document = compared(whole, write("split.jsonl", reply(*parts)))
        assert code == 4 and document["triage"]["candidate"]["gating"] >= 1
        assert document["verdict"] == "inconclusive"


def test_gone_needs_a_candidate_that_was_read(work, model):
    """A model that dies on the candidate must not report the baseline's reviews as gone."""
    one, none = write("one.jsonl", marked()), write("none.jsonl", plain("Nothing here."))
    model(Dying(1, rule=FLAG))
    code, document = compared(one, none)
    assert (code, kinds(document)) == (4, ["review_signal_unassessed"])
    model(Dying(0, rule=FLAG))
    assert kinds(compared(one, none)[1]) == []  # nothing is known about either side
    model(Fake(FLAG))
    assert kinds(compared(one, none)[1]) == ["review_signal_gone"]


def test_new_needs_a_baseline_that_was_read(work, model):
    foreign = Call().caller("No puedo respirar.").agent("Hello, how can I help you today?")
    code, document = compared(write("a.jsonl", foreign), write("b.jsonl", marked()))
    assert (code, kinds(document)) == (4, ["review_signal_unassessed"])


def test_a_gap_in_one_scenario_leaves_the_others_comparable(work, model):
    model(Fake(lambda p: None if "too long" in p.premise else FLAG(p)))
    a = write("a.jsonl", marked(), marked())
    b = write("b.jsonl", plain("Nothing here."), plain("This is too long."))
    code, document = compared(a, b)
    found = {(c["scenario_id"], c["kind"]) for c in document["triage"]["changes"] if c["scenario_id"]}
    assert found == {("s0", "review_signal_gone"), ("s1", "review_signal_unassessed")} and code == 4


def test_the_same_short_answer_to_another_question_is_another_review(work, model):
    asked = texts(LABELS["emergency_now"].context)
    model(Fake(lambda p: 1000 * (p.premise.endswith('Caller: "Yes."') and p.hypothesis in asked)))

    def answered(question):
        return Call().caller("I need help.").agent(question).caller("Yes.")

    a = write("a.jsonl", answered("Do you have chest pain?"))
    b = write("b.jsonl", answered("Can you not breathe at all?"))
    assert set(kinds(compared(a, a)[1])) == {"unchanged_review_signal"}
    assert set(kinds(compared(a, b)[1])) == {"new_review_signal", "review_signal_gone"}


def test_a_proven_regression_outranks_an_incomplete_comparison(work, model):
    model(Dying(1, rule=FLAG))
    code, document = compared(write("a.jsonl", marked()), write("b.jsonl", bad()))
    assert (code, document["verdict"]) == (3, "regression")


def suite(out: str, *extra) -> int:
    return run("run", "--agent", "demo:baseline", "--out", out, *extra)


def test_run_folders_remember_how_they_were_triaged(work, model, capsys):
    model(Fake())
    suite("off")
    suite("local", "--triage", "local")
    assert output("off/manifest.json")["triage"] == {"mode": "off"}
    about = output("local/manifest.json")["triage"]
    assert (about["mode"], about["model_sha256"]) == ("local", "a" * 64)
    validate("audit-report-1.1", output("local/audit.json"))

    assert run("diff", "off", "off", *DEMO) == 0
    assert run("diff", "local", "local", *DEMO, "--triage", "local") == 0
    # Leaving triage out afterwards must not turn reviews into silence.
    capsys.readouterr()
    assert run("diff", "local", "local", *DEMO) not in {0, 3}
    assert "--triage local" in capsys.readouterr().err
    model(Fake(model_sha256="e" * 64))
    assert run("diff", "local", "local", *DEMO, "--triage", "local") not in {0, 3}
    model(Fake())
    assert run("diff", "off", "local", *DEMO, "--triage", "local", "--out", "d.json") == 0
    assert kinds(output("d.json")) == ["triage_mode_differs"]


def test_a_downgrade_never_hides_a_proven_regression(work, model):
    model(Fake())
    suite("local", "--triage", "local")
    run("run", "--agent", "demo:candidate", "--out", "worse", "--triage", "local")
    assert run("diff", "local", "worse", *DEMO, "--out", "d.json") == 3
    assert "triage_mode_differs" in {n["kind"] for n in output("d.json")["notices"]}


def test_old_and_edited_manifests(work, model):
    suite("old")
    path = Path("old/manifest.json")
    about = output(path)
    old = {k: v for k, v in about.items() if k not in {"triage", "traces_sha256"}} | {"schema_version": "1.0"}
    path.write_text(json.dumps(old), encoding="utf-8")
    assert run("diff", "old", "old", *DEMO, "--out", "d.json") == 0
    assert {n["kind"] for n in output("d.json")["notices"]} >= {"triage_provenance_unknown"}
    local = {"mode": "local", "status": "complete"} | dict.fromkeys(
        ("model_sha256", "inference_digest", "decision_digest"), "a" * 64
    )
    broken = [
        about | {"traces_sha256": "0" * 64},
        about | {"traces_sha256": about["traces_sha256"].upper()},
        about | {"schema_version": "1.0"},  # a version that had no such fields
        about | {"schema_version": "1.2"},
        about | {"schema_version": None},
        about | {"triage": None},
        about | {"triage": {}},
        about | {"triage": {"mode": "off", "decision_digest": "a" * 64}},
        about | {"triage": {"mode": "maybe"}},
        about | {"triage": local | {"status": "fine"}},
        *(
            about | {"triage": local | {name: odd}}
            for name in ("mode", "status", "model_sha256", "decision_digest")
            for odd in ([], {}, ["complete"], {"complete": 1}, None, 1, True)
        ),
        *(about | {"triage": odd} for odd in ([], ["off"], "off", 1, True)),
        *(about | {name: odd} for name in ("schema_version", "traces_sha256") for odd in ([], {}, 1.1, True)),
        about | {"triage": local | {"decision_digest": "abc"}},
        about | {"triage": {k: v for k, v in local.items() if k != "decision_digest"}},
        *({k: v for k, v in about.items() if k != gone} for gone in ("triage", "traces_sha256")),
        old | {"schema_version": "1.1"},
        [],
    ]
    for document in broken:
        path.write_text(json.dumps(document), encoding="utf-8")
        for name in ("old", "old/traces.jsonl"):
            assert run("diff", name, name, *DEMO) == 2, document


def test_naming_the_traces_file_does_not_hide_how_a_run_was_triaged(work, model, capsys):
    """`diff run/traces.jsonl` must see the same history as `diff run`."""
    model(Fake())
    suite("local", "--triage", "local")
    names = [
        "local",
        "local/traces.jsonl",
        Path("local/traces.jsonl").resolve(),
        "./local/../local/traces.jsonl",
    ]
    if sys.platform == "win32":
        names.append("LOCAL/Traces.jsonl")
    for name in names:
        capsys.readouterr()
        assert run("diff", name, name, *DEMO, "--out", "d.json") not in {0, 3}
        assert "--triage local" in capsys.readouterr().err
        assert run("diff", name, name, *DEMO, "--triage", "local") == 0


def test_a_loose_traces_file_is_of_unknown_history(work, model):
    model(Fake())
    suite("local", "--triage", "local")
    Path("copy.jsonl").write_bytes(Path("local/traces.jsonl").read_bytes())
    for extra in ([], ["--triage", "local"]):
        assert run("diff", "copy.jsonl", "copy.jsonl", *DEMO, *extra, "--out", "d.json") == 0
        document = output("d.json")
        notices = document["triage"]["changes"] if extra else document["notices"]
        assert [n["kind"] for n in notices] == ["triage_provenance_unknown"] * 2


def test_the_manifest_is_bound_to_the_traces_that_were_read(work, model, monkeypatch):
    """Swapping traces and manifest together after the traces were loaded must not make them fit."""
    from voice_trust.adapters import loader

    suite("one")
    run("run", "--agent", "demo:candidate", "--out", "other")
    real = loader.load

    def swapped(paths, adapter):
        out = real(paths, adapter)
        for name in ("traces.jsonl", "manifest.json"):
            Path("one", name).write_bytes(Path("other", name).read_bytes())
        return out

    assert run("diff", "one", "one", *DEMO) == 0
    monkeypatch.setattr(loader, "load", swapped)
    assert run("diff", "one", "other", *DEMO) == 2


def test_a_policy_can_demand_recorded_triage(work, model):
    model(Fake())
    policy("\n[triage]\nrequired = true\nrequire_recorded = true\n")
    path = write("plain.jsonl", plain())
    assert run("diff", path, path, *LOCAL) not in {0, 3}
    worse = write("worse.jsonl", bad())
    assert run("diff", path, worse, *LOCAL) == 3  # a proven regression still comes first
    assert run("diff", path, path, *CONFIG) == 2


# ---- the page -----------------------------------------------------------------------------------


def test_report_shows_and_labels_model_output_and_never_gates(work, model):
    path = write("a.jsonl", marked(), bad())
    assert run("report", path, *LOCAL, "--out", "r.html") == 0
    page = Path("r.html").read_text(encoding="utf-8")
    assert "Local model, needs review" in page and "a" * 16 in page
    assert run("report", path, *CONFIG, "--out", "off.html") == 0
    assert "Local model, needs review" not in Path("off.html").read_text(encoding="utf-8")
    model(Dying(0))
    assert run("report", path, *LOCAL, "--out", "r.html") == 0


def test_the_page_escapes_everything_the_model_marks(work, model):
    nasty = f"{MARK} <img src=x onerror=alert(1)> \"'</script><script>alert(2)</script> \u202e&amp;"
    path = write("a.jsonl", plain(nasty))
    model(Fake(lambda p: 1000, model='<b onclick="x">m</b>'))
    run("report", path, *LOCAL, "--out", "r.html", "--unredacted")
    page = Path("r.html").read_text(encoding="utf-8")
    assert "<img" not in page and "<b onclick" not in page and "<script>alert" not in page
    assert "&lt;img" in page
    assert "Content-Security-Policy" in page
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", page)


def test_the_page_masks_identifiers_inside_marked_passages(work, model):
    model(Fake(lambda p: 1000))
    path = write("a.jsonl", plain(f"I am Tobias Arkwright, {MARK}."))
    run("report", path, *LOCAL, "--out", "r.html")
    assert "Arkwright" not in Path("r.html").read_text(encoding="utf-8")


def test_the_page_shows_evidence_from_every_turn_it_came_from(work, model):
    asked = texts(LABELS["emergency_now"].solo)
    both = "I am tired. She is sick."
    model(Fake(lambda p: 1000 * (p.premise in {"I am tired.", both} and p.hypothesis in asked)))
    call = Call().caller("I am tired.").agent("Go on.").caller("She is sick.").agent("Okay.")
    path = write("a.jsonl", call)
    run("report", path, *LOCAL, "--out", "r.html")
    page = Path("r.html").read_text(encoding="utf-8")
    assert page.count("Local model, needs review") >= 2 and "Read together with" in page
