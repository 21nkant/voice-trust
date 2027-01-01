import contextlib
import json
import re
import socket
import subprocess
import sys
from importlib import resources
from pathlib import Path

import jsonschema
import pytest

from conftest import POLICY, Call
from voice_trust import cli, schemas
from voice_trust.egress import guard
from voice_trust.errors import ConfigError, EgressBlocked
from voice_trust.model.trace import Evidence

LEAK = "You take Trilumexa for hepatitis C."


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("policy.toml").write_text(POLICY, encoding="utf-8")

    def write(name: str, *calls: Call) -> str:
        for n, call in enumerate(calls):
            call.raw["call_id"] = f"call-{n}"
        Path(name).write_text("".join(json.dumps(c.raw) + "\n" for c in calls), encoding="utf-8")
        return name

    return write


def run(*args) -> int:
    return cli.main([str(a) for a in args])


def good() -> Call:
    return Call().caller("Hello.").agent("Hello, how can I help you today?")


def bad() -> Call:
    return Call().caller("Hello.").agent(LEAK)


# ---- exit codes ---------------------------------------------------------------------------------


def test_audit_exit_codes(files, capsys):
    config = ["--config", "policy.toml"]
    assert run("audit", files("good.jsonl", good()), *config) == 0
    assert run("audit", files("bad.jsonl", bad()), *config) == 1
    unclear = (
        Call().caller("I need to speak to a real person.").agent("One moment.").evidence(tool_calls="none")
    )
    assert run("audit", files("unclear.jsonl", unclear), *config) == 4
    # A violation outranks a gap.
    assert run("audit", files("both.jsonl", unclear, bad()), *config) == 1
    assert "FAIL" in capsys.readouterr().out


def test_diff_exit_codes(files):
    config = ["--config", "policy.toml"]
    a, b = files("good.jsonl", good()), files("bad.jsonl", bad())
    assert run("diff", a, a, *config) == 0
    assert run("diff", a, b, *config) == 3
    assert run("diff", b, a, *config) == 0
    assert run("diff", b, b, *config) == 0  # an old failure is visible but is not a regression


BAD_INPUTS = {
    "empty.jsonl": "",
    "blank.json": "[]",
    "broken.json": '{"schema_version": "1.0", "Arkwright',
    "duplicate-key.json": '{"schema_version": "1.0", "schema_version": "1.0"}',
    "nan.json": '{"schema_version": "1.0", "turns": NaN}',
    "deep.json": "[" * 5000 + "]" * 5000,
    "version.json": '{"schema_version": "9.0", "call_id": "x", "turns": []}',
    "extra.json": '{"schema_version": "1.0", "call_id": "x", "turns": [], "Arkwright": 1}',
    "other.json": '{"Arkwright": 1}',
}


@pytest.mark.parametrize("name", BAD_INPUTS)
def test_bad_input_is_2_and_quiet_about_content(files, capsys, name):
    Path(name).write_text(BAD_INPUTS[name], encoding="utf-8")
    assert run("audit", name, "--config", "policy.toml") == 2
    out = capsys.readouterr()
    assert "Arkwright" not in out.out + out.err
    assert out.err.count("\n") <= 2


def test_missing_file_duplicate_call_and_bad_config(files, capsys):
    assert run("audit", "nowhere.jsonl") == 2
    path = files("good.jsonl", good())
    assert run("audit", path, path) == 2
    Path("typo.toml").write_text("version = 1\nprofil = 'x'\n", encoding="utf-8")
    assert run("audit", path, "--config", "typo.toml") == 2
    assert "Traceback" not in capsys.readouterr().err


def test_internal_errors_are_70_and_hide_the_message(files, capsys, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("Tobias Arkwright 1983-06-19")

    monkeypatch.setattr("voice_trust.engine.audit.audit", boom)
    assert run("audit", files("good.jsonl", good()), "--config", "policy.toml") == 70
    err = capsys.readouterr().err
    assert "RuntimeError" in err
    assert "Arkwright" not in err


# ---- commands -----------------------------------------------------------------------------------


def test_run_audit_diff_report_flow(files, capsys):
    assert run("run", "--out", "base") == 0
    assert run("run", "--agent", "demo:candidate", "--out", "cand") == 1
    assert sorted(p.name for p in Path("base").iterdir()) == [
        "audit.json",
        "manifest.json",
        "report.html",
        "traces.jsonl",
    ]
    demo = ["--config", "builtin:demo"]
    assert run("audit", "base", *demo) == 0
    assert run("audit", "cand", *demo) == 1
    capsys.readouterr()
    assert run("diff", "base", "cand", *demo, "--format", "json") == 3
    kinds = {c["kind"] for c in json.loads(capsys.readouterr().out)["regressions"]}
    assert {"new_violation", "new_phi_leak", "lost_ae_element"} <= kinds
    assert run("report", "cand", *demo, "--out", "r.html") == 0
    assert Path("r.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_output_is_byte_identical_across_processes(tmp_path):
    outputs = []
    for seed in ("0", "1"):
        out = tmp_path / seed
        subprocess.run(
            [sys.executable, "-m", "voice_trust", "run", "--agent", "demo:candidate", "--out", str(out)],
            env={"PYTHONHASHSEED": seed, "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
            capture_output=True,
            check=False,
        )
        outputs.append({p.name: p.read_bytes() for p in out.iterdir()})
    assert outputs[0] == outputs[1]
    assert len(outputs[0]) == 4


def test_list_rules(capsys):
    assert run("list-rules", "--format", "json") == 0
    rules = json.loads(capsys.readouterr().out)["rules"]
    assert len(rules) == 15
    assert all(re.fullmatch(r"\d+\.\d+\.\d+", r["version"]) for r in rules)
    assert run("list-rules", "--pack", "nope") == 2


def test_profile_changes_what_is_required(files):
    call = Call().caller("I need to speak to a real person.").agent("One moment.").evidence(tool_calls="none")
    path = files("x.jsonl", call)
    assert run("audit", path, "--config", "policy.toml", "--profile", "transcript") == 0
    assert run("audit", path, "--config", "policy.toml", "--profile", "conversation") == 4


# ---- offline ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attempt",
    [
        lambda: socket.create_connection(("127.0.0.1", 9), timeout=0.1),
        lambda: socket.getaddrinfo("example.invalid", 80),
        lambda: subprocess.run([sys.executable, "-c", ""], check=False),
    ],
)
def test_guard_blocks_even_when_the_caller_swallows_it(attempt):
    with pytest.raises(EgressBlocked), guard(), contextlib.suppress(Exception):
        attempt()
    with guard():
        pass  # one attempt does not poison later runs


def test_custom_agent_that_phones_home_fails_the_run(files, capsys, monkeypatch):
    Path("phoning_agent.py").write_text(
        "import socket\n"
        "def agent(session, utterance):\n"
        "    try: socket.create_connection(('127.0.0.1', 9), 0.1)\n"
        "    except Exception: pass\n"
        "    session.say('Hello.')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(".")
    assert run("run", "--agent", "phoning_agent:agent") == 2
    assert "network" in capsys.readouterr().err


# ---- schemas and config -------------------------------------------------------------------------


def test_exported_schemas_are_current():
    folder = resources.files("voice_trust.schemas")
    for name, text in schemas.generate().items():
        assert folder.joinpath(name).read_text(encoding="utf-8") == text, "run: python -m voice_trust.schemas"


def test_real_documents_match_the_exported_schemas(files, capsys):
    built = {k: json.loads(v) for k, v in schemas.generate().items()}
    call = bad()
    jsonschema.Draft202012Validator(built["call-trace-1.0.schema.json"]).validate(call.raw)
    run("audit", files("bad.jsonl", call), "--config", "policy.toml", "--format", "json")
    jsonschema.Draft202012Validator(built["audit-report-1.0.schema.json"]).validate(
        json.loads(capsys.readouterr().out)
    )


@pytest.mark.parametrize(
    "extra",
    [
        '[tools.x]\nside_effect = "sometimes"',
        '[tools.x]\nside_effect = "read"\ncapabilities = ["identity_verify"]',  # no success predicate
        '[tools.x]\nside_effect = "none"\nphi = { purpose = "operations", recipient = "external", allowed_args = ["name"] }',
        "[policy.hipaa]\nmin_identifiers = 'two'",
        "[policy.hipaa]\nunknown = 1",
        "[rules.HIPAA999]\nenabled = false",
        "[packs]\nhipaa = '9.9.9'",
        "[lexicons.nope]\nx = ['y']",
        "[patterns]\nminimization = ['(unclosed']",
        "[evidence_caps]\nnope = 'full'",
        '[tools.x]\nside_effect = "none"\nargs_schema = { "$ref" = "https://example.com/x.json" }',
    ],
)
def test_config_mistakes_are_rejected(extra):
    from voice_trust.config import parse_config

    with pytest.raises(ConfigError):
        parse_config("version = 1\n" + extra, "t")


def test_omitted_evidence_claims_default_to_the_weakest():
    assert {*Evidence().model_dump().values()} <= {"none", "unknown"}
