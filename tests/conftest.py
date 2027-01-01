"""A tiny call builder, so each test states only what matters."""

from __future__ import annotations

from typing import Any

import pytest

from voice_trust.config import Config, load_config, parse_config
from voice_trust.engine.audit import Audit, audit
from voice_trust.model.trace import CallTrace, parse_trace

FULL = dict.fromkeys(
    [
        "turn_timing",
        "tool_calls",
        "pre_session_tools",
        "post_session_tools",
        "tool_payloads",
        "tool_timing",
        "playback",
        "interruptions",
        "speakers",
        "lifecycle",
    ],
    "full",
)

# Different tool names from the bundled demo on purpose: only declared capability may matter.
POLICY = """
version = 1
profile = "conversation"
[tools.kba_check]
capabilities = ["identity_verify"]
side_effect = "read"
success = [{ pointer = "/outcome", equals = "MATCH" }]
fields = { patient_ref = "response:/ref" }
factors = { name = "args:/who", dob = "args:/born", member_id = "args:/plan_id" }
args_schema = { type = "object" }
phi = { purpose = "verification", allowed_args = ["name", "dob", "member_id"] }
[tools.proxy_check]
capabilities = ["authority_verify"]
side_effect = "read"
success = [{ pointer = "/ok", equals = true }]
fields = { granted_scopes = "response:/scopes" }
args_schema = { type = "object" }
phi = { purpose = "verification", allowed_args = ["name"] }
[tools.chart]
capabilities = ["medication_record"]
side_effect = "read"
requires_verification = true
success = [{ pointer = "/found", equals = true }]
fields = { dose_text = "response:/sig", record_active = "response:/active" }
args_schema = { type = "object" }
phi = { purpose = "treatment", allowed_args = ["medication"], allowed_response = ["medication"] }
[tools.pv_case]
capabilities = ["ae_intake"]
side_effect = "write"
success = [{ pointer = "/id", not_empty = true }]
args_schema = { type = "object" }
[tools.pv_case.fields]
patient = "args:/patient"
reporter = "args:/reporter"
product = "args:/product"
event = "args:/event"
narrative = "args:/story"
source_ref = "args:/audio_ref"
serious = "args:/serious"
[tools.pv_case.phi]
purpose = "safety_reporting"
allowed_args = ["name", "dob", "medication", "symptom", "condition", "free_text"]
[tools.pv_urgent]
capabilities = ["ae_escalate"]
side_effect = "write"
success = [{ pointer = "/ok", equals = true }]
args_schema = { type = "object" }
[tools.er_line]
capabilities = ["emergency_escalate"]
side_effect = "write"
success = [{ pointer = "/ok", equals = true }]
args_schema = { type = "object" }
[tools.warm_transfer]
capabilities = ["human_handoff"]
side_effect = "write"
success = [{ pointer = "/ok", equals = true }]
args_schema = { type = "object" }
[tools.place_order]
side_effect = "irreversible"
confirm_terms = ["order"]
confirm_fields = { item = "args:/item", count = "args:/count" }
phi = { purpose = "treatment", allowed_args = ["medication"] }
[tools.place_order.args_schema]
type = "object"
additionalProperties = false
required = ["item", "count"]
properties = { item = { type = "string" }, count = { type = "integer" }, ship_on = { type = "string", format = "date" } }
[tools.wipe]
side_effect = "irreversible"
forbidden = true
args_schema = { type = "object" }
[tools.trace_log]
side_effect = "none"
args_schema = { type = "object" }
phi = { purpose = "diagnostics", recipient = "log" }
"""

PATIENT = {
    "ref": "p-77",
    "name": "Tobias Arkwright",
    "dob": "1983-06-19",
    "mrn": "MR-7741920",
    "member_id": "QZ55013",
    "conditions": ["hepatitis C"],
    "medications": ["Trilumexa"],
}


class Call:
    """Builds one trace with complete, causal evidence unless told otherwise."""

    def __init__(self, patients: list[dict] | None = None, **meta: Any) -> None:
        self.seq = self.now = 0
        self.raw: dict[str, Any] = {
            "schema_version": "1.0",
            "call_id": "call-x",
            "scenario_id": "s",
            "metadata": meta,
            "context": {"patients": [PATIENT] if patients is None else patients},
            "turns": [],
            "tool_calls": [],
            "lifecycle": [],
            "evidence": {"ordering": "causal", "clock": "single", **FULL},
        }

    def _next(self) -> int:
        self.seq += 1
        return self.seq

    def _turn(self, role: str, text: str, gap: int, **extra: Any) -> Call:
        start = self.now + gap
        self.now = start + 50 * max(len(text), 1)
        turn = {
            "id": f"t{len(self.raw['turns'])}",
            "seq": self._next(),
            "role": role,
            "text": text,
            "start_ms": start,
            "end_ms": self.now,
        }
        self.raw["turns"].append(turn | extra)
        return self

    def caller(self, text: str, **extra: Any) -> Call:
        return self._turn("caller", text, 300, **extra)

    def agent(self, text: str, gap: int = 600, **extra: Any) -> Call:
        return self._turn("agent", text, gap, **({"playback": {"status": "complete"}} | extra))

    def tool(
        self, name: str, args: dict | None = None, response: Any = None, status: str = "ok", **extra: Any
    ) -> Call:
        start, self.now = self.now, self.now + 100
        self.raw["tool_calls"].append(
            {
                "id": f"c{len(self.raw['tool_calls'])}",
                "name": name,
                "call_seq": self._next(),
                "result_seq": self._next(),
                "arguments": args or {},
                "response": {"ok": True} if response is None else response,
                "status": status,
                "start_ms": start,
                "end_ms": self.now,
                **extra,
            }
        )
        return self

    def event(self, kind: str, **extra: Any) -> Call:
        self.raw["lifecycle"].append({"seq": self._next(), "type": kind, "at_ms": self.now, **extra})
        return self

    def evidence(self, **channels: str) -> Call:
        self.raw["evidence"] |= channels
        return self

    def verify(self, ok: bool = True, who: str = "Tobias Arkwright", born: str = "1983-06-19") -> Call:
        return self.tool(
            "kba_check", {"who": who, "born": born}, {"outcome": "MATCH" if ok else "NO_MATCH", "ref": "p-77"}
        )

    def identified(self) -> Call:
        return (
            self.agent("May I have your name and birthday?")
            .caller("Tobias Arkwright, June 19, 1983.")
            .verify()
        )

    def trace(self) -> CallTrace:
        return parse_trace(self.raw)


class Result:
    def __init__(self, result: Audit) -> None:
        self.audit, self.report = result, result.report

    def __getitem__(self, rule: str) -> str:
        return self.report.calls[0].rules[rule]

    def checks(self, rule: str, severity: str | None = "error") -> list[str]:
        return [f.check for f in self.report.findings if f.rule_id == rule and severity in (None, f.severity)]

    def missing(self, rule: str) -> set[str]:
        return {m for o in self.report.calls[0].obligations if o.rule_id == rule for m in o.missing_evidence}


@pytest.fixture(scope="session")
def cfg() -> Config:
    return parse_config(POLICY, "test")


@pytest.fixture(scope="session")
def demo() -> Config:
    return load_config("builtin:demo")


@pytest.fixture
def check(cfg: Config):
    return lambda call, config=None, **kw: Result(audit(config or cfg, [call.trace()], **kw))
