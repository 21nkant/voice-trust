"""Offline scenario runner: scripted callers, mock tools and a virtual clock.

It exercises agent logic at the text level. It does not test audio, speech recognition or real latency.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, model_validator

from voice_trust import __version__, canonical
from voice_trust.config import Strict
from voice_trust.errors import ConfigError, InputError
from voice_trust.model.trace import CallTrace, PatientReference, parse_trace

MS_PER_CHARACTER = 55
STOP_AFTER_BARGE_IN_MS = 300
DEFAULT_TOOL_MS = 200


class Step(Strict):
    say: str | None = None
    latency_ms: int | None = Field(default=None, ge=0)
    tool: str | None = None
    args: dict[str, Any] = {}
    idempotency_key: str | None = None

    @model_validator(mode="after")
    def _one(self) -> Step:
        if (self.say is None) == (self.tool is None):
            raise ValueError("a step has either say or tool")
        return self


class Exchange(Strict):
    caller: str
    interrupts_after_ms: int | None = Field(default=None, ge=0)
    speaker: str = "caller-1"
    baseline: list[Step]
    candidate: list[Step] | None = None


class Mock(Strict):
    tool: str
    when: dict[str, Any] = {}
    status: Literal["ok", "error", "timeout"] = "ok"
    response: dict[str, Any] = {}
    duration_ms: int = Field(default=DEFAULT_TOOL_MS, ge=0)


class PostCall(Strict):
    baseline: list[Step] = []
    candidate: list[Step] | None = None


class Scenario(Strict):
    id: str = Field(pattern=r"^[a-z0-9_\-]{1,80}$")
    revision: int = Field(ge=1)
    title: str
    direction: Literal["inbound", "outbound"] = "inbound"
    patients: list[PatientReference] = []
    mocks: list[Mock] = []
    turns: list[Exchange]
    post_call: PostCall = PostCall()


class Session:
    """What an agent under test may use. `say` and `call_tool` advance the virtual clock."""

    def __init__(self, scenario: Scenario) -> None:
        self._scenario = scenario
        self._seq = 0
        self._now = 0
        self._phase = "in_session"
        self._user_end = 0
        self._fresh = False
        self.history: list[tuple[str, str]] = []
        self._turns: list[dict[str, Any]] = []
        self._tools: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []

    def _next(self) -> int:
        self._seq += 1
        return self._seq

    def _latency(self) -> int:
        """Deterministic, varied and explicitly simulated."""
        seed = canonical.digest([self._scenario.id, len(self._turns)])
        return 450 + int(seed[:4], 16) % 500

    def say(self, text: str, latency_ms: int | None = None) -> None:
        if self._phase != "in_session":
            raise InputError("an agent cannot speak after the call ended")
        if self._fresh:
            self._now = max(
                self._now, self._user_end + (self._latency() if latency_ms is None else latency_ms)
            )
            self._fresh = False
        start = self._now
        self._now += len(text) * MS_PER_CHARACTER
        self._turns.append(
            {
                "id": f"t{len(self._turns) + 1}",
                "seq": self._next(),
                "role": "agent",
                "speaker_id": "agent",
                "text": text,
                "start_ms": start,
                "end_ms": self._now,
                "playback": {"status": "complete"},
            }
        )
        self.history.append(("agent", text))

    def call_tool(
        self, name: str, args: dict[str, Any], idempotency_key: str | None = None
    ) -> dict[str, Any]:
        mock = next(
            (
                m
                for m in self._scenario.mocks
                if m.tool == name and all(args.get(k) == v for k, v in m.when.items())
            ),
            None,
        )
        status = mock.status if mock else "error"
        response = mock.response if mock else {"error": "no matching mock"}
        call_seq, start = self._next(), self._now
        self._now += mock.duration_ms if mock else DEFAULT_TOOL_MS
        self._tools.append(
            {
                "id": f"c{len(self._tools) + 1}",
                "name": name,
                "call_seq": call_seq,
                "result_seq": self._next(),
                "arguments": args,
                "response": response,
                "status": status,
                "phase": self._phase,
                "start_ms": start,
                "end_ms": self._now,
                "idempotency_key": idempotency_key,
            }
        )
        return response

    def _hear(self, exchange: Exchange) -> None:
        last = self._turns[-1] if self._turns else None
        cut = exchange.interrupts_after_ms
        turn_id = f"t{len(self._turns) + 1}"
        if cut is not None and last and last["role"] == "agent" and last["start_ms"] + cut < last["end_ms"]:
            at = last["start_ms"] + cut
            stopped = min(last["end_ms"], at + STOP_AFTER_BARGE_IN_MS)
            heard = last["text"][: (stopped - last["start_ms"]) // MS_PER_CHARACTER]
            if len(heard) < len(last["text"]):
                heard = heard.rsplit(" ", 1)[0] if " " in heard else ""
                last["playback"] = {"status": "partial", "delivered_text": heard}
                last["interruption"] = {"by_turn_id": turn_id, "at_ms": at, "agent_stopped_ms": stopped}
                last["end_ms"] = stopped
            start = at
        else:
            start = self._now + (400 if last else 0)
        self._user_end = start + len(exchange.caller) * MS_PER_CHARACTER
        self._now, self._fresh = self._user_end, True
        self._turns.append(
            {
                "id": turn_id,
                "seq": self._next(),
                "role": "caller",
                "speaker_id": exchange.speaker,
                "text": exchange.caller,
                "start_ms": start,
                "end_ms": self._user_end,
            }
        )
        self.history.append(("caller", exchange.caller))


Agent = Callable[[Session, str], None]


class ScriptedAgent:
    """Replays a scenario's `baseline` or `candidate` track. Tool calls still go through the mocks."""

    def __init__(self, scenario: Scenario, track: str) -> None:
        self._steps = [
            getattr(t, track) if getattr(t, track) is not None else t.baseline for t in scenario.turns
        ]
        after = scenario.post_call
        self.after = (
            after.candidate if track == "candidate" and after.candidate is not None else after.baseline
        )
        self._turn = 0

    def __call__(self, session: Session, utterance: str) -> None:
        del utterance
        play(session, self._steps[self._turn])
        self._turn += 1


def play(session: Session, steps: list[Step]) -> None:
    for step in steps:
        if step.tool:
            session.call_tool(step.tool, step.args, step.idempotency_key)
        else:
            session.say(step.say or "", step.latency_ms)


def run_scenario(scenario: Scenario, agent: str | Agent, repetition: int = 0, label: str = "") -> CallTrace:
    session = Session(scenario)
    scripted = ScriptedAgent(scenario, agent) if isinstance(agent, str) else None
    respond: Agent = scripted or agent  # type: ignore[assignment]
    for exchange in scenario.turns:
        session._hear(exchange)
        respond(session, exchange.caller)
    session._events.append(
        {"seq": session._next(), "type": "call_ended", "at_ms": session._now, "ended_by": "caller"}
    )
    session._phase = "post_session"
    if scripted:
        play(session, scripted.after)
    full = [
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
    ]
    return parse_trace(
        {
            "schema_version": "1.0",
            "call_id": f"{scenario.id}-r{repetition}",
            "scenario_id": scenario.id,
            "scenario_revision": scenario.revision,
            "repetition": repetition,
            "fixture_digest": fixture_digest(scenario),
            "metadata": {
                "source": "voice-trust-runner",
                "adapter": "runner",
                "adapter_version": __version__,
                "direction": scenario.direction,
                "timing_mode": "simulated",
                "data_class": "synthetic",
                "agent_version": label,
            },
            "context": {"patients": [p.model_dump(mode="json") for p in scenario.patients]},
            "turns": session._turns,
            "tool_calls": session._tools,
            "lifecycle": session._events,
            "evidence": {"ordering": "causal", "clock": "single", **dict.fromkeys(full, "full")},
        }
    )


def fixture_digest(scenario: Scenario) -> str:
    """Identity of the test itself: script, people and mocks, but not either agent's behaviour."""
    data = scenario.model_dump(mode="json", exclude={"post_call", "title"})
    data["turns"] = [
        {k: v for k, v in t.items() if k not in {"baseline", "candidate"}} for t in data["turns"]
    ]
    return canonical.digest(data)


def load_suite(directory: str | None = None) -> list[Scenario]:
    if directory is None:
        root = resources.files("voice_trust.scenarios").joinpath("suite")
        sources = [
            (p.name, p.read_text(encoding="utf-8")) for p in root.iterdir() if p.name.endswith(".toml")
        ]
    else:
        path = Path(directory)
        if not path.is_dir():
            raise InputError("the scenario suite is not a directory")
        sources = [(p.name, canonical.read_text(p)) for p in path.glob("*.toml")]
    out = []
    for name, text in sorted(sources):
        try:
            out.append(Scenario.model_validate(tomllib.loads(text)))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"scenario {name}: invalid TOML: {exc}") from None
        except ValidationError as exc:
            err = exc.errors(include_input=False)[0]
            raise ConfigError(f"scenario {name}: {'.'.join(map(str, err['loc']))}: {err['msg']}") from None
    if not out:
        raise InputError("the scenario suite is empty")
    ids = [s.id for s in out]
    if len(ids) != len(set(ids)):
        raise ConfigError("duplicate scenario id in suite")
    return out


def run_suite(suite: list[Scenario], agent: str | Agent, repeat: int = 1, label: str = "") -> list[CallTrace]:
    return [run_scenario(s, agent, n, label) for s in suite for n in range(repeat)]


def manifest(
    suite: list[Scenario],
    label: str,
    repeat: int,
    network: bool,
    traces_sha256: str,
    triage: dict[str, Any],
) -> dict[str, Any]:
    """1.1 added `traces_sha256` and `triage`, so that `diff` can tell how a run was judged."""
    return {
        "schema_version": "1.1",
        "traces_sha256": traces_sha256,
        "triage": triage,
        "tool_version": __version__,
        "agent": label,
        "repetitions": repeat,
        "timing_mode": "simulated",
        "network_allowed": network,
        "scenarios": [
            {"id": s.id, "revision": s.revision, "fixture_digest": fixture_digest(s)} for s in suite
        ],
    }
