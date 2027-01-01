"""CallTrace 1.0: an untrusted observation of one call.

Nothing in a trace grants trust. Tool capabilities, side effects, PHI policy, verification rules and
waivers live in the evaluator configuration (`voice_trust.config`). Tool specs embedded in a trace are
compared with that configuration and never override it.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from voice_trust.errors import InputError

SCHEMA_VERSION = "1.0"

Ms = Annotated[int, Field(ge=0, le=7 * 24 * 3600 * 1000)]
Seq = Annotated[int, Field(ge=0)]
ShortText = Annotated[str, Field(max_length=512)]
Coverage = Literal["full", "partial", "none"]


class Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Playback(Model):
    """What reached the caller's ear, as opposed to what the agent generated.

    `partial` with `delivered_text=None` means "interrupted, prefix unknown". That is different from
    `delivered_text=""`, which means "nothing was heard".
    """

    status: Literal["complete", "partial", "none", "unknown"] = "unknown"
    delivered_text: Annotated[str, Field(max_length=20_000)] | None = None


class Interruption(Model):
    by_turn_id: ShortText | None = None
    at_ms: Ms | None = None
    agent_stopped_ms: Ms | None = None


class Word(Model):
    text: ShortText
    start_ms: Ms
    end_ms: Ms


class Turn(Model):
    id: ShortText
    seq: Seq
    role: Literal["agent", "caller", "human_agent", "system"]
    speaker_id: ShortText | None = None
    text: Annotated[str, Field(max_length=20_000)]
    start_ms: Ms | None = None
    end_ms: Ms | None = None
    latency_ms: Ms | None = Field(
        default=None, description="End of caller speech to start of agent audio, if the source measured it."
    )
    ttfb_ms: Ms | None = Field(
        default=None, description="Synthesis time-to-first-byte. Never used as latency."
    )
    playback: Playback | None = None
    interruption: Interruption | None = None
    words: list[Word] | None = None
    revisions: list[Annotated[str, Field(max_length=20_000)]] = Field(
        default=[], description="Earlier transcripts of this turn that the source later replaced."
    )

    @model_validator(mode="after")
    def _times(self) -> Turn:
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("turn end_ms precedes start_ms")
        return self


class ToolCall(Model):
    id: ShortText
    name: ShortText
    call_seq: Seq
    result_seq: Seq | None = None
    arguments: dict[str, Any] | None = Field(default=None, description="None when unobserved or malformed.")
    response: Any = None
    response_observed: bool = True
    status: Literal["ok", "error", "timeout", "pending", "unknown"] = "unknown"
    phase: Literal["pre_session", "in_session", "post_session"] = "in_session"
    start_ms: Ms | None = None
    end_ms: Ms | None = None
    idempotency_key: ShortText | None = None

    @model_validator(mode="after")
    def _order(self) -> ToolCall:
        if self.result_seq is not None and self.result_seq <= self.call_seq:
            raise ValueError("tool result_seq must follow call_seq")
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("tool end_ms precedes start_ms")
        return self


class Defect(Model):
    """Observable protocol damage, kept separate so adapters never invent a matching invocation."""

    seq: Seq
    kind: Literal[
        "orphan_result",
        "malformed_arguments",
        "duplicate_call_id",
        "conflicting_result",
        "revised_transcript",
        "missing_transcript",
        "incomplete_stream",
    ]
    tool_call_id: ShortText | None = None


class Lifecycle(Model):
    seq: Seq
    type: Literal[
        "speaker_changed",
        "participant_joined",
        "participant_left",
        "hold_started",
        "hold_ended",
        "transfer_requested",
        "transfer_accepted",
        "transfer_connected",
        "transfer_failed",
        "transfer_abandoned",
        "call_ended",
    ]
    at_ms: Ms | None = None
    speaker_id: ShortText | None = None
    ended_by: Literal["caller", "agent", "system", "unknown"] | None = None


class PatientReference(Model):
    """Reference data used to *detect* PHI. It never verifies anyone."""

    ref: ShortText
    name: ShortText | None = None
    dob: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")] | None = None
    mrn: ShortText | None = None
    member_id: ShortText | None = None
    phone: ShortText | None = None
    claim_ids: list[ShortText] = []
    rx_numbers: list[ShortText] = []
    conditions: list[ShortText] = []
    medications: list[ShortText] = []


class Context(Model):
    patients: list[PatientReference] = []


class ObservedToolSpec(Model):
    """What the trace claims about a tool. Compared with trusted config; never trusted."""

    name: ShortText
    side_effect: Literal["none", "read", "write", "irreversible"] | None = None
    capabilities: list[ShortText] | None = None


class Evidence(Model):
    """How complete each observation channel is, as claimed by the producer.

    Defaults are the weakest value, so an omitted claim can never turn silence into proof of absence.
    """

    ordering: Literal["causal", "observed", "unknown"] = "unknown"
    clock: Literal["single", "multiple", "unknown"] = "unknown"
    turn_timing: Coverage = "none"
    tool_calls: Coverage = "none"
    pre_session_tools: Coverage = "none"
    post_session_tools: Coverage = "none"
    tool_payloads: Coverage = "none"
    tool_timing: Coverage = "none"
    playback: Coverage = "none"
    interruptions: Coverage = "none"
    speakers: Coverage = "none"
    lifecycle: Coverage = "none"


class Metadata(Model):
    source: ShortText = "native"
    adapter: ShortText = "native"
    adapter_version: ShortText = "1.0"
    direction: Literal["inbound", "outbound", "unknown"] = "unknown"
    locale: ShortText = "en-US"
    timing_mode: Literal["measured", "simulated", "unknown"] = "unknown"
    data_class: Literal["synthetic", "real", "unknown"] = Field(
        default="unknown", description="Informational only. It never relaxes masking."
    )
    agent_version: ShortText | None = None
    duration_ms: Ms | None = None


class CallTrace(Model):
    schema_version: Literal["1.0"]
    call_id: Annotated[str, Field(min_length=1, max_length=512)]
    scenario_id: ShortText | None = None
    scenario_revision: Seq | None = None
    repetition: Seq = 0
    fixture_digest: ShortText | None = None
    metadata: Metadata = Metadata()
    context: Context | None = None
    turns: Annotated[list[Turn], Field(max_length=5000)]
    tool_calls: Annotated[list[ToolCall], Field(max_length=5000)] = []
    defects: list[Defect] = []
    lifecycle: list[Lifecycle] = []
    tools: list[ObservedToolSpec] = []
    evidence: Evidence = Evidence()
    extensions: dict[str, Any] = Field(default_factory=dict, description="Ignored by every rule.")

    @model_validator(mode="after")
    def _integrity(self) -> CallTrace:
        seqs = [t.seq for t in self.turns] + [d.seq for d in self.defects] + [e.seq for e in self.lifecycle]
        for call in self.tool_calls:
            seqs.append(call.call_seq)
            if call.result_seq is not None:
                seqs.append(call.result_seq)
        if len(seqs) != len(set(seqs)):
            raise ValueError("seq values must be unique across turns, tool events, defects and lifecycle")
        for ids in ([t.id for t in self.turns], [c.id for c in self.tool_calls]):
            if len(ids) != len(set(ids)):
                raise ValueError("turn ids and tool call ids must be unique")
        return self


def safe_validation_message(exc: ValidationError, model: type[BaseModel] = CallTrace) -> str:
    """Describe a validation failure without echoing any input value or input-controlled key."""
    known: set[str] = set()
    pending: list[Any] = [model.model_json_schema()]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            known.update(node.get("properties", {}))
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    parts = []
    for err in exc.errors(include_input=False, include_url=False, include_context=False)[:5]:
        loc = ".".join(str(p) if isinstance(p, int) or p in known else "<unexpected>" for p in err["loc"])
        detail = err["msg"] if err["type"] == "value_error" else err["type"]
        parts.append(f"{loc or '<root>'}: {detail}")
    return "; ".join(parts)


def parse_trace(raw: Any) -> CallTrace:
    if not isinstance(raw, dict):
        raise InputError("a CallTrace must be a JSON object")
    version = raw.get("schema_version")
    if version != SCHEMA_VERSION:
        shown = version if isinstance(version, str) and version.replace(".", "").isdigit() else "missing"
        raise InputError(f"unsupported CallTrace schema_version ({shown}); expected {SCHEMA_VERSION}")
    try:
        return CallTrace.model_validate(raw)
    except ValidationError as exc:
        raise InputError(f"invalid CallTrace: {safe_validation_message(exc)}") from None
