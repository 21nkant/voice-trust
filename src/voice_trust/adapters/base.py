"""Adapter contract: pure mapping plus honest evidence claims. Adapters never judge compliance."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from voice_trust import canonical
from voice_trust.errors import InputError
from voice_trust.model.trace import CallTrace, parse_trace

NOT_JSON = object()


@dataclass(frozen=True)
class Adapter:
    name: str
    version: str
    status: str  # stable | experimental
    detect: Callable[[Any], bool]
    convert: Callable[[Any], list[CallTrace]]


@dataclass
class Builder:
    """Accumulates one call and pairs tool results without inventing invocations."""

    source: str
    version: str
    call_id: str
    seq: int = 0
    turns: list[dict[str, Any]] = field(default_factory=list)
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    defects: list[dict[str, Any]] = field(default_factory=list)
    lifecycle: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def next(self) -> int:
        self.seq += 1
        return self.seq

    def turn(self, role: str, text: str, **extra: Any) -> dict[str, Any]:
        item = {"id": f"t{len(self.turns) + 1}", "seq": self.next(), "role": role, "text": text}
        item |= {k: v for k, v in extra.items() if v is not None}
        self.turns.append(item)
        return item

    def spoken(self, role: str, versions: list[str], finished: bool = True, **extra: Any) -> dict[str, Any]:
        """A turn from successive transcripts of the same audio. The last one stands and earlier wording is kept.

        A transcript that only grew is not a revision. One that changed words is, and it marks the call:
        the caller may have said either.
        """
        text = versions[-1] if versions else ""
        final = plain_words(text)
        changed = [v for v in versions[:-1] if final[: len(plain_words(v))] != plain_words(v)]
        item = self.turn(role, " ".join(text.split()), **extra)
        if changed:
            item["revisions"] = changed
            self.defect("revised_transcript")
        if not finished:
            self.defect("incomplete_stream")
        elif not final:
            self.defect("missing_transcript")
        return item

    def defect(self, kind: str, call_id: str | None = None) -> None:
        self.defects.append({"seq": self.next(), "kind": kind, "tool_call_id": call_id})

    def invoke(self, call_id: str, name: str, arguments: Any, **extra: Any) -> None:
        if call_id in self.tools:
            self.defect("duplicate_call_id", call_id)
            return
        parsed: dict[str, Any] | None
        bad = False
        if isinstance(arguments, dict):
            parsed = arguments
        elif arguments is None:
            parsed = None
        else:
            value = (
                parse_json(arguments if arguments.strip() else "{}")
                if isinstance(arguments, str)
                else NOT_JSON
            )
            bad = not isinstance(value, dict)
            parsed = None if bad else value
        self.tools[call_id] = {
            "id": call_id,
            "name": name,
            "call_seq": self.next(),
            "arguments": parsed,
            "status": "pending",
            "response_observed": False,
            **{k: v for k, v in extra.items() if v is not None},
        }
        if bad:
            self.defect("malformed_arguments", call_id)

    def result(self, call_id: str, content: Any, status: str, **extra: Any) -> None:
        call = self.tools.get(call_id)
        if call is None:
            self.defect("orphan_result", call_id)
            return
        value = parse_json(content) if isinstance(content, str) else content
        if value is NOT_JSON:
            value = content
        if "result_seq" in call:
            if call.get("response") != value:
                self.defect("conflicting_result", call_id)
            return
        call |= {
            "result_seq": self.next(),
            "response": value,
            "response_observed": content is not None,
            "status": status,
        }
        call |= {k: v for k, v in extra.items() if v is not None}

    def build(self, evidence: dict[str, str]) -> CallTrace:
        return parse_trace(
            {
                "schema_version": "1.0",
                "call_id": self.call_id,
                "metadata": {
                    "source": self.source,
                    "adapter": self.source,
                    "adapter_version": self.version,
                    "timing_mode": "measured",
                    **self.metadata,
                },
                "turns": self.turns,
                "tool_calls": list(self.tools.values()),
                "defects": self.defects,
                "lifecycle": self.lifecycle,
                "evidence": evidence,
            }
        )


def plain_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.casefold().replace("\u2019", "'"))


def parse_json(text: str) -> Any:
    try:
        value = json.loads(text)
        canonical.depth(value)
        return value
    except (ValueError, RecursionError, InputError):
        return NOT_JSON


def as_ms(seconds: Any) -> int | None:
    """Seconds to integer milliseconds; None for missing, negative sentinel or non-numeric values."""
    if isinstance(seconds, bool) or not isinstance(seconds, int | float) or seconds < 0:
        return None
    return round(seconds * 1000)


def need(value: Any, kind: type, what: str) -> Any:
    if not isinstance(value, kind):
        raise InputError(f"{what} is missing or has the wrong type")
    return value


def items(raw: Any) -> list[Any]:
    return raw if isinstance(raw, list) else [raw]
