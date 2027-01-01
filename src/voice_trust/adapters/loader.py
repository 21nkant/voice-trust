"""Reads files or run directories, picks an adapter and returns validated traces."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from voice_trust import canonical
from voice_trust.adapters.base import Adapter, items
from voice_trust.adapters.vendors import VENDORS
from voice_trust.errors import InputError
from voice_trust.model.trace import CallTrace, parse_trace


def _native_detect(raw: Any) -> bool:
    first = raw[0] if isinstance(raw, list) and raw else raw
    return isinstance(first, dict) and "schema_version" in first and "turns" in first


NATIVE = Adapter("native", "1.0", "stable", _native_detect, lambda raw: [parse_trace(x) for x in items(raw)])
BUILTIN = {a.name: a for a in (NATIVE, *VENDORS)}


def pick(name: str | None, raw: Any) -> Adapter:
    if name in BUILTIN:
        return BUILTIN[name]
    if name:
        # Third-party adapters execute Python, so they load only when named.
        for point in entry_points(group="voice_trust.adapters"):
            if point.name == name:
                adapter = point.load()
                if not isinstance(adapter, Adapter):
                    raise InputError("the adapter entry point does not provide an Adapter")
                return adapter
        raise InputError(f"unknown adapter; built-in adapters are {', '.join(BUILTIN)}")
    matches = [a for a in BUILTIN.values() if a.detect(raw)]
    if len(matches) != 1:
        raise InputError("cannot tell which format this is; pass --adapter")
    return matches[0]


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        bundle = path / "traces.jsonl"
        found = (
            [bundle]
            if bundle.is_file()
            else sorted((p for p in path.iterdir() if p.suffix in {".json", ".jsonl"}), key=lambda p: p.name)
        )
        if not found:
            raise InputError("the input directory has no .json or .jsonl files")
        return found
    return [path]


def load(paths: Sequence[str], adapter: str | None = None) -> tuple[list[CallTrace], list[dict[str, Any]]]:
    """Returns traces plus path-free provenance (index, content hash, adapter, call count)."""
    traces: list[CallTrace] = []
    inputs: list[dict[str, Any]] = []
    for given in paths:
        for file in _files(Path(given)):
            text = canonical.read_text(file)
            if file.suffix == ".jsonl":
                raw: Any = [canonical.loads(line) for line in text.split("\n") if line.strip()]
            else:
                raw = canonical.loads(text)
            if raw == [] or raw == {}:
                raise InputError("an input file contains no calls")
            chosen = pick(adapter, raw)
            found = chosen.convert(raw)
            traces += found
            inputs.append(
                {
                    "index": len(inputs),
                    "adapter": chosen.name,
                    "adapter_status": chosen.status,
                    "calls": len(found),
                    "sha256": hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest(),
                }
            )
    if not traces:
        raise InputError("no calls to evaluate")
    return traces, inputs


def dump_jsonl(traces: Sequence[CallTrace]) -> str:
    return "".join(canonical.dumps(t.model_dump(mode="json")) + "\n" for t in traces)
