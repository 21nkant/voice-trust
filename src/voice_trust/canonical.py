"""Strict JSON parsing, canonical serialization, digests and atomic writes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from voice_trust.errors import InputError

MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 64


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise InputError("duplicate JSON object key")
        out[key] = value
    return out


def _no_constant(_: str) -> Any:
    raise InputError("NaN and Infinity are not valid JSON")


def depth(value: Any, limit: int = MAX_DEPTH) -> int:
    """Nesting depth, computed iteratively; raises once `limit` is exceeded."""
    deepest = 0
    stack = [(value, 1)]
    while stack:
        node, level = stack.pop()
        deepest = max(deepest, level)
        if level > limit:
            raise InputError(f"JSON nesting exceeds {limit} levels")
        if isinstance(node, dict):
            stack.extend((v, level + 1) for v in node.values())
        elif isinstance(node, list):
            stack.extend((v, level + 1) for v in node)
    return deepest


def loads(text: str) -> Any:
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except json.JSONDecodeError as exc:
        raise InputError(f"invalid JSON at line {exc.lineno}, column {exc.colno}") from None
    except RecursionError:
        raise InputError("JSON nesting is too deep") from None
    depth(value)
    return value


def one_line(text: str) -> str:
    """Text that cannot move a cursor, start a new line or reorder its neighbours."""
    out = []
    for c in text:
        kind = unicodedata.category(c)
        if kind in {"Cc", "Zl", "Zp", "Cs"}:
            out.append("\ufffd")
        elif kind != "Cf":  # invisible formatting, including bidirectional overrides
            out.append(c)
    return "".join(out)


def read_text(path: Path) -> str:
    try:
        if path.stat().st_size > MAX_INPUT_BYTES:
            raise InputError(f"input exceeds {MAX_INPUT_BYTES} bytes")
        return path.read_bytes().decode("utf-8-sig")
    except OSError as exc:
        raise InputError(f"cannot read input ({type(exc).__name__})") from None
    except UnicodeDecodeError:
        raise InputError("input is not valid UTF-8") from None


def dumps(value: Any) -> str:
    """Compact canonical form, used for digests."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def pretty(value: Any) -> str:
    """Human-readable canonical form, used for files. Always LF, always newline-terminated."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def digest(value: Any) -> str:
    return hashlib.sha256(dumps(value).encode("utf-8", "surrogatepass")).hexdigest()


def write_atomic(path: Path, text: str) -> None:
    """Write UTF-8 with LF endings; a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".voice-trust-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8", "replace"))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
