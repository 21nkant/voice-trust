"""JSON Pointer access, payload traversal and business-success evaluation."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from voice_trust import canonical
from voice_trust.config import ToolSpec
from voice_trust.errors import InputError
from voice_trust.model.trace import ToolCall

# One step into a payload. An int is a real array index; a str is an object key, even if it is all digits.
Path = tuple[str | int, ...]
KEY = "<key>"  # the leaf is itself an object key

MISSING = object()
MAX_LEAVES = 5000
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _decode(value: Any) -> Any:
    """Vendors often deliver a JSON document inside a string."""
    if isinstance(value, str) and value[:1] in "{[" and len(value) < 1_000_000:
        try:
            decoded = json.loads(value)
            canonical.depth(decoded)  # text that nests deeper than any real payload stays text
            return decoded
        except (ValueError, RecursionError, InputError):
            return value
    return value


def pointer(value: Any, path: str) -> Any:
    node = _decode(value)
    if path in {"", "/"}:
        return node
    for raw in path[1:].split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and key in node:
            node = _decode(node[key])
        elif isinstance(node, list) and key.isdigit() and int(key) < len(node):
            node = _decode(node[int(key)])
        else:
            return MISSING
    return node


def scoped(call: ToolCall, ref: str) -> Any:
    """Resolve an `args:/x` or `response:/x` mapping."""
    side, _, path = ref.partition(":")
    source = call.arguments if side == "args" else call.response
    return MISSING if source is None else pointer(source, path)


def typed_path(call: ToolCall, ref: str) -> Path:
    """The steps an `args:/x/0` mapping takes through this payload, with array indexes told from keys."""
    side, _, text = ref.partition(":")
    node = _decode(call.arguments if side == "args" else call.response)
    out: list[str | int] = []
    for raw in text[1:].split("/") if len(text) > 1 else ():
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list) and key.isdigit():
            out.append(int(key))
            node = _decode(node[int(key)]) if int(key) < len(node) else None
        else:
            out.append(key)
            node = _decode(node.get(key)) if isinstance(node, dict) else None
    return tuple(out)


def field_values(call: ToolCall, spec: ToolSpec, name: str) -> list[tuple[str, Any]]:
    """(pointer, value) for each mapped location that is present and non-empty."""
    refs = spec.fields.get(name, [])
    out = []
    for ref in [refs] if isinstance(refs, str) else refs:
        value = scoped(call, ref)
        if value is not MISSING and value is not None and value != "" and value != [] and value != {}:
            out.append((ref, value))
    return out


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list):
        return "; ".join(as_text(v) for v in value)
    if isinstance(value, dict):
        return "; ".join(as_text(value[k]) for k in sorted(value))
    return ""


def key_words(key: str) -> str:
    return _CAMEL.sub(" ", key).replace("_", " ").replace("-", " ").replace(".", " ")


def render_path(path: Path) -> str:
    """RFC 6901 text for a typed path. The types are lost, so mask before rendering, never after."""
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in path)


def leaves(value: Any) -> Iterator[tuple[Path, str, Any]]:
    """(typed path, nearest key, scalar) for every leaf, decoding JSON embedded in strings.

    Object keys that are not plain identifiers are also yielded as values: PHI can hide in keys.
    """
    stack: list[tuple[Any, Path, str]] = [(value, (), "")]
    count = 0
    while stack:
        if count > MAX_LEAVES:
            raise InputError(f"a tool payload has more than {MAX_LEAVES} values")
        node, where, name = stack.pop()
        node = _decode(node)
        if isinstance(node, dict):
            for child in sorted(node, reverse=True):
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-]{0,48}", child) or re.search(r"\d{4}", child):
                    count += 1
                    yield (*where, KEY), "", child
                stack.append((node[child], (*where, child), child))
        elif isinstance(node, list):
            stack.extend((v, (*where, n), name) for n, v in reversed(list(enumerate(node))))
        elif node is not None and not isinstance(node, bool) and node != "":
            count += 1
            yield where, name, node


def succeeded(call: ToolCall, spec: ToolSpec) -> bool | None:
    """True only if transport and every business predicate succeeded; None if evidence is missing."""
    if call.status in {"error", "timeout"}:
        return False
    if call.status == "pending":
        return False
    if not call.response_observed or call.result_seq is None:
        return None
    for rule in spec.success:
        value = pointer(call.response, rule.pointer)
        if value is MISSING:
            return False
        if rule.equals is not None and (value != rule.equals or type(value) is not type(rule.equals)):
            return False
        if rule.one_of is not None and value not in rule.one_of:
            return False
        if rule.not_empty is not None and bool(value) != rule.not_empty:
            return False
    if call.status == "unknown" and not spec.success:
        return None
    return True
