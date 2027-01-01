"""Offline JSON Schema validation: one pinned dialect, format checks on, no remote references."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from voice_trust.errors import ConfigError

DIALECT = "https://json-schema.org/draft/2020-12/schema"
MAX_SCHEMA_CHARS = 100_000
MAX_INSTANCE_CHARS = 200_000


@lru_cache(maxsize=256)
def _validator(schema_json: str) -> Any:
    from jsonschema import Draft202012Validator, FormatChecker
    from referencing import Registry

    # An explicit empty registry disables jsonschema's legacy remote $ref retrieval.
    return Draft202012Validator(json.loads(schema_json), registry=Registry(), format_checker=FormatChecker())


def check_schema(schema: dict[str, Any]) -> None:
    """Reject schemas that are invalid, use another dialect, or point outside themselves."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError

    text = json.dumps(schema, sort_keys=True)
    if len(text) > MAX_SCHEMA_CHARS:
        raise ConfigError("tool schema is too large")
    if schema.get("$schema", DIALECT) != DIALECT:
        raise ConfigError("tool schemas must use JSON Schema draft 2020-12")
    stack: list[Any] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key in ("$ref", "$dynamicRef"):
                if isinstance(node.get(key), str) and not node[key].startswith("#"):
                    raise ConfigError("tool schemas may not contain external references")
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ConfigError(f"invalid tool schema: {exc.message}") from None


def violations(schema: dict[str, Any], instance: Any) -> list[str]:
    """Sorted `keyword at /pointer` strings. Values are never included."""
    if len(json.dumps(instance)) > MAX_INSTANCE_CHARS:
        return ["payload too large to validate"]
    declared = set(json.dumps(schema).replace('"', " ").split())
    out = set()
    for error in _validator(json.dumps(schema, sort_keys=True)).iter_errors(instance):
        path = "/".join(str(p) if isinstance(p, int) or p in declared else "<undeclared>" for p in error.path)
        out.add(f"{error.validator} at /{path}")
    return sorted(out)
