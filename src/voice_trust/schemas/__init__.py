"""Exported JSON Schemas. Regenerate with `python -m voice_trust.schemas` after changing a model."""

from __future__ import annotations

from pathlib import Path

from voice_trust import canonical


def generate() -> dict[str, str]:
    """File name to canonical JSON text, for every public document format."""
    from voice_trust.config import UserConfig
    from voice_trust.model.report import AuditReport, DiffReport
    from voice_trust.model.trace import CallTrace
    from voice_trust.model.triage import TriagedAuditReport, TriagedDiffReport

    models = {
        "call-trace-1.0": CallTrace,
        "audit-report-1.0": AuditReport,
        "diff-report-1.0": DiffReport,
        "audit-report-1.1": TriagedAuditReport,
        "diff-report-1.1": TriagedDiffReport,
        "policy-1": UserConfig,
    }
    out = {}
    for name, model in models.items():
        schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": f"urn:voice-trust:{name}"}
        out[f"{name}.schema.json"] = canonical.pretty(schema | model.model_json_schema())
    return out


def write(directory: Path) -> None:
    for name, text in generate().items():
        canonical.write_atomic(directory / name, text)
