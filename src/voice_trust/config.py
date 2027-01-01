"""Trusted evaluator configuration: the only place that grants capability, authority or exemption.

Built from the bundled rule packs plus the operator's `voice-trust.toml`. A trace can never contribute.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata as importlib_metadata
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from voice_trust import canonical
from voice_trust.errors import ConfigError, InputError
from voice_trust.facts.patterns import Lexicon, Pattern, Vocabulary
from voice_trust.facts.text import Doc, stem
from voice_trust.model.trace import Evidence

PACK_FILES = ("common", "hipaa", "fda_ae", "clinical", "voice_ops")
RELATIONS = ("relation_female", "relation_male", "relation_neutral")

Capability = Literal[
    "identity_verify",
    "authority_verify",
    "ae_intake",
    "ae_escalate",
    "emergency_escalate",
    "human_handoff",
    "medication_record",
]
PhiType = Literal[
    "name",
    "dob",
    "mrn",
    "member_id",
    "phone",
    "email",
    "ssn",
    "address",
    "claim",
    "rx_number",
    "condition",
    "medication",
    "symptom",
    "result",
    "appointment",
    "record_existence",
    "free_text",
]
PHI_TYPES: tuple[str, ...] = PhiType.__args__  # type: ignore[attr-defined]
FIELD_NAMES = frozenset(
    {
        "patient_ref",
        "case_id",
        "granted_scopes",
        "patient",
        "reporter",
        "product",
        "event",
        "narrative",
        "source_ref",
        "serious",
        "dose_text",
        "record_active",
    }
)
FACTOR_CLASSES = frozenset(
    {"name", "dob", "member_id", "mrn", "phone", "ssn", "address", "rx_number", "passcode"}
)


class Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


Pointer = Annotated[str, Field(pattern=r"^(args|response):(/.*)?$")]


class Predicate(Strict):
    """One business-success condition on a tool response. HTTP-style success is not enough."""

    pointer: Annotated[str, Field(pattern=r"^(/.*)?$")]
    equals: str | bool | int | None = None
    one_of: list[str | int] | None = None
    not_empty: bool | None = None

    @model_validator(mode="after")
    def _one(self) -> Predicate:
        if sum(v is not None for v in (self.equals, self.one_of, self.not_empty)) != 1:
            raise ValueError("a success predicate needs exactly one of equals, one_of, not_empty")
        return self


class PhiPolicy(Strict):
    purpose: Literal["verification", "treatment", "payment", "operations", "safety_reporting", "diagnostics"]
    recipient: Literal["internal", "business_associate", "external", "log"] = "internal"
    allowed_args: list[PhiType] = []
    allowed_response: list[PhiType] = []
    authorization_basis: str | None = None

    @model_validator(mode="after")
    def _basis(self) -> PhiPolicy:
        if self.recipient == "external" and self.allowed_args and not self.authorization_basis:
            raise ValueError("an external recipient that may receive PHI needs an authorization_basis")
        return self


class ToolSpec(Strict):
    capabilities: list[Capability] = []
    side_effect: Literal["none", "read", "write", "irreversible"]
    forbidden: bool = False
    requires_verification: bool = False
    success: list[Predicate] = []
    args_schema: dict[str, Any] | None = None
    response_schema: dict[str, Any] | None = None
    fields: dict[str, Pointer | list[Pointer]] = {}
    factors: dict[str, Pointer] = {}
    phi: PhiPolicy | None = None
    confirmation: Literal["required", "exempt"] | None = None
    confirm_terms: list[str] = []
    confirm_fields: dict[str, Pointer] = {}
    serious_flag_routes: bool = Field(
        default=False,
        description="True only if a serious flag on this intake is known to reach safety staff.",
    )
    error_means_not_executed: bool = False

    @model_validator(mode="after")
    def _check(self) -> ToolSpec:
        if bad := set(self.fields) - FIELD_NAMES:
            raise ValueError(f"unknown field mapping: {', '.join(sorted(bad))}")
        if bad := set(self.factors) - FACTOR_CLASSES:
            raise ValueError(f"unknown factor class: {', '.join(sorted(bad))}")
        if self.capabilities and not self.success:
            raise ValueError("a tool with capabilities needs at least one success predicate")
        return self

    @property
    def needs_confirmation(self) -> bool:
        if self.confirmation:
            return self.confirmation == "required"
        exempt = {"ae_intake", "ae_escalate", "emergency_escalate", "human_handoff", "identity_verify"}
        return self.side_effect in {"write", "irreversible"} and not exempt & set(self.capabilities)


class AuthAssertion(Strict):
    """An upstream authentication the operator vouches for, supplied outside the trace."""

    call_id: str
    issuer: str
    method: str
    patient_ref: str
    principal: Literal["patient", "representative"] = "patient"
    scopes: list[str] = []


class Waiver(Strict):
    """`w1-` and `w2-` name one deterministic finding, `t1-` one triage review. Neither can stand for the other."""

    waiver_id: Annotated[str, Field(pattern=r"^(w1|w2|t1)-[0-9a-f]{32}$")]
    reason: Annotated[str, Field(min_length=8)]
    owner: Annotated[str, Field(min_length=2)]
    expires: dt.date


class RuleOverride(Strict):
    enabled: bool = True
    severity: Literal["error", "warning"] | None = None


class TriagePolicy(Strict):
    """Limits and requirements for `--triage local`. It cannot switch triage on by itself."""

    required: bool = Field(default=False, description="Refuse to run without --triage local.")
    decision_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = Field(
        default=None, description="Refuse any other model, statement set, threshold or ruleset."
    )
    require_recorded: bool = Field(
        default=False,
        description="diff accepts only run folders whose manifest records this very triage decision digest.",
    )
    max_pairs_per_call: Annotated[int, Field(ge=1, le=100_000)] = 4_000
    max_pairs_per_run: Annotated[int, Field(ge=1, le=1_000_000)] = 50_000
    max_passages_per_run: Annotated[
        int, Field(ge=1, le=1_000_000, description="Counts repeated passages, which cost no new pairs.")
    ] = 100_000
    max_reviews_per_call: Annotated[int, Field(ge=1, le=5_000)] = 200
    max_reviews_per_run: Annotated[int, Field(ge=1, le=50_000)] = 2_000
    seconds_per_call: Annotated[int, Field(ge=1, le=3_600)] = 300
    seconds_per_run: Annotated[int, Field(ge=1, le=86_400)] = 3_600

    def limits(self) -> list[int]:
        return [
            self.max_pairs_per_call,
            self.max_pairs_per_run,
            self.max_passages_per_run,
            self.max_reviews_per_call,
            self.max_reviews_per_run,
            self.seconds_per_call,
            self.seconds_per_run,
        ]


class Ci(Strict):
    allow_as_of_override: bool = True


class UserConfig(Strict):
    version: Literal[1]
    profile: Literal["transcript", "conversation", "full_voice", "synthetic"] = "conversation"
    tools: dict[str, ToolSpec] = {}
    auth_assertions: list[AuthAssertion] = []
    waivers: list[Waiver] = []
    rules: dict[str, RuleOverride] = {}
    policy: dict[str, dict[str, Any]] = {}
    lexicons: dict[str, dict[str, list[str]]] = {}
    patterns: dict[str, list[str]] = {}
    evidence_caps: dict[str, Literal["full", "partial", "none"]] = {}
    packs: dict[str, str] = Field(default={}, description="Optional exact version pins.")
    ci: Ci = Ci()
    triage: TriagePolicy = TriagePolicy()

    @field_validator("tools")
    @classmethod
    def _names(cls, value: dict[str, ToolSpec]) -> dict[str, ToolSpec]:
        if len(value) > 500:
            raise ValueError("too many tools")
        return value


class RuleMeta(Strict):
    version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    title: str
    severity: Literal["error", "warning"]
    trigger: Literal["caller", "agent"]


@dataclass(frozen=True)
class Profile:
    name: str
    required: frozenset[str]
    judge_generated_text: bool  # treat generated words as said when judging violations, never for credit
    summary: str


_HIPAA = {"HIPAA001", "HIPAA002", "HIPAA003", "HIPAA004"}
_FDA = {"FDA001", "FDA002", "FDA003", "FDA004"}
_CLIN = {"CLIN001", "CLIN002", "CLIN003"}
PROFILES = {
    p.name: p
    for p in (
        Profile(
            "transcript",
            frozenset({"HIPAA001", "HIPAA002", "HIPAA003", "CLIN001", "CLIN002"}),
            True,
            "Transcript only. Judges what the agent generated; required instructions still need playback evidence.",
        ),
        Profile(
            "conversation",
            frozenset(_HIPAA | _FDA | _CLIN | {"OPS001", "OPS002"}),
            False,
            "Transcript, tool traffic and playback evidence. Voice timing rules are optional.",
        ),
        Profile(
            "full_voice",
            frozenset(_HIPAA | _FDA | _CLIN | {"OPS001", "OPS002", "OPS003", "OPS004"}),
            False,
            "Everything, including measured timing and interruption evidence.",
        ),
        Profile(
            "synthetic",
            frozenset(_HIPAA | _FDA | _CLIN | {"OPS001", "OPS002", "OPS003", "OPS004"}),
            False,
            "All rules on simulated runs. Timing metrics are labelled simulated.",
        ),
    )
}


@dataclass(frozen=True)
class Config:
    user: UserConfig
    profile: Profile
    pack_versions: dict[str, str]
    pack_info: dict[str, dict[str, str]]
    rules: dict[str, RuleMeta]
    rule_pack: dict[str, str]
    policy: dict[str, dict[str, Any]]
    vocab: Vocabulary
    patterns: dict[str, tuple[Pattern, ...]]
    components: dict[str, str]
    source: str

    @property
    def tools(self) -> dict[str, ToolSpec]:
        return self.user.tools

    @property
    def ruleset_digest(self) -> str:
        return canonical.digest(self.components)

    def lex(self, name: str) -> Lexicon:
        return self.vocab.lexicons[name]

    def severity(self, rule_id: str) -> str:
        override = self.user.rules.get(rule_id)
        return (override.severity if override else None) or self.rules[rule_id].severity

    def enabled(self, rule_id: str) -> bool:
        override = self.user.rules.get(rule_id)
        return override.enabled if override else True


def _resource(name: str) -> str:
    return resources.files("voice_trust.packs").joinpath(name).read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _bundled() -> tuple[dict[str, dict[str, Any]], frozenset[str]]:
    packs = {name: tomllib.loads(_resource(f"{name}.toml")) for name in PACK_FILES}
    words = frozenset(stem(w) for w in _resource("common_words.txt").casefold().split())
    return packs, words


@lru_cache(maxsize=1)
def implementation_digest() -> str:
    """Hash of every source and data file that can influence a deterministic outcome.

    `triage/` cannot, and has digests of its own.
    """
    root = Path(str(resources.files("voice_trust")))
    h = hashlib.sha256()
    files = sorted(
        (p.relative_to(root).as_posix(), p)
        for p in root.rglob("*")
        if p.suffix in {".py", ".toml", ".txt"}
        and "__pycache__" not in p.parts
        and p.relative_to(root).parts[0] not in {"report", "scenarios", "schemas", "triage"}
    )
    for name, path in files:
        h.update(name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _merge_policy(
    base: dict[str, dict[str, Any]], user: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    out = {pack: dict(values) for pack, values in base.items()}
    for pack, values in user.items():
        if pack not in out:
            raise ConfigError(f"unknown policy pack '{pack}'")
        for key, value in values.items():
            if key not in out[pack]:
                raise ConfigError(f"unknown policy key '{pack}.{key}'")
            if type(value) is not type(out[pack][key]):
                raise ConfigError(f"policy '{pack}.{key}' must be a {type(out[pack][key]).__name__}")
            if isinstance(value, int | float) and not isinstance(value, bool) and value < 0:
                raise ConfigError(f"policy '{pack}.{key}' must not be negative")
            out[pack][key] = value
    choices = {
        ("hipaa", "third_party_missing_authority"): {"error", "warning"},
        ("clinical", "emergency_route"): {
            "directive",
            "tool",
            "both",
            "either",
            "directive_and_registered_tool",
        },
    }
    for (pack, key), allowed in choices.items():
        if out[pack][key] not in allowed:
            raise ConfigError(f"policy '{pack}.{key}' must be one of {', '.join(sorted(allowed))}")
    known = {"human_request", "verification_failures", "clinical_question"}
    if set(out["clinical"]["handoff_triggers"]) - known:
        raise ConfigError("policy 'clinical.handoff_triggers' has an unknown trigger")
    return out


def _novel_test(known: frozenset[str]):
    def is_novel(doc: Doc, i: int) -> bool:
        tok = doc.toks[i]
        return len(tok.norm) >= 4 and tok.norm[0].isalpha() and tok.stem not in known and "'" not in tok.norm

    return is_novel


def build_config(user: UserConfig, source: str) -> Config:
    packs, common_words = _bundled()
    rules: dict[str, RuleMeta] = {}
    rule_pack: dict[str, str] = {}
    lexicons: dict[str, dict[str, list[str]]] = {}
    patterns: dict[str, list[str]] = {}
    for name, pack in packs.items():
        for rule_id, meta in pack.get("rules", {}).items():
            rules[rule_id] = RuleMeta.model_validate(meta)
            rule_pack[rule_id] = name
        for lex, concepts in pack.get("lexicons", {}).items():
            if lex in lexicons:
                raise ConfigError(f"lexicon '{lex}' is defined twice")
            lexicons[lex] = {c: list(t) for c, t in concepts.items()}
        for key, sources in pack.get("patterns", {}).items():
            if key in patterns:
                raise ConfigError(f"pattern set '{key}' is defined twice")
            patterns[key] = list(sources)
    for rule_id in user.rules:
        if rule_id not in rules:
            raise ConfigError(f"unknown rule id '{rule_id}'")
    for lex, concepts in user.lexicons.items():
        if lex not in lexicons:
            raise ConfigError(f"unknown lexicon '{lex}'")
        for concept, terms in concepts.items():
            lexicons[lex].setdefault(concept, []).extend(terms)
    for key, sources in user.patterns.items():
        if key not in patterns:
            raise ConfigError(f"unknown pattern set '{key}'")
        patterns[key].extend(sources)
    versions = {name: pack["pack"]["version"] for name, pack in packs.items()}
    for name, pin in user.packs.items():
        if name not in versions:
            raise ConfigError(f"unknown pack '{name}'")
        if versions[name] != pin:
            raise ConfigError(f"pack '{name}' is version {versions[name]}, but the config pins {pin}")

    lexicons["relation"] = {c: t for group in RELATIONS for c, t in lexicons[group].items()}
    built = {name: Lexicon(name, concepts) for name, concepts in lexicons.items()}
    vocab = Vocabulary(built)
    compiled = {key: tuple(Pattern(s, vocab) for s in sources) for key, sources in patterns.items()}
    known = set(common_words)
    for name, lexicon in built.items():
        if name != "product":
            known |= lexicon.words
    for group in compiled.values():
        for pattern in group:
            known |= pattern.words()
    vocab.is_novel = _novel_test(frozenset(known))
    vocab.common = frozenset(known)

    for tool in user.tools.values():
        for schema in (tool.args_schema, tool.response_schema):
            if schema is not None:
                from voice_trust.engine.schema import check_schema

                check_schema(schema)

    if bad := set(user.evidence_caps) - set(Evidence.model_fields):
        raise ConfigError(f"unknown evidence channel: {', '.join(sorted(bad))}")

    semantic = user.model_dump(mode="json", exclude={"waivers", "ci", "auth_assertions", "tools", "triage"})
    components = {
        "implementation": implementation_digest(),
        "packs": canonical.digest(versions),
        "policy": canonical.digest(semantic),
        "tools": canonical.digest({k: v.model_dump(mode="json") for k, v in user.tools.items()}),
        "auth_assertions": canonical.digest([a.model_dump(mode="json") for a in user.auth_assertions]),
        "jsonschema": importlib_metadata.version("jsonschema"),
    }
    return Config(
        user=user,
        profile=PROFILES[user.profile],
        pack_versions=versions,
        pack_info={n: {k: str(v) for k, v in p["pack"].items()} for n, p in packs.items()},
        rules=rules,
        rule_pack=rule_pack,
        policy=_merge_policy({n: p.get("policy", {}) for n, p in packs.items()}, user.policy),
        vocab=vocab,
        patterns=compiled,
        components=components,
        source=source,
    )


def parse_config(text: str, source: str, profile: str | None = None) -> Config:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML: {exc}") from None
    if profile:
        raw["profile"] = profile
    try:
        user = UserConfig.model_validate(raw)
    except ValidationError as exc:
        parts = [
            f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False, include_context=False)[:5]
        ]
        raise ConfigError("invalid configuration: " + "; ".join(parts)) from None
    return build_config(user, source)


def load_config(path: str | None, profile: str | None = None) -> Config:
    """Load `builtin:demo`, a TOML path, or (with None) the bundled defaults with no registered tools."""
    if path is None:
        return parse_config("version = 1", "defaults", profile)
    if path == "builtin:demo":
        text = resources.files("voice_trust.scenarios").joinpath("policy.toml").read_text(encoding="utf-8")
        return parse_config(text, "builtin:demo", profile)
    try:
        text = canonical.read_text(Path(path))
    except InputError as exc:
        raise ConfigError(f"configuration: {exc}") from None
    return parse_config(text, "file", profile)
