"""PHI detection by known value, identifier shape, vocabulary and payload key."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from voice_trust.config import Config
from voice_trust.engine.payload import as_text, key_words
from voice_trust.facts.text import Doc, doc_of
from voice_trust.model.trace import CallTrace

_ID = r"([A-Za-z]{0,5}[-\s]?\d[\dA-Za-z\-]{3,})"
_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    (
        "ssn",
        re.compile(
            r"\b(?:ssn|social(?: security)?(?: number)?)\b\W*(?:is|number|#|:)?\W*(\d{3}[-\s]?\d{2}[-\s]?\d{4})(?!\d)",
            re.I,
        ),
    ),
    ("email", re.compile(r"[\w.+\-]{1,64}@[\w\-]{1,64}(?:\.[\w\-]{1,24}){1,4}")),
    (
        "phone",
        re.compile(r"(?<![\w-])(?:\+?1[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}(?![\w-])"),
    ),
    ("mrn", re.compile(r"\b(?:MRN|medical record(?: number)?)\b\W*(?:is|number|#|:)?\W*" + _ID, re.I)),
    (
        "member_id",
        re.compile(r"\b(?:member|subscriber|policy)\s*(?:id|number|#)\b\W*(?:is|:)?\W*" + _ID, re.I),
    ),
    ("claim", re.compile(r"\bclaim\s*(?:id|number|#)\b\W*(?:is|:)?\W*" + _ID, re.I)),
    ("rx_number", re.compile(r"\b(?:rx|prescription)\s*(?:id|number|#)\b\W*(?:is|:)?\W*" + _ID, re.I)),
)
_BIRTH = re.compile(r"\b(?:born|birth|birthday|dob)\b", re.I)


@dataclass(frozen=True, slots=True)
class Known:
    """A reference value. `patient` is an index into the trace's patient list, never an identifier."""

    type: str
    value: str
    patient: int | None


@dataclass(frozen=True, slots=True)
class Hit:
    type: str
    start: int
    end: int
    patient: int | None
    value: str
    origin: str  # known | shape | lexicon


def known_values(trace: CallTrace) -> tuple[Known, ...]:
    out: list[Known] = []
    for n, p in enumerate(trace.context.patients if trace.context else []):
        singles = {"name": p.name, "dob": p.dob, "mrn": p.mrn, "member_id": p.member_id, "phone": p.phone}
        out += [Known(t, v, n) for t, v in singles.items() if v]
        out += [Known("claim", v, n) for v in p.claim_ids]
        out += [Known("rx_number", v, n) for v in p.rx_numbers]
        out += [Known("condition", v, n) for v in p.conditions]
        out += [Known("medication", v, n) for v in p.medications]
    return tuple(out)


def _spelled(doc: Doc, name: str) -> list[tuple[int, int]]:
    """'S, M, I, T, H' spells a surname."""
    wanted = {t.norm for t in doc_of(name).toks if len(t.norm) >= 4}
    out, start = [], 0
    toks = doc.toks
    while start < len(toks):
        end = start
        while end < len(toks) and len(toks[end].norm) == 1 and toks[end].norm.isalpha():
            end += 1
        run = "".join(t.norm for t in toks[start:end])
        for word in sorted(wanted):
            if (at := run.find(word)) >= 0:
                out.append((start + at, start + at + len(word)))
        start = end + 1
    return out


def match_known(doc: Doc, known: Known, loose_names: bool = False) -> list[tuple[int, int]]:
    """Token spans in `doc` that express a known value."""
    if known.type == "dob":
        return doc.find_date(known.value)
    if known.type in {"name", "condition", "medication"}:
        spans = doc.find_words(known.value)
        if known.type == "name":
            spans += _spelled(doc, known.value)
            parts = [t.norm for t in doc_of(known.value).toks]
            wanted = set(parts) if loose_names else {parts[-1]} if len(parts) > 1 else set()
            spans += [
                (i, i + 1)
                for i, t in enumerate(doc.toks)
                if t.norm in wanted and len(t.norm) >= (2 if loose_names else 4)
            ]
        elif known.type == "medication":
            # "Drugname 20 mg" in the record is still "Drugname" when spoken.
            head = doc_of(known.value).toks[0].norm
            if len(head) >= 5:
                spans += [(i, i + 1) for i, t in enumerate(doc.toks) if t.norm == head]
        return spans
    return doc.find_compact(known.value)


def detect(cfg: Config, text: str, known: tuple[Known, ...], loose_names: bool = False) -> list[Hit]:
    """Every identifier or record value in a text, deduplicated by span and type."""
    doc = doc_of(text)
    hits: dict[tuple[str, int, int], Hit] = {}

    def add(kind: str, start: int, end: int, patient: int | None, value: str, origin: str) -> None:
        for (k, s, e), old in hits.items():
            if k == kind and s <= start and end <= e and old.origin == "known":
                return
        hits.setdefault((kind, start, end), Hit(kind, start, end, patient, value, origin))

    if doc.toks:
        for item in known:
            for i, j in match_known(doc, item, loose_names):
                add(item.type, *doc.span(i, j), item.patient, item.value, "known")
        if _BIRTH.search(text):
            for d in doc.dates:
                add("dob", *doc.span(d.i, d.j), None, d.iso or f"{d.month}-{d.day}", "shape")
        for cap in cfg.lex("condition").find(doc):
            add("condition", *doc.span(cap.i, cap.j), None, cap.concept, "lexicon")
    for kind, regex in _SHAPES:
        for m in regex.finditer(text):
            g = 1 if regex.groups else 0
            add(kind, m.start(g), m.end(g), None, m.group(g), "shape")
    return sorted(hits.values(), key=lambda h: (h.start, h.end, h.type))


def key_type(cfg: Config, key: str) -> str | None:
    """PHI type implied by a payload field name, if any."""
    if not key:
        return None
    doc = doc_of(key_words(key))
    caps = cfg.lex("phi_key").find(doc)
    if not caps:
        return None
    concept = max(caps, key=lambda c: (c.j - c.i, c.j)).concept
    return None if concept == "ignore" else concept


# What a narrative is expected to contain. Permission for free text covers these and nothing else.
_NARRATIVE = frozenset({"symptom", "condition", "medication", "result"})


@dataclass(frozen=True, slots=True)
class Carried:
    """One occurrence of PHI inside a payload value. `value` is normalized and never leaves memory."""

    type: str
    start: int
    value: str


def normalized(text: str) -> str:
    """Compare identifiers without their punctuation, and dates without their format."""
    dates = [d.iso for d in doc_of(text).dates if d.iso]
    return "".join(c for c in (dates[0] if len(dates) == 1 else text).casefold() if c.isalnum())


def classify_leaf(cfg: Config, key: str, value: Any, known: tuple[Known, ...]) -> list[Carried]:
    """Every occurrence of PHI in one payload value, from its field name and from its content."""
    text = as_text(value)
    if not text.strip():
        return []
    by_key = key_type(cfg, key)
    placeholder = {" ".join(t.norm for t in doc_of(term).toks) for term in cfg.lex("placeholder").terms}
    if by_key != "free_text" and " ".join(t.norm for t in doc_of(text).toks) in placeholder:
        return []
    covered = {"free_text": _NARRATIVE, "symptom": {"condition"}}.get(by_key or "", frozenset())
    out: list[Carried] = []
    ends: dict[str, int] = {}
    for h in detect(cfg, text, known):
        if h.type in covered or h.start < ends.get(h.type, 0):
            continue
        ends[h.type] = h.end
        out.append(Carried(h.type, h.start, normalized(text[h.start : h.end])))
    if by_key and by_key not in ends:
        out.append(Carried(by_key, 0, normalized(text)))
    return out
