"""Is a mentioned finding asserted, denied, hypothetical, past, chronic or getting worse?

A bounded-window approach in the spirit of NegEx/ConText, driven by the lexicons in `common.toml`.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

from voice_trust.config import Config
from voice_trust.facts.text import Doc


@dataclass(frozen=True, slots=True)
class Assertion:
    negated: bool = False
    hypothetical: bool = False
    historical: bool = False
    chronic: bool = False
    worsening: bool = False
    past_episode: bool = False
    current: bool = False
    causal: bool = False
    improving: bool = False
    figurative: bool = False


def _starts(cfg: Config, lexicon: str, doc: Doc, low: int, high: int) -> list[tuple[int, int]]:
    lex = cfg.lex(lexicon)
    if lex not in doc.scans:
        doc.scans[lex] = [(i, hits[0][0]) for i in range(len(doc)) if (hits := lex.at(doc, i))]
    hits = doc.scans[lex]
    return [h for h in hits[bisect_left(hits, (low, 0)) : bisect_left(hits, (high, 0))] if h[1] <= high]


def _spans(cfg: Config, key: str, doc: Doc) -> list[tuple[int, int]]:
    patterns = cfg.patterns[key]
    if patterns not in doc.scans:
        doc.scans[patterns] = [(m.i, m.j) for p in patterns for m in p.find(doc)]
    return doc.scans[patterns]


def _interjection(doc: Doc, i: int) -> bool:
    """The 'no' in 'No, I need a nurse' or 'no no no I want a person' answers something else."""
    if doc.toks[i].norm != "no" or i + 1 >= len(doc):
        return False
    after = doc.toks[i + 1]
    return after.clause != doc.toks[i].clause or after.norm in {
        "no",
        "i",
        "it",
        "she",
        "he",
        "they",
        "we",
        "you",
    }


def negated(cfg: Config, doc: Doc, i: int, window: int | None = None) -> bool:
    """True if a negation governs token i."""
    size = window or cfg.policy["common"]["negation_window"]
    low = max(doc.sentence_start(i), i - size)
    pseudo = _starts(cfg, "pseudo_negation", doc, low, min(len(doc), i + 3))
    breaks = _starts(cfg, "scope_break", doc, low, i)
    for a, b in _starts(cfg, "negation", doc, low, i):
        if any(p <= a and b <= q for p, q in pseudo):
            continue
        if any(b <= x for x, _ in breaks) or _interjection(doc, a):
            continue
        return True
    return False


_GENERAL_OPENERS = frozenset({"can", "could", "does", "do", "may", "might", "is", "are"})
_ABSTRACT_OPENERS = frozenset({"would", "will", "what", "which", "should"})
_EXPERIENCE = frozenset(
    {"this", "these", "my", "giving", "gave", "have", "having", "had", "been", "got", "that", "everything"}
)


def _abstract_question(doc: Doc, i: int, low: int, high: int) -> bool:
    """'Can it cause dizziness?' asks in general. 'Could it be giving me this rash?' reports something."""
    if not doc.is_question(i):
        return False
    opener = doc.toks[low].norm
    if opener in _ABSTRACT_OPENERS:
        return True
    return opener in _GENERAL_OPENERS and not any(doc.toks[n].norm in _EXPERIENCE for n in range(low, high))


def _denied_after(cfg: Config, doc: Doc, j: int, high: int) -> bool:
    """'The nurse asked if I hear voices, and I do not.' The denial comes after the finding."""
    return any(
        b == high or doc.toks[b].clause != doc.toks[b - 1].clause
        for _, b in _starts(cfg, "denied_after", doc, j, high)
    )


def _long_standing(cfg: Config, doc: Doc, i: int) -> bool:
    """A duration in years, in the finding's own clause. "On Drugname for two years, and now a rash" differs."""
    return any(
        doc.toks[a].clause == doc.toks[i].clause and abs(a - i) <= 8
        for a, _ in _spans(cfg, "chronic_duration", doc)
    )


def assess(cfg: Config, doc: Doc, i: int, j: int) -> Assertion:
    low, high = doc.sentence_start(i), doc.sentence_end[i]
    window = max(low, i - cfg.policy["common"]["hypothetical_window"])
    breaks = _starts(cfg, "scope_break", doc, low, i)
    hypothetical = any(
        not any(b <= x for x, _ in breaks) for _, b in _starts(cfg, "hypothetical", doc, window, i)
    )

    def seen(name: str) -> bool:
        return any(not (i <= a and b <= j) for a, b in _starts(cfg, name, doc, low, high))

    def overlaps(name: str) -> bool:
        return any(a < j and i < b for a, b in _spans(cfg, name, doc))

    return Assertion(
        negated=negated(cfg, doc, i) or _denied_after(cfg, doc, j, high),
        hypothetical=hypothetical or _abstract_question(doc, i, low, high),
        historical=seen("historical"),
        chronic=seen("chronic") or _long_standing(cfg, doc, i),
        worsening=seen("worsening"),
        past_episode=seen("past_episode") and not seen("just_now"),
        current=seen("current") or seen("just_now"),
        causal=seen("causal"),
        improving=seen("improving"),
        figurative=overlaps("figure_of_speech") or overlaps("other_sense"),
    )
