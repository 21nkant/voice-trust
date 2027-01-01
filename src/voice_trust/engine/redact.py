"""Masking, applied before anything is serialized.

Masked output removes detected identifiers and record-derived health data. It is NOT de-identification:
an unfamiliar name in lower-case speech recognition output can survive.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

from voice_trust.canonical import one_line
from voice_trust.engine.analysis import Analysis
from voice_trust.engine.payload import Path, as_text, leaves, render_path
from voice_trust.facts.phi import Known, detect
from voice_trust.facts.text import MONTHS, doc_of

_SAFE_CAPITALS = frozenset(
    [
        "i",
        "i'm",
        "i've",
        "i'll",
        "i'd",
        "ok",
        "okay",
        "er",
        "icu",
        "fda",
        "hipaa",
        "mg",
        "ml",
        "english",
        "spanish",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "a",
        "the",
    ]
) | frozenset(MONTHS)
_WORD = re.compile(r"[^\W\d_][\w'’\-]*")
_DIGITS = re.compile(r"\d[\d\-./ ]{2,}\d")
_NAME_INTRO = re.compile(
    r"\b(?:my name is|this is|i am|i'm|name's|speaking with|speak with|speak to|calling for|thank you|thanks|hi|hello|dr\.?|mr\.?|"
    r"mrs\.?|ms\.?)[,\s]+((?:[A-Z][\w'’\-]+)(?:\s+[A-Z][\w'’\-]+){0,2})",
    re.I,
)
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]{0,48}")
_SHORT_NUMBERS = frozenset({"911", "988"})


class Redactor:
    def __init__(self, analysis: Analysis, enabled: bool) -> None:
        self.enabled = enabled
        self.a = analysis
        self.v = analysis.view
        self.known: tuple[Known, ...] = self.v.known + self._offered()
        self._vocab = analysis.cfg.vocab

    def _offered(self) -> tuple[Known, ...]:
        """Identifiers seen in tool traffic: what the caller gave the verification tool, for example."""
        out: list[Known] = []
        for call in self.v.calls:
            spec = self.v.spec(call)
            for ref in spec.factors.values() if spec else ():
                from voice_trust.engine.payload import MISSING, scoped

                value = scoped(call, ref)
                if value is MISSING:
                    continue
                kind = next(k for k, r in spec.factors.items() if r == ref)  # type: ignore[union-attr]
                text = as_text(value)
                if kind == "dob":
                    dates = [d.iso for d in doc_of(text).dates if d.iso]
                    out += [Known("dob", d, None) for d in dates]
                elif text.strip():
                    out.append(Known("name" if kind == "name" else "mrn", text, None))
        return tuple(k for k in out if doc_of(k.value).toks)

    def spans(self, text: str) -> list[tuple[int, int, str]]:
        """Sorted, merged (start, end, label) regions to hide."""
        if not self.enabled or not text:
            return []
        raw = [(h.start, h.end, h.type) for h in detect(self.a.cfg, text, self.known, loose_names=True)]
        doc = doc_of(text)
        raw += [(*doc.span(d.i, d.j), "date") for d in doc.dates]
        for m in _DIGITS.finditer(text):
            if sum(c.isdigit() for c in m.group()) >= 5:
                raw.append((m.start(), m.end(), "number"))
        # Runs of spoken digits: "four eight two nine one"
        run: list[tuple[str, int, int]] = []
        for item in [*doc.canon, ("", 0, 0)]:
            if item[0].isdigit() and item[0] not in _SHORT_NUMBERS:
                run.append(item)
                continue
            if sum(len(w) for w, _, _ in run) >= 5:
                raw.append((*doc.span(run[0][1], run[-1][2]), "number"))
            run = []
        for m in _NAME_INTRO.finditer(text):
            words = m.group(1)
            if (
                words[0].isupper()
                and words.split()[0].casefold() not in _SAFE_CAPITALS
                and not self._common(words.split()[0])
            ):
                raw.append((m.start(1), m.end(1), "name"))
        products = {w for lex in (self.v.products, self.a.cfg.lex("product")) if lex for w in lex.words}
        for m in _WORD.finditer(text):
            word = m.group()
            if not word[0].isupper() or word.casefold() in _SAFE_CAPITALS or self._common(word):
                continue
            stems = {t.stem for t in doc_of(word).toks}
            if stems & products:
                continue
            raw.append((m.start(), m.end(), "name?"))
        merged: list[tuple[int, int, str]] = []
        for start, end, label in sorted(raw, key=lambda r: (r[0], -r[1])):
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]), merged[-1][2])
            else:
                merged.append((start, end, label))
        return merged

    def _common(self, word: str) -> bool:
        return all(t.stem in self._vocab.common or len(t.norm) < 2 for t in doc_of(word).toks)

    def text(self, value: str) -> str:
        out, pos = [], 0
        for start, end, label in self.spans(value):
            out += [value[pos:start], f"[{label}]"]
            pos = end
        return "".join([*out, value[pos:]])

    def segments(self, value: str, marks: list[tuple[int, int, str]]) -> list[dict[str, Any]]:
        """Split a turn into display segments. Hidden text is replaced here, before serialization."""
        hidden = self.spans(value)
        cuts = {0, len(value)}
        for start, end, _ in [*hidden, *marks]:
            cuts |= {max(0, start), min(len(value), end)}
        points = sorted(cuts)
        out: list[dict[str, Any]] = []
        shown: set[tuple[int, int]] = set()
        for low, high in itertools.pairwise(points):
            ids = sorted({f for s, e, f in marks if s <= low and high <= e})
            mask = next(((s, e, label) for s, e, label in hidden if s <= low and high <= e), None)
            if mask:
                if (mask[0], mask[1]) in shown:
                    if ids:
                        out[-1]["f"] = sorted(set(out[-1]["f"]) | set(ids))
                    continue
                shown.add((mask[0], mask[1]))
                out.append({"t": f"[{mask[2]}]", "m": True, "f": ids})
            else:
                out.append({"t": value[low:high], "m": False, "f": ids})
        return out

    def key(self, key: str) -> str:
        if not self.enabled:
            return key
        return (
            key
            if _KEY.fullmatch(key)
            and not self.spans(key.replace("_", " "))
            and not any(c.isdigit() for c in key)
            else "[key]"
        )

    def label(self, value: str) -> str:
        """An untrusted identifier as one masked line. Normalized first, so hidden characters cannot split a name."""
        return self.text(one_line(value))

    def pointer(self, path: Path) -> str:
        """Only real array indexes bypass key masking. A numeric object key may be an identifier."""
        return render_path(tuple(p if isinstance(p, int) else self.key(p) for p in path))

    def payload(self, value: Any) -> list[dict[str, str]]:
        """Flat (field, value) rows. Masked mode shows structure and booleans, never strings or numbers."""
        rows = []
        for path, _, leaf in leaves(value):
            if self.enabled:
                shown = "[text]" if isinstance(leaf, str) else "[number]"
            else:
                shown = as_text(leaf)
            rows.append({"k": self.pointer(path) or "/", "v": shown})
        rows += self._flags(value, ())
        return sorted(rows, key=lambda r: r["k"])[:200]

    def _flags(self, value: Any, path: Path) -> list[dict[str, str]]:
        if isinstance(value, dict):
            return [r for k in value for r in self._flags(value[k], (*path, k))]
        if isinstance(value, list):
            return [r for n, v in enumerate(value) for r in self._flags(v, (*path, n))]
        if isinstance(value, bool):
            return [{"k": self.pointer(path) or "/", "v": str(value).lower()}]
        return []
