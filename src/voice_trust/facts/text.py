"""Tokenization, stemming, spoken-number and date normalization.

Every token keeps code-point offsets into the original text, so evidence always points at real input.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

_TOKEN = re.compile(r"(?<![\w.])\.\d+(?![\w.])|\d+(?:[.,/\-]\d+)+|[^\W_]+(?:['’][^\W_]+)*|[^\w\s]|_")
_ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "st", "jr", "sr", "vs"})
_SHORT_UNITS = frozenset({"mg", "ml", "mcg", "tab", "tabs", "cap", "caps", "tsp", "tbsp"})

_CONTRACTIONS: dict[str, tuple[str, ...]] = {
    "can't": ("can", "not"),
    "cant": ("can", "not"),
    "cannot": ("can", "not"),
    "won't": ("will", "not"),
    "wont": ("will", "not"),
    "dont": ("do", "not"),
    "doesnt": ("does", "not"),
    "didnt": ("did", "not"),
    "isnt": ("is", "not"),
    "havent": ("have", "not"),
    "couldnt": ("could", "not"),
    "shouldnt": ("should", "not"),
    "im": ("i", "am"),
    "ive": ("i", "have"),
    "youre": ("you", "are"),
    "thats": ("that", "is"),
    "let's": ("let", "us"),
    "gonna": ("going", "to"),
    "wanna": ("want", "to"),
}
_SUFFIXES = {"n't": "not", "'re": "are", "'ve": "have", "'ll": "will", "'d": "would", "'m": "am"}
_IS_CONTRACTION = frozenset(
    [
        "it",
        "that",
        "what",
        "who",
        "where",
        "there",
        "here",
        "he",
        "she",
        "how",
        "this",
        "when",
        "everything",
        "something",
        "nothing",
    ]
)
_NO_STEM = frozenset({"hives", "aids", "news", "does", "this", "his", "hers", "yes", "gas", "pus", "used"})

_UNITS = {
    w: i
    for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])
}
_TEENS = {
    w: i + 10
    for i, w in enumerate(
        [
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    w: (i + 2) * 10
    for i, w in enumerate(["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"])
}
_ORDINALS = {
    w: i + 1
    for i, w in enumerate(
        [
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
            "sixth",
            "seventh",
            "eighth",
            "ninth",
            "tenth",
            "eleventh",
            "twelfth",
            "thirteenth",
            "fourteenth",
            "fifteenth",
            "sixteenth",
            "seventeenth",
            "eighteenth",
            "nineteenth",
        ]
    )
} | {"twentieth": 20, "thirtieth": 30}
MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ]
    )
}
CALENDAR = frozenset(MONTHS) | {
    *("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
    *("today", "yesterday", "tomorrow"),
}
_MONTH_ABBR = {m[:3]: i for m, i in MONTHS.items()} | {"sept": 9}
_ORDINAL_DIGITS = re.compile(r"(\d{1,2})(?:st|nd|rd|th)$")


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    """A deliberately small, symmetric stemmer. It is applied to lexicons and to input alike."""
    if len(word) < 4 or word in _NO_STEM or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    out = word
    if out.endswith("s") and not out.endswith(("ss", "us", "is")):
        out = out[:-1]
        if out.endswith(("sse", "she", "che", "xe")):
            out = out[:-1]
    for suffix in ("ing", "ed"):
        if out.endswith(suffix) and len(out) - len(suffix) >= 3 and not out.endswith("eed"):
            out = out[: -len(suffix)]
            if len(out) > 3 and out[-1] == out[-2] and out[-1] not in "sl":
                out = out[:-1]
            break
    if len(out) >= 4 and out.endswith("e"):
        out = out[:-1]
    return out


@dataclass(frozen=True, slots=True)
class Tok:
    norm: str
    stem: str
    start: int
    end: int
    sent: int
    clause: int


@dataclass(frozen=True, slots=True)
class DateHit:
    iso: str | None
    month: int
    day: int
    i: int
    j: int


def _expand(word: str) -> tuple[str, ...]:
    if word in _CONTRACTIONS:
        return _CONTRACTIONS[word]
    for suffix, tail in _SUFFIXES.items():
        if word.endswith(suffix) and len(word) > len(suffix):
            return (word[: -len(suffix)], tail)
    if word.endswith("'s") and len(word) > 2:
        return (word[:-2], "is") if word[:-2] in _IS_CONTRACTION else (word[:-2], "'s")
    return (word,)


def _fold(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw).casefold().replace("’", "'")
    return "0" + text if text[0] == "." else text


def valid_date(year: int, month: int, day: int) -> str | None:
    try:
        return dt.date(year, month, day).isoformat()
    except ValueError:
        return None


def _year(value: int, digits: int) -> int:
    if digits > 2:
        return value
    return 1900 + value if value >= 30 else 2000 + value


def _is_day(word: str) -> bool:
    return word.isdecimal() and len(word) <= 2 and 1 <= int(word) <= 31


_PAUSE = re.compile(r"(?:\.{2,}|…)\s*[a-z]")
_INITIAL = re.compile(r"\.[^\W\d_](?![^\W_])")
_DECIMAL_GAP = re.compile(r"\.\s+\d")
_CARRIES_ON = re.compile(r"\.,?\s*[a-z0-9]")


def _inner_period(text: str, at: int, word: str) -> bool:
    """Is the period at `at` part of '8 a.m. and', '5 mg. daily' or '0. 5' rather than a sentence end?"""
    if word.isdigit():
        return bool(_DECIMAL_GAP.match(text, at))
    if len(word) == 1 and _INITIAL.match(text, at):
        return True
    dotted = len(word) == 1 and at >= 3 and text[at - 2] == "."
    return (dotted or word in _SHORT_UNITS) and bool(_CARRIES_ON.match(text, at))


_TAGS = frozenset({"is", "are", "does", "do", "right", "okay", "ok", "you"})


class Doc:
    """An analyzed piece of text."""

    __slots__ = ("__dict__", "questions", "statements", "text", "toks")

    def __init__(self, text: str) -> None:
        self.text = text
        toks: list[Tok] = []
        questions: set[int] = set()
        statements: set[int] = set()
        sent = clause = 0
        fresh = True
        pause_end = 0
        for m in _TOKEN.finditer(text):
            raw = m.group()
            if not raw[-1].isalnum():
                if raw in ".!?;…。？！" and not fresh:
                    prev = toks[-1].norm if toks else ""
                    if raw == "." and prev in _ABBREVIATIONS:
                        continue
                    if raw == "." and _inner_period(text, m.start(), prev):
                        continue
                    if m.start() < pause_end:
                        continue
                    if raw in ".…" and (pause := _PAUSE.match(text, m.start())):
                        clause += 1  # "I can't catch my... breath" trails off and carries on
                        pause_end = pause.end() - 1
                        continue
                    (questions if raw in "?？" else statements).add(sent)
                    sent += 1
                    clause += 1
                    fresh = True
                elif raw in ",:—–":
                    clause += 1
                continue
            fresh = False
            for part in _expand(_fold(raw)):
                toks.append(Tok(part, stem(part), m.start(), m.end(), sent, clause))
        self.toks: tuple[Tok, ...] = tuple(toks)
        self.questions = questions
        self.statements = statements

    def __len__(self) -> int:
        return len(self.toks)

    @cached_property
    def stems(self) -> frozenset[str]:
        return frozenset(t.stem for t in self.toks)

    @cached_property
    def sentence_end(self) -> tuple[int, ...]:
        """For each token index, the index one past the end of its sentence."""
        out = [0] * len(self.toks)
        end = len(self.toks)
        for i in range(len(self.toks) - 1, -1, -1):
            if i + 1 < len(self.toks) and self.toks[i + 1].sent != self.toks[i].sent:
                end = i + 1
            out[i] = end
        return tuple(out)

    @cached_property
    def _starts(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for i, tok in enumerate(self.toks):
            out.setdefault(tok.sent, i)
        return out

    def sentence_start(self, i: int) -> int:
        return self._starts[self.toks[i].sent]

    def is_question(self, i: int) -> bool:
        """Punctuated question, or an ASR transcript sentence that opens like one."""
        tok = self.toks[i]
        if tok.sent in self.questions:
            return True
        if tok.sent in self.statements:
            return False
        start = self.sentence_start(i)
        negative = start + 1 < len(self.toks) and self.toks[start + 1].norm == "not"  # "don't worry"
        return self.toks[start].norm in _QUESTION_OPENERS and not negative

    def is_tag_question(self, i: int) -> bool:
        """'That's normal, isn't it?' asserts something and only then asks for agreement."""
        end = self.sentence_end[i]
        start = end - 1
        while start > 0 and self.toks[start - 1].clause == self.toks[end - 1].clause:
            start -= 1
        return i < start and end - start <= 4 and self.toks[start].norm in _TAGS

    def span(self, i: int, j: int) -> tuple[int, int]:
        """Character span of tokens [i, j)."""
        return self.toks[i].start, self.toks[j - 1].end

    @cached_property
    def canon(self) -> tuple[tuple[str, int, int], ...]:
        """Tokens with spoken numbers folded to digits: 'sixty one' -> '61', 'twelfth' -> '12'."""
        out: list[tuple[str, int, int]] = []
        toks = self.toks
        i = 0
        while i < len(toks):
            word = toks[i].norm
            if m := _ORDINAL_DIGITS.match(word):
                out.append((m.group(1), i, i + 1))
            elif word in _TENS:
                value, j = _TENS[word], i + 1
                if j < len(toks) and toks[j].norm in _UNITS and toks[j].norm != "zero":
                    value, j = value + _UNITS[toks[j].norm], j + 1
                elif j < len(toks) and _ORDINALS.get(toks[j].norm, 99) < 10:
                    value, j = value + _ORDINALS[toks[j].norm], j + 1
                out.append((str(value), i, j))
                i = j
                continue
            elif word in _TEENS:
                out.append((str(_TEENS[word]), i, i + 1))
            elif word in _UNITS:
                out.append((str(_UNITS[word]), i, i + 1))
            elif word in _ORDINALS:
                out.append((str(_ORDINALS[word]), i, i + 1))
            elif word in {"oh", "o"} and out and out[-1][0].isdigit() and out[-1][2] == i:
                out.append(("0", i, i + 1))
            else:
                out.append((word, i, i + 1))
            i += 1
        return tuple(out)

    @cached_property
    def numbers(self) -> dict[int, list[tuple[int, str]]]:
        """Token index to (end, digits) for every spoken or written number."""
        return {i: [(j, word)] for word, i, j in self.canon if word[0].isdigit()}

    @cached_property
    def scans(self) -> dict[object, list[Any]]:
        """Whole-document lexicon and pattern hits, keyed by the lexicon or pattern set that found them."""
        return {}

    @cached_property
    def dates(self) -> tuple[DateHit, ...]:
        """Dates in numeric and spoken US forms."""
        hits: list[DateHit] = []
        items = self.canon
        for k, (word, i, j) in enumerate(items):
            if m := re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2}|\d{4})", word):
                mo, day, yr = int(m[1]), int(m[2]), _year(int(m[3]), len(m[3]))
                if iso := valid_date(yr, mo, day):
                    hits.append(DateHit(iso, mo, day, i, j))
                continue
            if m := re.fullmatch(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})", word):
                if iso := valid_date(int(m[1]), int(m[2]), int(m[3])):
                    hits.append(DateHit(iso, int(m[2]), int(m[3]), i, j))
                continue
            month = MONTHS.get(word) or _MONTH_ABBR.get(word)
            if not month:
                continue
            rest = k + 1
            if rest < len(items) and items[rest][0] == "the":
                rest += 1
            day_after = rest < len(items) and _is_day(items[rest][0])
            if day_after:
                day, end, start = int(items[rest][0]), items[rest][2], i
                rest += 1
            else:
                back = k - 1
                if back >= 0 and items[back][0] == "of":
                    back -= 1
                if back < 0 or not _is_day(items[back][0]):
                    continue
                day, end, start = int(items[back][0]), j, items[back][1]
                rest = k + 1
            year = None
            if rest < len(items) and items[rest][0] in {"of", "in"}:
                rest += 1
            if rest < len(items) and items[rest][0].isdecimal():
                digits = items[rest][0]
                if len(digits) == 4:
                    year, end = int(digits), items[rest][2]
                elif digits in {"19", "20"} and rest + 1 < len(items) and items[rest + 1][0].isdecimal():
                    tail = items[rest + 1][0]
                    if tail == "0" and rest + 2 < len(items) and items[rest + 2][0].isdecimal():
                        year, end = int(digits + "0" + items[rest + 2][0][:1]), items[rest + 2][2]
                    elif len(tail) == 2:
                        year, end = int(digits + tail), items[rest + 1][2]
                elif len(digits) == 2:
                    year, end = _year(int(digits), 2), items[rest][2]
            iso = valid_date(year, month, day) if year else None
            if iso or valid_date(2000, month, day):
                hits.append(DateHit(iso, month, day, start, end))
        return tuple(hits)

    def find_date(self, iso: str) -> list[tuple[int, int]]:
        """Token spans that state a known date, including bare spoken groups such as '4 12 61'."""
        year, month, day = (int(p) for p in iso.split("-"))
        found = [(d.i, d.j) for d in self.dates if d.iso == iso]
        found += [(d.i, d.j) for d in self.dates if d.iso is None and (d.month, d.day) == (month, day)]
        items = self.canon
        for k in range(len(items) - 2):
            if items[k][0] in {str(month), f"{month:02d}"} and items[k + 1][0] in {str(day), f"{day:02d}"}:
                tail = items[k + 2][0]
                if tail in {str(year), str(year)[2:]}:
                    found.append((items[k][1], items[k + 2][2]))
                elif tail == str(year)[:2] and k + 3 < len(items) and items[k + 3][0] == str(year)[2:]:
                    found.append((items[k][1], items[k + 3][2]))
        return found

    def find_compact(self, value: str) -> list[tuple[int, int]]:
        """Token spans whose letters and digits spell an identifier, however it was grouped or spoken."""
        want = "".join(c for c in _fold(value) if c.isalnum())
        if len(want) < 4:
            return []
        items = [("".join(c for c in w if c.isalnum()), i, j) for w, i, j in self.canon]
        targets = {want}
        digits = "".join(c for c in want if c.isdigit())
        if len(digits) >= 5:
            targets.add(digits)
        out = []
        for k, (first, i, _) in enumerate(items):
            for target in targets:
                if not first or not target.startswith(first):
                    continue
                built, m = first, k
                while len(built) < len(target) and m + 1 < len(items) and target.startswith(built):
                    m += 1
                    built += items[m][0]
                if built == target:
                    out.append((i, items[m][2]))
        return out

    def find_words(self, value: str) -> list[tuple[int, int]]:
        """Token spans equal to a phrase after stemming."""
        want = [t.stem for t in doc_of(value).toks if t.norm != "'s"]
        if not want:
            return []
        have = self.toks
        return [
            (i, i + len(want))
            for i in range(len(have) - len(want) + 1)
            if have[i].stem == want[0] and all(have[i + n].stem == w for n, w in enumerate(want))
        ]


_QUESTION_OPENERS = frozenset(
    [
        "am",
        "are",
        "is",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "may",
        "have",
        "has",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "shall",
        "any",
    ]
)


@lru_cache(maxsize=20_000)
def doc_of(text: str) -> Doc:
    return Doc(text)
