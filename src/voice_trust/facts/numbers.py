"""Written and spoken quantities, read as one whole expression or marked as unreadable.

"One and a half" is 1.5, never 1 next to a half. A construction this grammar does not know has `clear`
set to False, so no caller can mistake one of its digits for the whole number.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import gcd

from voice_trust.facts.text import _ORDINALS, _TEENS, _TENS, _UNITS

_LEX = re.compile(
    r"""
      (?P<clock>\d{1,2}(?::\d{2})?\s*[ap](?:\.\s?m\b\.?|m\b))
    | (?P<label>\d+(?P<sep>[/.\-])\d+(?:(?P=sep)\d+)+ | \d{1,2}:\d{2} | \d+(?:\.\d+)?[^\W\d_]+\d[^\W_]*)
    | (?P<ordinal>\d+(?:st|nd|rd|th)\b)
    | (?P<thousands>\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,]))
    | (?P<broken>\d+,\d+(?:,\d+)* | \d+\.\s+\d+(?:\.\d+)?)
    | (?P<fraction>\d+\s*/\s*\d+(?!\.?\d))
    | (?P<decimal>\d*\.\d+ | \bo\.\d+)
    | (?P<integer>\d+)
    | (?P<qh>\bq\s?\d+(?:\s?-\s?\d+)?\s?h(?:rs?|ours?)?\b)
    | (?P<x>\bx(?=\s?\d))
    | (?P<dotted>\b[a-z](?:\.[a-z])+\b\.?)
    | (?P<word>[^\W\d_][^\W_]*(?:'[^\W_]+)*)
    | (?P<mark>[^\w\s])
    """,
    re.VERBOSE,
)
_MAX_DIGITS = 15
_SCALES = {"hundred", "thousand", "million", "billion"}
_DENOMINATORS = {2, 3, 4, 8}
_PARTS = {
    **dict.fromkeys(["half", "halves"], 2),
    **dict.fromkeys(["quarter", "quarters", "fourth", "fourths"], 4),
    **dict.fromkeys(["third", "thirds"], 3),
    **dict.fromkeys(["fifth", "fifths"], 5),
    **dict.fromkeys(["eighth", "eighths"], 8),
    **dict.fromkeys(["tenth", "tenths"], 10),
    **dict.fromkeys(["hundredth", "hundredths"], 100),
    **dict.fromkeys(["thousandth", "thousandths"], 1000),
}
_DASHES = str.maketrans({"–": "-", "‑": "-", "‐": "-", "−": "-", "⁄": "/", "’": "'"})


@dataclass(frozen=True, slots=True)
class Lex:
    kind: str  # word | integer | decimal | fraction | broken | ordinal | clock | label | mark
    text: str
    value: Fraction | None = None
    glued: bool = False  # a word written onto a number, as in "5mg" or "5k"


@dataclass(frozen=True, slots=True)
class Number:
    """A quantity or a range at tokens [i, j)."""

    low: Fraction
    high: Fraction
    j: int
    spoken: bool
    clear: bool = True


def _unfold(char: str) -> str:
    """'1½' is one and a half. Compatibility folding alone would turn it into 11/2."""
    if unicodedata.category(char) == "No" and "⁄" in (plain := unicodedata.normalize("NFKC", char)):
        return f" {plain} "
    return char


def lex(text: str) -> list[Lex]:
    text = unicodedata.normalize("NFKC", "".join(map(_unfold, text))).casefold().translate(_DASHES)
    found = [(m.lastgroup or "", m) for m in _LEX.finditer(text)]
    out: list[Lex] = []
    for n, (kind, m) in enumerate(found):
        raw = m.group()
        if kind == "sep":
            kind = "label"
        if kind != "word" and sum(c.isdigit() for c in raw) > _MAX_DIGITS:
            kind = "label"  # an account number, not a quantity
        if kind == "integer":
            out.append(Lex(kind, raw, Fraction(raw)))
        elif kind == "thousands":
            out.append(Lex("integer", raw, Fraction(raw.replace(",", ""))))
        elif kind == "decimal":
            out.append(Lex(kind, raw, Fraction("0" + raw.lstrip("o"))))
        elif kind == "ordinal":
            out.append(Lex(kind, raw, Fraction(raw[:-2])))
        elif kind == "fraction":
            top, bottom = (int(x) for x in raw.split("/"))
            if bottom in _DENOMINATORS and 0 < top < bottom and gcd(top, bottom) == 1:
                out.append(Lex(kind, raw, Fraction(top, bottom)))
            else:
                out.append(Lex("label", raw.replace(" ", "")))  # "5/325" and "5/10" name strengths
        elif kind == "qh":
            low, *high = re.findall(r"\d+", raw)
            out += [Lex("word", "every"), Lex("integer", low, Fraction(low))]
            if high:
                out += [Lex("mark", "-"), Lex("integer", high[0], Fraction(high[0]))]
            out.append(Lex("word", "hours"))
        elif kind == "x":
            out.append(Lex("word", "x"))
        elif kind == "dotted":
            out.append(Lex("word", raw.replace(".", "")))
        elif raw == "-" and 0 < n < len(found) - 1:
            before, after = found[n - 1][1], found[n + 1][1]
            glued = before.end() == m.start() and m.end() == after.start()
            if not glued or (before.group()[-1].isdigit() and after.group()[0].isdigit()):
                out.append(Lex(kind, raw))  # otherwise "5-mg" and "twenty-five" read as if spaced
        else:
            glued = kind == "word" and n > 0 and found[n - 1][1].end() == m.start()
            out.append(Lex(kind, raw, glued=glued and out[-1].value is not None))
    return out


class Reader:
    def __init__(self, text: str) -> None:
        self.toks = lex(text)

    def __len__(self) -> int:
        return len(self.toks)

    def kind(self, n: int) -> str:
        return self.toks[n].kind if 0 <= n < len(self.toks) else ""

    def word(self, n: int) -> str:
        """The word or mark at n, or '' for a number and past either end."""
        return self.toks[n].text if self.kind(n) in {"word", "mark"} else ""

    def _small(self, n: int) -> tuple[int, int] | None:
        """A spoken number below one hundred."""
        w = self.word(n)
        if w in _TENS:
            unit = _UNITS.get(self.word(n + 1), 0)
            return (_TENS[w] + unit, n + 2) if unit else (_TENS[w], n + 1)
        value = _TEENS.get(w, _UNITS.get(w))
        return None if value is None else (value, n + 1)

    def _hundreds(self, n: int) -> tuple[int, int] | None:
        """A whole number up to 'nine hundred and ninety nine', or written digits."""
        if self.kind(n) == "integer":
            value, j = int(self.toks[n].value or 0), n + 1
        elif self.word(n) == "a" and self.word(n + 1) in {"hundred", "thousand"}:
            value, j = 1, n + 1
        elif small := self._small(n):
            value, j = small
        else:
            return None
        if self.word(j) == "hundred":
            value, j = self._plus(value * 100, 100, j + 1, self._small)
        return value, j

    def _integer(self, n: int) -> tuple[int, int] | None:
        """A whole number with at most one 'thousand'. No recursion: transcripts can repeat words endlessly."""
        found = self._hundreds(n)
        if found and self.word(found[1]) == "thousand":
            return self._plus(found[0] * 1000, 1000, found[1] + 1, self._hundreds)
        return found

    def _plus(
        self, value: int, scale: int, n: int, read: Callable[[int], tuple[int, int] | None]
    ) -> tuple[int, int]:
        """Add what follows 'hundred' or 'thousand', if it belongs to the same number."""
        k = n + (self.word(n) == "and")
        rest = read(k)
        again = {"hundred"} if scale == 100 else _SCALES  # "one thousand one thousand" is not a number
        if rest and rest[0] < scale and self.word(rest[1]) not in {*_PARTS, *again} and not self._part(k):
            return value + rest[0], rest[1]
        return value, n

    def _part(self, n: int) -> tuple[Fraction, int] | None:
        """'1/2', 'half', 'a quarter', 'three quarters'."""
        if self.kind(n) == "fraction":
            return self.toks[n].value or Fraction(0), n + 1
        top, k = 1, n
        if self.word(n) in {"a", "an"}:
            k = n + 1
        elif self.kind(n) == "integer":
            top, k = int(self.toks[n].value or 0), n + 1
        elif small := self._small(n):
            top, k = small
        name = self.word(k)
        if name not in _PARTS:
            return None
        ordinal = name in _ORDINALS  # "a third dose" counts doses, "a third of a dose" divides one
        if ordinal and (k == n or self.word(n) in {"a", "an"}) and self.word(k + 1) != "of":
            return None
        return Fraction(top, _PARTS[name]), k + 1

    def _decimals(self, n: int) -> tuple[str, int] | None:
        """The digits after a spoken 'point'."""
        if self.kind(n) == "integer":
            return (self.toks[n].text, n + 1) if self.toks[n].text.isdecimal() else None
        digits = ""
        while True:
            if self.word(n) in {"oh", "o"}:
                digits, n = digits + "0", n + 1
            elif small := self._small(n):
                digits, n = digits + str(small[0]), small[1]
            else:
                return (digits, n) if 0 < len(digits) <= _MAX_DIGITS else None

    def _expression(self, n: int) -> tuple[Fraction, int, bool] | None:
        """(value, next token, is it clear?)"""
        kind = self.kind(n)
        if kind == "broken":
            return Fraction(0), n + 1, False
        if kind == "decimal":
            return self.toks[n].value or Fraction(0), n + 1, True
        if part := self._part(n):
            return *part, True
        whole = self._integer(n)
        if whole is None and self.word(n) in {"oh", "o", "point"}:
            whole = (0, n + (self.word(n) != "point"))
            if self.word(whole[1]) != "point" or self.word(n - 1) in {"this", "that", "the", "some", "what"}:
                return None
        if whole is None:
            return None
        value, j = Fraction(whole[0]), whole[1]
        if self.word(j) == "point":
            tail = self._decimals(j + 1)
            if tail is None:
                return value, j + 1, False  # "five point ..." and the rest was not heard
            return value + Fraction(int(tail[0]), 10 ** len(tail[0])), tail[1], True
        joined = self.word(j) in {"and", "plus", "&", "+", "-"}
        part = self._part(j + joined)
        if part and part[0] < 1 and not self._half_hour(part[1]):
            same_notation = kind == "integer" and self.kind(j) == "fraction"
            return value + part[0], part[1], joined or same_notation
        return value, j, True

    def _half_hour(self, n: int) -> bool:
        """'Take one and half an hour later ...'"""
        return self.word(n) in {"a", "an"} and self.word(n + 1) == "hour"

    def number(self, n: int) -> Number | None:
        """The complete numeric expression that starts at token n."""
        first = self._expression(n)
        if first is None:
            return None
        low, j, clear = first
        while self.word(j) in _SCALES:
            j, clear = j + 1, False  # "5 million", "one thousand thousand"
        high, spoken = low, self.kind(n) == "word"
        link = self.word(j)
        if link in {"to", "or", "-"} or (link == "and" and self.word(n - 1) == "between"):
            second = self._expression(j + 1)
            if second and second[0] > low:
                high, j, clear = second[0], second[1], clear and second[2]
            elif second and link == "-":
                j, clear = second[1], False
        if self.word(j) == "(" and (again := self._expression(j + 1)) and self.word(again[1]) == ")":
            clear = clear and again[2] and again[0] == low == high  # "one (1) tablet"
            j = again[1] + 1
        return Number(low, high, j, spoken, clear)


def quantities(text: str) -> tuple[set[Fraction], bool]:
    """(every complete number in a text, was each numeric expression readable?)"""
    r, found, clear, n = Reader(text), set(), True, 0
    while n < len(r):
        value = _ORDINALS.get(r.word(n))
        if value or r.kind(n) == "ordinal":
            found.add(Fraction(value) if value else r.toks[n].value)
        number = r.number(n)
        if number is None:
            n += 1
            continue
        run = [number]
        while more := r.number(run[-1].j):
            run.append(more)
        n = run[-1].j
        if all(x.clear for x in run) and not (len(run) > 1 and all(x.spoken for x in run)):
            found |= {v for x in run for v in (x.low, x.high)}
        else:
            clear = False
    return found, clear
