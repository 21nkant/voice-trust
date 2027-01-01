"""Dose directions as separate components, so a number can never match in another number's role.

"1 tablet twice daily" and "2 tablets once daily" hold the same numbers and different instructions.
Every number in a direction must end up in a component. What cannot be placed leaves a comparison
undecided, and never equal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from voice_trust.facts.numbers import Number, Reader
from voice_trust.facts.text import _ORDINALS

Range = tuple[Fraction, Fraction]

# unit word -> (canonical unit, factor)
_UNITS: dict[str, tuple[str, Fraction]] = {}
for _name, _factor, _words in (
    (
        "tablet",
        1,
        "tablet tablets pill pills capsule capsules caplet caplets tab tabs cap caps softgel softgels",
    ),
    ("mg", 1, "mg mgs milligram milligrams"),
    ("mg", 1000, "g gram grams"),
    ("mg", Fraction(1, 1000), "mcg microgram micrograms"),
    ("ml", 1, "ml mls milliliter milliliters cc"),
    ("ml", 5, "teaspoon teaspoons tsp"),
    ("ml", 15, "tablespoon tablespoons tbsp"),
    ("percent", 1, "percent %"),
    ("unit", 1, "unit units"),
    ("puff", 1, "puff puffs inhalation inhalations"),
    ("drop", 1, "drop drops"),
    ("spray", 1, "spray sprays"),
    ("patch", 1, "patch patches"),
    ("lozenge", 1, "lozenge lozenges"),
    ("suppository", 1, "suppository suppositories"),
    ("packet", 1, "packet packets sachet sachets"),
    ("vial", 1, "vial vials"),
    ("injection", 1, "injection injections shot shots"),
):
    for _word in _words.split():
        _UNITS[_word] = (_name, Fraction(_factor))
_STRENGTHS = {"mg", "ml", "percent"}  # every other unit counts objects
_DAYS = {"day": 1, "days": 1, "week": 7, "weeks": 7, "month": 30, "months": 30}
_HOURS = {"hour", "hours", "hr", "hrs", "h"}
_ADVERBS = {"daily": Fraction(1), "nightly": Fraction(1), "weekly": Fraction(7), "monthly": Fraction(30)}
_SLOTS = {
    **dict.fromkeys(["morning", "mornings", "breakfast"], "morning"),
    **dict.fromkeys(["noon", "midday", "lunch", "lunchtime", "afternoon", "afternoons"], "noon"),
    **dict.fromkeys(["evening", "evenings", "dinner", "supper", "dinnertime"], "evening"),
    **dict.fromkeys(["night", "nights", "bedtime", "bed", "midnight", "nightly", "hs"], "night"),
}
# Prescription shorthand: (doses per day, time of day)
_SHORTHAND = {
    "qd": (Fraction(1), ""),
    "qday": (Fraction(1), ""),
    "bid": (Fraction(2), ""),
    "tid": (Fraction(3), ""),
    "qid": (Fraction(4), ""),
    "qod": (Fraction(1, 2), ""),
    "qhs": (Fraction(1), "night"),
    "qam": (Fraction(1), "morning"),
    "qpm": (Fraction(1), "evening"),
}
_COUNTS = {"once": 1, "twice": 2, "thrice": 3}
_EACH = {"a", "an", "per", "every", "each", "/"}
_INTAKE = frozenset(
    [
        "take",
        "takes",
        "taking",
        "taken",
        "use",
        "uses",
        "using",
        "inject",
        "injects",
        "give",
        "gives",
        "apply",
        "applies",
        "swallow",
        "inhale",
        "drink",
    ]
)
_WEEKDAYS = {
    f"{day}{s}": day
    for day in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    for s in ("", "s")
}
# Words that make an amount or a rate open. Both sides must use the same ones.
_VAGUE = {
    *[
        "couple",
        "few",
        "several",
        "dozen",
        "pair",
        "double",
        "triple",
        "another",
        "extra",
        "additional",
        "multiple",
    ],
    *["maximum", "max", "minimum", "approximately", "biweekly", "bimonthly", "fortnight", "fortnightly"],
}
_VAGUE_PAIRS = {
    *[("up", "to"), ("at", "least"), ("at", "most"), ("more", "than"), ("less", "than"), ("no", "more")],
    *[("or", "more"), ("or", "less"), ("or", "fewer"), ("fewer", "than")],
}
# "One white tablet", but not "one at night, tablet ...".
_NOT_FILLER = {
    *[
        "and",
        "or",
        "then",
        "to",
        "plus",
        "at",
        "in",
        "on",
        "with",
        "by",
        "for",
        "after",
        "before",
        "if",
        "when",
        "until",
        "as",
        "while",
        "but",
        "is",
        "are",
        "was",
    ],
    *["time", "times", "x", "once", "twice", "thrice", "am", "pm"],
    *_EACH - {"a", "an"},
    *_DAYS,
    *_HOURS,
    *_ADVERBS,
    *_SLOTS,
    *_SHORTHAND,
    *_INTAKE,
}
_GLUED = {*_UNITS, *_DAYS, *_HOURS, "x", "am", "pm", "times"}  # what may be written onto a number
_PAUSES = {",", ";", ":", "(", ")", ".", "—", "…"}
_CONTAINERS = {
    "bottle",
    "bottles",
    "box",
    "boxes",
    "pack",
    "packs",
    "package",
    "form",
    "supply",
    "refill",
    "refills",
    "organizer",
}
_HARMLESS = {"minute", "minutes", "hour", "hours", "ounce", "ounces", "oz", "glass", "glasses", "cup", "cups"}
_SUPPLY_BEFORE = {"#", "refill", "refills", "qty", "quantity", "disp", "dispense", "rx"}
_POINTERS = {"this", "that", "the", "which", "each", "every", "any", "no", "another", "first", "next", "last"}


@dataclass
class Dose:
    amounts: dict[str, set[Range]] = field(default_factory=dict)  # per unit
    bare: set[Range] = field(default_factory=set)  # "take three daily": a count without a unit
    per_day: set[Range] = field(default_factory=set)
    bare_rate: bool = False  # "two tablets a day" does not say how the day is split
    days: set[Range] = field(default_factory=set)  # length of the course
    slots: set[str] = field(default_factory=set)  # times of day
    vague: set[str] = field(default_factory=set)  # words that leave the direction open
    other: set[tuple] = field(default_factory=set)  # details with no component of their own
    unclear: bool = False  # a numeric expression could not be read
    # What a measure such as "5 mg" describes. More than one of these can hold for a unit.
    plain: set[str] = field(default_factory=set)  # stated by itself
    per_item: set[str] = field(default_factory=set)  # the content of one tablet, patch, ...
    ratio: set[str] = field(default_factory=set)  # a concentration
    implied_one: bool = False  # "take the 5 mg tablet" gives no count, and means one

    def __bool__(self) -> bool:
        return bool(self.amounts or self.bare or self.per_day or self.days or self.unclear)


class _Parser:
    def __init__(self, text: str) -> None:
        self.r = Reader(text)
        self.w = self.r.word
        self.dose = Dose()
        self.explicit = False
        self.clocks: dict[str, str] = {}
        self.joined = False  # the current number follows "and"
        self.repeated = False  # "one tablet and one tablet"

    def run(self) -> Dose:
        dose = self.dose
        self._qualifiers()
        n = 0
        while n < len(self.r):
            n = max(n + 1, self._step(n))
        if dose.slots and not dose.per_day:
            count = Fraction(len(dose.slots) + sum(x[0] == "clock" for x in dose.other))
            dose.per_day.add((count, count))
        if self.explicit:
            dose.bare_rate = False
        if self.repeated and len(dose.slots) < 2:
            dose.unclear = True  # taken together or at different times?
        return dose

    def _qualifiers(self) -> None:
        w, dose = self.w, self.dose
        for n in range(len(self.r)):
            word = w(n)
            if self.r.kind(n) == "label":
                dose.other.add((self.r.toks[n].text,))  # "5/325"
            elif word in _VAGUE:
                dose.vague.add(word)
            elif (word, w(n + 1)) in _VAGUE_PAIRS:
                dose.vague.add(f"{word} {w(n + 1)}")
            elif word in _WEEKDAYS:
                dose.vague.add(_WEEKDAYS[word])
            elif word in {"meal", "meals"}:
                dose.other.add(("meal",))
            elif (word in {"not", "never"} or word.endswith("n't")) and (
                w(n + 1) in _INTAKE or (w(n + 1) == "to" and w(n + 2) in _INTAKE)
            ):
                dose.other.add(("not",))

    # ---- grammar ---------------------------------------------------------------------------

    def _step(self, n: int) -> int:
        w, dose = self.w, self.dose
        word = w(n)
        self.joined = w(n - 1) in {"and", "plus", "&", "+"}
        if times := self._times(n):
            low, high, after = times
            found = self._period(after)
            if found:
                dose.per_day.add((low / found[1], high / found[0]))
            else:
                dose.per_day.add((low, high))
            self.explicit = True
            return found[2] if found else after
        if word in {"for", "x"} and (after := self._course(n + 1)):
            return after
        if found := self._period(n):
            dose.per_day.add((1 / found[1], 1 / found[0]))
            self.explicit = self.explicit or word == "every"
            dose.bare_rate = dose.bare_rate or word != "every"
            if word == "nightly":
                dose.slots.add("night")
            return found[2]
        if word in _SHORTHAND:
            rate, slot = _SHORTHAND[word]
            dose.per_day.add((rate, rate))
            dose.slots |= {slot} - {""}
            self.explicit = True
            return n + 1
        if self.r.kind(n) == "clock":
            self._clock(self.r.toks[n].text)
            return n + 1
        if number := self.r.number(n):
            return self._number(n, number)
        if word in {"a", "an"} and self.w(n - 1) not in _UNITS and (after := self._single(n)):
            return after
        if word in _SLOTS:
            dose.slots.add(_SLOTS[word])
        elif (word in {"am", "pm"} and w(n - 1) in {"the", "every", "each"}) or (
            word == "pm" and w(n - 1) == "and"
        ):
            dose.slots.add("morning" if word == "am" else "evening")
        return n + 1

    def _times(self, n: int) -> tuple[Fraction, Fraction, int] | None:
        """'twice', 'once or twice', '3 times', '2x'."""
        w = self.w
        if w(n) in _COUNTS:
            low = high = Fraction(_COUNTS[w(n)])
            if w(n + 1) in {"or", "to"} and _COUNTS.get(w(n + 2), 0) > low:
                return low, Fraction(_COUNTS[w(n + 2)]), n + 3
            return low, high, n + 1
        number = self.r.number(n)
        if number and w(number.j) in {"time", "times", "x"} and not self.r.number(number.j + 1):
            self.dose.unclear |= not number.clear
            return number.low, number.high, number.j + 1
        return None

    def _period(self, n: int) -> tuple[Fraction, Fraction, int] | None:
        """'a day', 'every 8 hours', 'daily': (shortest and longest period in days, next token)."""
        w = self.w
        word, following = w(n), w(n + 1)
        if word == "hourly":
            return Fraction(1, 24), Fraction(1, 24), n + 1
        if word in _ADVERBS:
            return _ADVERBS[word], _ADVERBS[word], n + 1
        if word not in _EACH:
            return None
        if following in _DAYS:
            return Fraction(_DAYS[following]), Fraction(_DAYS[following]), n + 2
        if word in {"a", "an"}:
            return None
        if following in _HOURS:
            return Fraction(1, 24), Fraction(1, 24), n + 2
        nth = 2 if following == "other" else _ORDINALS.get(following, 0)
        if self.r.kind(n + 1) == "ordinal":
            nth = int(self.r.toks[n + 1].value or 0)
        if nth and (w(n + 2) in _DAYS or w(n + 2) in _SLOTS):
            length = Fraction(nth * _DAYS.get(w(n + 2), 1))
            return length, length, n + 2 + (w(n + 2) in _DAYS)
        number = self.r.number(n + 1)
        if number and (w(number.j) in _HOURS or w(number.j) in _DAYS):
            scale = Fraction(1, 24) if w(number.j) in _HOURS else Fraction(_DAYS[w(number.j)])
            if not number.clear or not number.low:
                self.dose.unclear = True
                return Fraction(1), Fraction(1), number.j + 1
            return number.low * scale, number.high * scale, number.j + 1
        return None

    def _course(self, n: int) -> int | None:
        """'for 7 days', 'for the next two weeks', 'for a month'."""
        while self.w(n) in {
            "the",
            "next",
            "first",
            "up",
            "to",
            "at",
            "least",
            "about",
            "another",
            "total",
            "of",
        }:
            n += 1
        if self.w(n) in {"a", "one"} and self.w(n + 1) in _DAYS:
            length = Fraction(_DAYS[self.w(n + 1)])
            self.dose.days.add((length, length))
            return n + 2
        number = self.r.number(n)
        if number is None or self.w(number.j) not in _DAYS:
            return None
        scale = _DAYS[self.w(number.j)]
        self.dose.unclear |= not number.clear
        self.dose.days.add((number.low * scale, number.high * scale))
        return number.j + 1

    def _clock(self, text: str) -> None:
        hour, half = int(text.split(":")[0].rstrip("apm. ")), "a" if "a" in text else "p"
        hour = hour % 12 + (12 if half == "p" else 0)
        slot = (
            "night"
            if hour < 5 or hour >= 21
            else "morning"
            if hour < 12
            else "noon"
            if hour < 17
            else "evening"
        )
        at = "".join(c for c in text if c.isalnum())
        if self.clocks.setdefault(slot, at) != at:
            self.dose.other.add(("clock", at))  # two times within one part of the day
        self.dose.slots.add(slot)

    def _unit(self, n: int, fillers: int = 3) -> int | None:
        """Index of the unit that a number ending before token n counts."""
        for k in range(n, n + fillers + 1):
            if self.w(k) in _UNITS:
                return k
            if self.r.kind(k) not in {"word", "label"} or self.w(k) in _NOT_FILLER or self.r.number(k):
                return None
        return None

    def _add(self, k: int, low: Fraction, high: Fraction, item: bool = False) -> int:
        """Record an amount in the unit at token k, unless it describes a container."""
        if self.w(k + 1) in _CONTAINERS:
            return k + 2
        unit, factor = _UNITS[self.w(k)]
        after = k + 1
        if self.w(after) == "and" and low == high and (part := self.r._part(after + 1)):
            ahead = self._unit(part[1], 2)
            same = ahead is None or _UNITS[self.w(ahead)][0] == unit
            if part[0] < 1 and same and not self.r._half_hour(part[1]) and self.w(part[1]) not in _HOURS:
                low = high = low + part[0]  # "a tablet and a half"
                after = part[1] if ahead is None else ahead + 1
        value, known = (low * factor, high * factor), self.dose.amounts.setdefault(unit, set())
        self.dose.unclear |= unit == "percent" and self.w(after) == "of"  # "half", in other words
        self.repeated |= self.joined and not item and value in known
        known.add(value)
        return self._measured(unit, after, item) if unit in _STRENGTHS else self._contents(after)

    def _measured(self, unit: str, n: int, item: bool) -> int:
        """Is the measure before token n what a person takes, or what one tablet or one ml holds?"""
        w, dose = self.w, self.dose
        word, t = w(n), n + 1 + (w(n + 1) in {"each", "every", "one"})
        if word in {"each", "apiece"} and w(n + 1) not in {*_DAYS, *_SLOTS, *_HOURS, "meal", "time", "dose"}:
            dose.per_item.add(unit)
            return n + 1
        if word in {"per", "/", "a", "an", "in"}:
            if w(t) in _UNITS and _UNITS[w(t)][0] not in _STRENGTHS:
                dose.per_item.add(unit)
                return t + 1
            number = self.r.number(t)
            if w(t) in _UNITS or (number and w(number.j) in _UNITS):
                dose.ratio.add(unit)  # "5 mg per 5 ml"
                return (t if w(t) in _UNITS else number.j) + 1
        if item:
            dose.per_item.add(unit)
            return n
        k = self._unit(n, 2)
        if k is not None and _UNITS[w(k)][0] not in _STRENGTHS:  # "5 mg tablets", with the count elsewhere
            dose.per_item.add(unit)
            dose.implied_one |= not w(k).endswith("s")
            return k + 1
        dose.plain.add(unit)
        return n

    def _contents(self, n: int) -> int:
        """'... tablets of Drugname 5 mg' says what each one holds."""
        if self.w(n) != "of":
            return n
        for k in range(n + 1, n + 5):
            if number := self.r.number(k):
                if self.w(number.j) in _UNITS and _UNITS[self.w(number.j)][0] in _STRENGTHS:
                    self.dose.unclear |= not number.clear
                    return self._add(number.j, number.low, number.high, item=True)
                return n
            if self.r.kind(k) != "word" or self.w(k) in _NOT_FILLER:
                return n
        return n

    def _strength(self, n: int) -> tuple[Number, int, int] | None:
        """'20 mg tablet' after a count: (strength, its unit, the counted unit)."""
        number = self.r.number(n)
        if number is None or self.w(number.j) not in _UNITS:
            return None
        counted = self._unit(number.j + 1, 2)
        if counted is None or _UNITS[self.w(number.j)][0] not in _STRENGTHS:
            return None
        return (number, number.j, counted) if _UNITS[self.w(counted)][0] not in _STRENGTHS else None

    def _counted(self, n: int, low: Fraction, high: Fraction) -> int | None:
        """A count followed by a strength: 'two 5 mg tablets'."""
        found = self._strength(n)
        if found is None:
            return None
        number, unit, counted = found
        self.dose.unclear |= not number.clear or self.w(counted + 1) in _CONTAINERS
        self._add(unit, number.low, number.high, item=True)
        return self._add(counted, low, high)

    def _single(self, n: int) -> int | None:
        """'a tablet', 'a 5 mg tablet'."""
        one = Fraction(1)
        if self.w(n + 1) in _UNITS:
            return self._add(n + 1, one, one)
        return self._counted(n + 1, one, one)

    def _number(self, n: int, number: Number) -> int:
        w, dose = self.w, self.dose
        low, high, j = number.low, number.high, number.j
        if j < len(self.r) and self.r.toks[j].glued and w(j) not in _GLUED:
            dose.unclear = True  # "5k units"
            return j + 1
        joint = w(j) in {"oh", "o", "x", "times"} or (self.r.kind(j) == "mark" and w(j) not in _PAUSES)
        if joint and self.r.number(j + 1):
            dose.unclear = True  # "one oh five", "2.5/10", "5 x 10"
            return self.r.number(j + 1).j
        if self.r.number(j):
            # Two numbers in a row: a count and a strength, a count and a rate, or digits read out.
            if self._times(j):
                dose.unclear |= not number.clear
                dose.bare.add((low, high))
                return j
            second = self.r.number(j)
            spelled = number.spoken and second is not None and second.spoken  # "one fifty mg tablet"
            if number.clear and not spelled and (after := self._counted(j, low, high)):
                return after
            dose.unclear = True
            while more := self.r.number(j):
                j = more.j
            return j
        if (k := self._unit(j)) is not None:
            measured = _UNITS[w(k)][0] in _STRENGTHS
            loose = measured and any(w(x) not in {"of", "a", "an", "the"} for x in range(j, k))
            dose.unclear |= loose or not number.clear  # "five something mg" may be another number
            return self._add(k, low, high)
        for k in range(j, j + 4):  # "two of your 5 mg tablets"
            if self.r.number(k):
                if number.clear and (after := self._counted(k, low, high)):
                    return after
                break
            if self.r.kind(k) != "word" or w(k) in _NOT_FILLER:
                break
        if w(j) == "of" and self.r.number(j + 1):  # "two fifths of 5 mg"
            dose.unclear = True
            return j
        following, before = w(j), w(n - 1)
        if following in _DAYS:
            if w(j + 1) in {"course", "regimen", "treatment"}:
                dose.days.add((low * _DAYS[following], high * _DAYS[following]))
            elif w(j + 1) not in _CONTAINERS:
                dose.other.add((low, high, "days"))
            return j + 1
        if before in _SUPPLY_BEFORE or following in {"refill", "refills"}:
            return j
        if number.spoken and low == high == 1 and before in _POINTERS:
            return j  # "this one"
        if not number.clear:
            dose.unclear = True
        elif following in {"am", "pm"} and low == high and low.denominator == 1 and 1 <= low <= 12:
            self._clock(f"{low}{following}")
            return j + 1
        elif before in _INTAKE or self._counts_doses(j):
            dose.bare.add((low, high))
        else:
            dose.other.add((low, high, following))
        return j

    def _counts_doses(self, n: int) -> bool:
        """Is a bare number followed by when to take that many?"""
        if self._period(n) or self._times(n) or self.w(n) in _SHORTHAND:
            return True
        near = [self.w(k) for k in range(n + 1, n + 4)]
        return self.w(n) in {"at", "in", "with", "before", "after", "every", "each"} and any(
            x in _SLOTS for x in near
        )


def parse_dose(text: str) -> Dose:
    return _Parser(text).run()


def _overlap(a: set[Range], b: set[Range]) -> bool:
    return any(x[0] <= y[1] and y[0] <= x[1] for x in a for y in b)


def _component(quoted: set[Range], recorded: set[Range]) -> bool | None:
    if not quoted:
        return True  # an omission is not a contradiction
    if not recorded:
        return None
    if not _overlap(quoted, recorded):
        return False
    return True if quoted == recorded and len(quoted) == 1 else None


def _product(a: set[Range], b: set[Range]) -> set[Range]:
    return {(x[0] * y[0], x[1] * y[1]) for x in a for y in b}


def _sum(values: set[Range]) -> Range:
    return sum((x[0] for x in values), Fraction(0)), sum((x[1] for x in values), Fraction(0))


def _items(dose: Dose) -> set[Range]:
    """How many tablets, patches or the like are taken at a time."""
    counted = {x for u, values in dose.amounts.items() if u not in _STRENGTHS for x in values}
    one = {(Fraction(1), Fraction(1))} if dose.implied_one else set()
    return counted or dose.bare or one


def _total(dose: Dose, unit: str) -> tuple[set[Range], bool]:
    """(possible measures taken at a time, is there only one reading?) Empty if the text cannot say.

    "Two 5 mg tablets" is 10 mg. "2 tablets (5 mg)" is 5 or 10 mg, depending on what the note describes.
    """
    stated, items = dose.amounts.get(unit, set()), _items(dose)
    if unit in dose.ratio:
        return set(), False
    if unit == "percent":
        return stated, len(stated) == 1
    every = unit in dose.per_item and unit not in dose.plain
    if not items:
        return (set(), False) if every else (stated, len(stated) == 1)
    totals = _product(stated, items)
    if not every:
        totals |= stated
    if len(totals) == 1:
        return totals, True
    return totals | {_sum(stated), _sum(_product(stated, items))}, False


def _alike(a: Dose, b: Dose) -> bool:
    """Do both say the same thing in the same way, so that its reading does not matter?"""
    parts = [(d.amounts, d.bare, d.plain, d.per_item, d.ratio, d.implied_one) for d in (a, b)]
    return parts[0] == parts[1] and all(len(x) == 1 for x in a.amounts.values()) and len(a.bare) < 2


def _amounts(quote: Dose, record: Dose) -> list[bool | None]:
    """Compare what is taken at a time: counts with counts, and measures by their total."""
    if _alike(quote, record):
        return [True]
    counted = {u: x for u, x in record.amounts.items() if u not in _STRENGTHS}
    counts: list[bool | None] = []
    measures: list[bool | None] = []
    for unit, values in quote.amounts.items():
        known = record.amounts.get(unit, set())
        if unit not in _STRENGTHS:
            known = known or (set() if counted else record.bare)
        if not known:
            # "5 ml" for a recorded "5 mg" is the wrong unit. "5 ml" for "10 mg" may be the same dose.
            others = [x for u, x in record.amounts.items() if u not in quote.amounts]
            counts.append(False if any(values & x for x in others) else None)
        elif unit not in _STRENGTHS:
            counts.append(_component(values, known))
        else:
            (ours, one), (theirs, other) = _total(quote, unit), _total(record, unit)
            if not ours or not theirs:
                measures.append(None)
            elif not _overlap(ours, theirs):
                measures.append(False)
            else:
                measures.append(True if one and other and ours == theirs else None)
    if quote.bare:
        known = next(iter(counted.values())) if len(counted) == 1 else record.bare if not counted else set()
        counts.append(_component(quote.bare, known))
    if measures and all(measures):
        # "One 10 mg tablet" for "two 5 mg tablets": the same dose from other tablets.
        counts = [x or None for x in counts]
    return counts + measures


def _slots(quote: Dose, record: Dose) -> bool | None:
    if not quote.slots or quote.slots == record.slots:
        return True
    late = {"evening", "night"}  # "after dinner" and "at bedtime" can be the same dose
    if not record.slots or quote.slots & record.slots or (quote.slots <= late and record.slots <= late):
        return None
    return False


def same_dose(quote: Dose, record: Dose) -> bool | None:
    """Does the record support everything the quote says? None when either side leaves it open."""
    if not quote or not record or quote.unclear or record.unclear:
        return None
    rate = _component(quote.per_day, record.per_day)
    if rate is False and (quote.bare_rate or record.bare_rate):
        # "Two tablets a day" may restate "one tablet twice daily".
        shared = quote.amounts.keys() & record.amounts.keys()
        daily = [
            [
                _product(_total(d, u)[0] if u in _STRENGTHS else d.amounts[u], d.per_day)
                for u in sorted(shared)
            ]
            for d in (quote, record)
        ]
        if shared and daily[0] == daily[1]:
            return None
    verdicts = [*_amounts(quote, record), rate, _slots(quote, record), _component(quote.days, record.days)]
    if False in verdicts:
        return False
    # Leaving out "2 doses" or a second time of day changes the dose. Leaving out "30 minutes" does not.
    dropped = {
        x for x in record.other - quote.other if x[0] == "clock" or (len(x) == 3 and x[2] not in _HARMLESS)
    }
    settled = quote.vague == record.vague and quote.other <= record.other and not dropped
    return True if settled and None not in verdicts else None
