"""A small token-pattern language for rule packs.

    word            matches a token by stem
    (a|b c|{slot})  alternatives; append ? to make the group optional
    <0-4>           gap of up to four tokens
    {slot}          any phrase of a lexicon, or a built-in: {any} {number} {novel} {brand}

A match never crosses a sentence boundary. Pattern size, gap width and match steps are bounded, so a
pattern cannot cause runaway backtracking the way a regular expression can.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from voice_trust.errors import ConfigError
from voice_trust.facts.text import Doc, doc_of, stem

MAX_PATTERN_CHARS = 1200
MAX_ELEMENTS = 24
MAX_GAP = 12
MAX_STEPS = 20_000

_PART = re.compile(r"\(([^()]*)\)(\?)?|<(\d+)-(\d+)>|(\{[a-z_]+\})|([^\s(){}<>|?]+)|(\s+)|(.)")
_ATOM = re.compile(r"\{([a-z_]+)\}|([^\s{}]+)")


@dataclass(frozen=True, slots=True)
class Lit:
    stem: str


@dataclass(frozen=True, slots=True)
class Slot:
    name: str


@dataclass(frozen=True, slots=True)
class Gap:
    low: int
    high: int


@dataclass(frozen=True, slots=True)
class Alt:
    options: tuple[tuple[Lit | Slot, ...], ...]
    optional: bool


Element = Lit | Slot | Gap | Alt


@dataclass(frozen=True, slots=True)
class Capture:
    slot: str
    concept: str
    i: int
    j: int


@dataclass(frozen=True, slots=True)
class Match:
    i: int
    j: int
    captures: tuple[Capture, ...] = ()

    def first(self, slot: str) -> Capture | None:
        return next((c for c in self.captures if c.slot == slot), None)


class Lexicon:
    """Concept -> phrases, matched by stem, longest first."""

    def __init__(self, name: str, concepts: Mapping[str, Sequence[str]]) -> None:
        self.name = name
        self.words: set[str] = set()
        self.terms: tuple[str, ...] = tuple(t for terms in concepts.values() for t in terms)
        self._index: dict[str, list[tuple[tuple[str, ...], str]]] = {}
        for concept, terms in concepts.items():
            for term in terms:
                toks = doc_of(term).toks
                if not toks:
                    raise ConfigError(f"lexicon '{name}' has an empty term")
                stems = tuple(t.stem for t in toks)
                self.words.update(t.stem for t in toks)
                self._index.setdefault(stems[0], []).append((stems, concept))
        for entries in self._index.values():
            entries.sort(key=lambda e: (-len(e[0]), e[1], e[0]))

    @property
    def firsts(self) -> set[str]:
        return set(self._index)

    def at(self, doc: Doc, i: int) -> list[tuple[int, str]]:
        """(end, concept) for each phrase starting at token i, longest first."""
        out = []
        for stems, concept in self._index.get(doc.toks[i].stem, ()):
            j = i + len(stems)
            if j <= doc.sentence_end[i] and all(doc.toks[i + n].stem == s for n, s in enumerate(stems)):
                out.append((j, concept))
        return out

    def find(self, doc: Doc) -> list[Capture]:
        """Non-overlapping, longest-first hits. Computed once per document."""
        key = ("find", self)
        if key in doc.scans:
            return list(doc.scans[key])
        out: list[Capture] = []
        i = 0
        while i < len(doc):
            hits = self.at(doc, i)
            if hits:
                j, concept = hits[0]
                out.append(Capture(self.name, concept, i, j))
                i = j
            else:
                i += 1
        doc.scans[key] = out
        return list(out)


NovelTest = Callable[[Doc, int], bool]


@dataclass
class Vocabulary:
    """Everything a pattern can refer to."""

    lexicons: dict[str, Lexicon]
    is_novel: NovelTest = field(default=lambda _doc, _i: False)
    common: frozenset[str] = frozenset()
    products: Lexicon | None = None

    def slot(self, name: str, doc: Doc, i: int) -> list[tuple[int, str]]:
        if name == "any":
            return [(i + 1, "any")]
        if name == "number":
            return doc.numbers.get(i, [])
        if name in {"novel", "brand"}:
            # A brand is an unfamiliar word that is also capitalized where capitals are not automatic.
            tok = doc.toks[i]
            proper = i > doc.sentence_start(i) and doc.text[tok.start].isupper()
            return [(i + 1, "novel")] if self.is_novel(doc, i) and (name == "novel" or proper) else []
        hits = self.lexicons[name].at(doc, i)
        if name == "product":
            if self.products:
                hits = hits + self.products.at(doc, i)
            if not hits and self.has_drug_ending(doc.toks[i].norm):
                hits = [(i + 1, "unlisted")]
        return hits

    def has_drug_ending(self, word: str) -> bool:
        if len(word) < 7 or not word.isalpha() or stem(word) in self.common:
            return False
        return any(word.endswith(s) for s in self.lexicons["product_suffix"].terms)


class Pattern:
    def __init__(self, source: str, vocab: Vocabulary) -> None:
        self.source = source
        self._vocab = vocab
        self.elements = _parse(source)
        for name in self._slots():
            if name not in {"any", "number", "novel", "brand"} and name not in vocab.lexicons:
                raise ConfigError(f"pattern refers to unknown lexicon '{name}'")
        self._firsts = self._first_stems()

    def _slots(self) -> Iterator[str]:
        for el in self.elements:
            if isinstance(el, Slot):
                yield el.name
            elif isinstance(el, Alt):
                for option in el.options:
                    yield from (a.name for a in option if isinstance(a, Slot))

    def words(self) -> set[str]:
        out: set[str] = set()
        for el in self.elements:
            if isinstance(el, Lit):
                out.add(el.stem)
            elif isinstance(el, Alt):
                out.update(a.stem for option in el.options for a in option if isinstance(a, Lit))
        return out

    def _first_stems(self) -> set[str] | None:
        """Stems that can open a match, or None when any token can."""
        out: set[str] = set()
        for el in self.elements:
            atoms: list[Lit | Slot]
            if isinstance(el, Alt):
                atoms = [option[0] for option in el.options]
            elif isinstance(el, Gap):
                return None
            else:
                atoms = [el]
            for atom in atoms:
                if isinstance(atom, Lit):
                    out.add(atom.stem)
                elif atom.name in {"any", "number", "novel", "brand", "product"}:
                    return None
                else:
                    out |= self._vocab.lexicons[atom.name].firsts
            if not (isinstance(el, Alt) and el.optional):
                return out
        return None

    def find(self, doc: Doc) -> list[Match]:
        if self._firsts is not None and self._firsts.isdisjoint(doc.stems):
            return []
        out = []
        for i, tok in enumerate(doc.toks):
            if self._firsts is None or tok.stem in self._firsts:
                if hit := self._match(doc, i, [0]):  # the budget is per start, so total work stays linear
                    out.append(hit)
        return out

    def _match(self, doc: Doc, start: int, steps: list[int]) -> Match | None:
        limit = doc.sentence_end[start]
        dead: set[tuple[int, int]] = set()

        def atoms(
            option: tuple[Lit | Slot, ...], n: int, i: int
        ) -> Iterator[tuple[int, tuple[Capture, ...]]]:
            if n == len(option):
                yield i, ()
                return
            if i >= limit:
                return
            atom = option[n]
            if isinstance(atom, Lit):
                if doc.toks[i].stem == atom.stem:
                    yield from atoms(option, n + 1, i + 1)
                return
            for j, concept in self._vocab.slot(atom.name, doc, i):
                if j <= limit:
                    for end, caps in atoms(option, n + 1, j):
                        yield end, (Capture(atom.name, concept, i, j), *caps)

        def walk(e: int, i: int) -> tuple[int, tuple[Capture, ...]] | None:
            if e == len(self.elements):
                return i, ()
            if (e, i) in dead:
                return None
            steps[0] += 1
            if steps[0] > MAX_STEPS:
                raise ConfigError("pattern evaluation exceeded its step budget")
            el = self.elements[e]
            if isinstance(el, Gap):
                for width in range(el.low, el.high + 1):
                    if i + width > limit:
                        break
                    if rest := walk(e + 1, i + width):
                        return rest
            else:
                options = el.options if isinstance(el, Alt) else ((el,),)
                for option in options:
                    for j, caps in atoms(option, 0, i):
                        if rest := walk(e + 1, j):
                            return rest[0], caps + rest[1]
                if isinstance(el, Alt) and el.optional:
                    if rest := walk(e + 1, i):
                        return rest
            dead.add((e, i))
            return None

        hit = walk(0, start)
        return Match(start, hit[0], hit[1]) if hit and hit[0] > start else None


def _literals(word: str) -> list[Lit]:
    if word == "'s":
        return [Lit("'s")]
    return [Lit(t.stem) for t in doc_of(word).toks]


def _parse(source: str) -> tuple[Element, ...]:
    if len(source) > MAX_PATTERN_CHARS:
        raise ConfigError("pattern is too long")
    out: list[Element] = []
    for m in _PART.finditer(source):
        group, optional, low, high, slot, word, space, bad = m.groups()
        if space:
            continue
        if bad:
            raise ConfigError(f"invalid pattern syntax: {source!r}")
        if group is not None:
            options = []
            for raw in group.split("|"):
                option: list[Lit | Slot] = []
                for atom in _ATOM.finditer(raw):
                    option += [Slot(atom[1])] if atom[1] else _literals(atom[2])
                if not option:
                    raise ConfigError(f"empty alternative in pattern: {source!r}")
                options.append(tuple(option))
            out.append(Alt(tuple(options), bool(optional)))
        elif low is not None:
            gap = Gap(int(low), int(high))
            if gap.low > gap.high or gap.high > MAX_GAP:
                raise ConfigError(f"invalid gap in pattern: {source!r}")
            out.append(gap)
        elif slot:
            out.append(Slot(slot[1:-1]))
        else:
            out += _literals(word)
    if not out or len(out) > MAX_ELEMENTS:
        raise ConfigError(f"pattern must have 1 to {MAX_ELEMENTS} elements")
    if isinstance(out[0], Gap):
        raise ConfigError(f"pattern may not start with a gap: {source!r}")
    return tuple(out)
