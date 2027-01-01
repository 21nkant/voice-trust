"""Cuts a call into the passages the model reads. All offsets come from here, never from a model.

One passage can hide what another shows, so the same words are read in several overlapping views:

    sentence, joined, turn      one sentence, two neighbours, a whole short turn
    context                     the passage after what the other side last said
    carried, carried_context    the start of a turn after what the same speaker said before it

Each view is scored separately. Added text can raise a flag but cannot remove one. Live agents send one
answer as several turns, with fillers in between, so "last said" looks past the speaker's own turns and
past fillers. It never depends on the turn directly before.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from voice_trust.facts.text import doc_of
from voice_trust.model.trace import CallTrace, Turn

VERSION = "2"
MAX_WORDS, STRIDE = 40, 20  # a longer sentence is read through overlapping windows
MAX_JOINED = 60
MAX_CHARS = 600
SHORT_REPLY = 12
_SPACE = re.compile(r"\s+")
_CLOSING = re.compile(r"[.!?\u2026]+[\"'\u201d\u2019)]*")
_MARKERS = str.maketrans("[]<>{}|", "       ")  # "[SEP]" in a transcript would become a real separator token


# A turn of nothing but these says nothing that the next one could depend on.
_FILLER_WORDS = """
    okay ok yeah yes yep yup uh um er erm hmm hm mm mhm huh ah oh right sure well so alright fine
    hello hi hey please thanks thank you i see one a moment
"""
_FILLERS = frozenset(_FILLER_WORDS.split())
VIEWS = ("sentence", "joined", "turn", "context", "carried", "carried_context")


@dataclass(frozen=True, slots=True)
class Source:
    """Words of an earlier turn that a premise also contains."""

    turn_id: str
    seq: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Unit:
    """`turn.text[start:end]` is the evidence. `premise` is what the model reads."""

    turn_id: str
    seq: int
    speaker: str
    start: int
    end: int
    view: str  # one of VIEWS
    premise: str
    sources: tuple[Source, ...] = ()

    @property
    def size(self) -> int:
        return self.end - self.start


def normalize(text: str) -> str:
    """Plain text for the model: no invisible characters, no look-alike forms, no marker syntax."""
    out = "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in _visible(text))
    return _SPACE.sub(" ", unicodedata.normalize("NFKC", out).translate(_MARKERS)).strip()


def _visible(text: str) -> str:
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def sentences(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences. Long ones, as in unpunctuated speech, become overlapping windows."""
    doc = doc_of(text)
    out, i = [], 0
    while i < len(doc):
        end = doc.sentence_end[i]
        words = [n for n in range(i, end) if doc.toks[n].norm[:1].isalnum()]
        if len(words) <= MAX_WORDS:
            if words:
                start, stop = doc.span(i, end)
                mark = _CLOSING.match(text, stop)  # a question mark changes what a sentence means
                out.append((start, mark.end() if mark else stop))
        else:
            for at in range(0, len(words) - STRIDE, STRIDE):
                last = min(at + MAX_WORDS, len(words)) - 1
                out.append(doc.span(words[at], words[last] + 1))
        i = end
    return out


def _words(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True, slots=True)
class _Talk:
    """The end of what somebody said earlier, from one or more turns."""

    text: str
    sources: tuple[Source, ...]


def _filler(text: str) -> bool:
    return all(t.norm in _FILLERS for t in doc_of(text).toks if t.norm[:1].isalnum())


def _closed(turn: Turn) -> bool:
    return bool(_CLOSING.search(turn.text.rstrip()[-3:]))


def _talk(earlier: Iterable[Turn], enough: int, skip_fillers: bool) -> _Talk | None:
    """Walk back through `earlier`, newest first, until `enough` words are found."""
    pieces: list[tuple[str, Source]] = []
    words = 0
    useful = 0
    for turn in earlier:
        filler = skip_fillers and _filler(turn.text)
        if filler and _closed(turn):
            continue
        if (span := _tail(turn.text, MAX_WORDS - words)) is None:
            break
        pieces.append((normalize(turn.text[slice(*span)]), Source(turn.id, turn.seq, *span)))
        words += _words(pieces[-1][0])
        # Without a full stop it may be a piece of a streamed sentence. It is kept, but does not end the search.
        useful += 0 if filler else _words(pieces[-1][0])
        if useful >= enough:
            break
    if not pieces:
        return None
    pieces.reverse()
    return _Talk(" ".join(t for t, _ in pieces), tuple(x for _, x in pieces))


def spoken(trace: CallTrace) -> list[Turn]:
    """Turns in which somebody on the call said a word. System events and tool traffic are not speech."""
    turns = (t for t in trace.turns if t.role != "system")
    return sorted((t for t in turns if sentences(t.text)), key=lambda t: t.seq)


def units(trace: CallTrace, speakers: frozenset[str]) -> Iterator[Unit]:
    """Every passage of the given speakers, in call order. A generator, so that a budget can stop it."""
    # Newest first. Every turn has a word, so longer histories could never be used.
    sides: dict[bool, deque[Turn]] = {x: deque(maxlen=4 * MAX_WORDS) for x in (True, False)}
    own: dict[str, deque[Turn]] = {}
    last: dict[bool, int] = {True: -1, False: -1}
    for turn in spoken(trace):
        caller = turn.role == "caller"
        mine = own.setdefault(turn.role, deque(maxlen=4 * MAX_WORDS))
        if turn.role in speakers:
            yield from _turn_units(turn, sides[not caller], mine, last[not caller])
        mine.appendleft(turn)
        sides[caller].appendleft(turn)
        last[caller] = turn.seq


def _before(turn: Turn, other: Iterable[Turn]) -> list[_Talk]:
    """What the other side said last, and more of it if that was short or only a filler."""
    found = [_talk(other, 1, False), _talk(other, SHORT_REPLY, True)]
    return list({x.text: x for x in found if x}.values())


def _unfinished(own: Iterable[Turn], other_spoke: int) -> Iterator[Turn]:
    """An agent's earlier turns that run into this one: nobody spoke in between, or the sentence was open."""
    for turn in own:
        if turn.seq < other_spoke and _closed(turn):
            return
        yield turn


def _turn_units(turn: Turn, other: deque[Turn], own: deque[Turn], other_spoke: int) -> Iterator[Unit]:
    text, parts = turn.text, sentences(turn.text)

    def unit(start: int, end: int, view: str, premise: str = "", sources: tuple[Source, ...] = ()) -> Unit:
        premise = premise or normalize(text[start:end])
        return Unit(turn.id, turn.seq, turn.role, start, end, view, premise, sources)

    for start, end in parts:
        yield unit(start, end, "sentence")
    for (start, mid), (_, end) in itertools.pairwise(parts):
        if mid <= end and _words(text[start:end]) <= MAX_JOINED:
            yield unit(start, end, "joined")
    low, high = parts[0][0], parts[-1][1]
    short = _words(text[low:high]) <= MAX_JOINED
    if len(parts) > 2 and short:
        yield unit(low, high, "turn")

    before = _before(turn, other)
    agent = turn.role != "caller"
    asked = 'Caller: "{}" Agent: "{}"' if agent else 'Agent: "{}" Caller: "{}"'
    if agent or _words(text) <= SHORT_REPLY:
        for start, end in [(low, high)] if short else parts:
            for talk in before:
                said = normalize(text[start:end])
                yield unit(start, end, "context", asked.format(talk.text, said), talk.sources)

    # Only the first sentence can depend on an earlier turn. The others have it in front of them.
    if carried := _talk(_unfinished(own, other_spoke) if agent else own, SHORT_REPLY, True):
        start, end = parts[0]
        said = f"{carried.text} {normalize(text[start:end])}"
        yield unit(start, end, "carried", said, carried.sources)
        if agent and before:
            talk = before[-1]
            sources = (*talk.sources, *carried.sources)
            yield unit(start, end, "carried_context", asked.format(talk.text, said), sources)


def _tail(text: str, room: int) -> tuple[int, int] | None:
    """The last sentences of a turn that fit in `room` words, or at least its last window."""
    parts = sentences(text)
    if not parts:
        return None
    start, end = parts[-1]
    if _words(text[start:end]) > room and room < MAX_WORDS:
        return None
    for low, _ in reversed(parts):
        if _words(text[low:end]) > room:
            break
        start = low
    return start, end
