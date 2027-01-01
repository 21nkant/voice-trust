"""Can the English-only parts of voice-trust read this text?

Three answers, because short utterances rarely settle it: `yes`, `no` (clearly another language or script)
and `unsure`. Only `yes` may count as read. This is a word-list heuristic, not language identification:
see `tests/test_language.py` for how often it is right.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Collection, Sequence
from functools import lru_cache
from importlib import resources

from voice_trust.facts.text import Tok, doc_of

YES, NO, UNSURE = "yes", "no", "unsure"
_RANK = {YES: 0, UNSURE: 1, NO: 2}


@lru_cache(maxsize=1)
def foreign_words() -> frozenset[str]:
    text = resources.files("voice_trust.packs").joinpath("foreign_words.txt").read_text(encoding="utf-8")
    return frozenset(w for line in text.splitlines() if not line.startswith("#") for w in line.split())


@lru_cache(maxsize=4096)
def _latin(char: str) -> bool:
    return unicodedata.name(char, "").startswith("LATIN")


def readable(text: str, common: Collection[str], names: Collection[str] = ()) -> str:
    """The worst answer for the whole text and for each sentence, so that a switch in the middle counts."""
    letters = [c for c in unicodedata.normalize("NFKC", text) if c.isalpha()]
    other = sum(not _latin(c) for c in letters)
    if other > 1:
        return NO if other >= 0.3 * len(letters) else UNSURE
    doc = doc_of(text)
    groups: dict[int, list[Tok]] = {}
    for tok in doc.toks:
        groups.setdefault(tok.sent, []).append(tok)
    found = [_judge(doc.toks, common, names, 2)]
    if len(groups) > 1:  # two odd words in one sentence of an English turn are more likely names
        found += [_judge(p, common, names, 3) for p in groups.values()]
    return max(found, key=_RANK.__getitem__)


def _judge(toks: Sequence[Tok], common: Collection[str], names: Collection[str], few: int) -> str:
    """Capital letters play no part: transcripts come in capitals, in title case and without any.

    A word is taken for a name only if something better says so, such as the patient's record.
    """
    words = [
        t for t in toks if t.norm.replace("'", "").isalpha() and t.norm not in names and t.stem not in names
    ]
    strange = [t for t in words if t.stem not in common and t.norm not in common]
    foreign = {t.norm for t in strange if t.norm in foreign_words()}
    mostly_strange = 2 * len(strange) > len(words)
    if foreign and mostly_strange:
        return NO
    if (foreign and len(strange) > 1) or (mostly_strange and len(strange) >= few):
        return UNSURE
    return YES


def wordless(text: str) -> bool:
    """Nothing but spaces and punctuation: there is nothing to read."""
    return all(unicodedata.category(c)[0] in "ZPC" for c in text)
