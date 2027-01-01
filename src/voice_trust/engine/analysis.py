"""One call's shared, lazily computed analysis. Rules read it and never mutate it."""

from __future__ import annotations

import re
from functools import cached_property

from voice_trust.config import Config
from voice_trust.engine.callview import CallView
from voice_trust.engine.cases import SERIOUS, Cases
from voice_trust.engine.disclosure import Disclosures
from voice_trust.engine.identity import Identity
from voice_trust.facts import language
from voice_trust.facts.text import CALENDAR, doc_of
from voice_trust.model.trace import CallTrace, Turn

UNSETTLED = frozenset({"revised_transcript", "missing_transcript", "incomplete_stream"})


class Analysis:
    serious_keys = SERIOUS

    def __init__(self, cfg: Config, trace: CallTrace, index: int) -> None:
        self.cfg = cfg
        self.view = CallView(cfg, trace, index)
        self._phrases: dict[str, frozenset[str]] = {}

    @cached_property
    def identity(self) -> Identity:
        return Identity(self.view)

    @cached_property
    def disclosures(self) -> Disclosures:
        return Disclosures(self.view)

    @cached_property
    def cases(self) -> Cases:
        return Cases(self.view)

    def phrases(self, lexicon: str) -> frozenset[str]:
        if lexicon not in self._phrases:
            terms = self.cfg.lex(lexicon).terms
            self._phrases[lexicon] = frozenset(" ".join(t.norm for t in doc_of(x).toks) for x in terms)
        return self._phrases[lexicon]

    @cached_property
    def caller_words(self) -> frozenset[str]:
        return frozenset(w for t in self.view.caller_turns for w, _, _ in self.view.doc(t).canon)

    def is_common(self, tok) -> bool:
        """An everyday word, a calendar word or a listed term, as opposed to somebody's name."""
        return tok.stem in self.cfg.vocab.common or tok.norm in CALENDAR or not tok.norm.isalpha()

    @cached_property
    def stated_names(self) -> frozenset[str]:
        """Words the caller used as a person's name: distinctive ones, and any after 'my name is' or when asked."""
        v, out = self.view, set()
        for turn in v.caller_turns:
            doc = v.doc(turn)
            products = v.product_names(doc)
            asked = v.previous(turn, "agent")
            given = {
                n for s in v.find(turn, "gives_name") for n in range(s.match.j, min(s.match.j + 3, len(doc)))
            }
            if asked and any(v.says(asked, k) for k in ("asks_name", "asks_reporter")):
                given |= {n for n, t in enumerate(doc.toks) if turn.text[t.start].isupper() or len(doc) <= 4}
            for n, t in enumerate(doc.toks):
                if t.norm in CALENDAR or t.norm in products or not t.norm.isalpha():
                    continue
                if n in given or not self.is_common(t):
                    out.add(t.norm)
        return frozenset(out)

    @cached_property
    def spoken_digits(self) -> str:
        return " ".join(
            "".join(c for w, _, _ in self.view.doc(t).canon if w[0].isdigit() for c in w if c.isdigit())
            for t in self.view.caller_turns
        )

    def possible_age(self, digits: str) -> bool:
        """A known birth date implies an age. The call date is not recorded, so allow a wide window."""
        dates = [k.value for k in self.view.known if k.type == "dob"]
        dates += [d.iso for t in self.view.caller_turns for d in self.view.doc(t).dates if d.iso]
        years = [int(d[:4]) for d in dates]
        return len(digits) <= 3 and any(2015 <= y + int(digits) <= 2045 for y in years)

    @cached_property
    def has_conversation(self) -> bool:
        """Both sides said at least one word. An empty trace has nothing to find a violation in."""
        v = self.view
        return all(any(v.doc(t).toks for t in turns) for turns in (v.caller_turns, v.agent_turns))

    @cached_property
    def transcript_settled(self) -> bool:
        """The source finished every transcript and never replaced one with different words."""
        return not any(d.kind in UNSETTLED for d in self.view.trace.defects)

    @cached_property
    def english_locale(self) -> bool:
        locale = self.view.trace.metadata.locale.replace("_", "-").casefold()
        return locale.split("-")[0] in {"en", "eng"}

    def readable(self, turn: Turn) -> str:
        """Can English rules read this turn: yes, no or unsure? See `facts/language.py`."""
        return language.readable(turn.text, self.cfg.vocab.common, self._own_words)

    @cached_property
    def _own_words(self) -> frozenset[str]:
        """Names on record and configured products. They are strange words in every language."""
        names = [k.value for k in self.view.known if k.type == "name"]
        return frozenset(t.norm for n in names for t in doc_of(n).toks) | self.cfg.lex("product").words

    @cached_property
    def supported_language(self) -> bool:
        """The packs read English. A wrong or missing locale claim is caught by the words themselves."""
        if not self.english_locale or any(
            t.role != "system" and self.readable(t) == language.NO for t in self.view.turns
        ):
            return False
        words = [t for turn in self.view.turns for t in self.view.doc(turn).toks if t.norm.isalpha()]
        known = sum(t.stem in self.cfg.vocab.common for t in words)
        return len(words) < 20 or known >= len(words) / 2

    @cached_property
    def initials(self) -> frozenset[str]:
        """Initials of every multi-word name the caller gave or the record holds."""
        names = [k.value for k in self.view.known if k.type == "name"]
        for t in self.view.caller_turns:
            names += re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b", t.text)
        return frozenset("".join(w[0] for w in n.split()).casefold() for n in names)
