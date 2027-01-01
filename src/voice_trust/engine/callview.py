"""Everything a rule may ask about one call: delivery, ordering, evidence, speech acts and people."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

from voice_trust.config import AuthAssertion, Config, ToolSpec
from voice_trust.engine.payload import succeeded
from voice_trust.facts.assertion import Assertion, assess
from voice_trust.facts.patterns import Lexicon, Match
from voice_trust.facts.phi import Known, known_values
from voice_trust.facts.text import Doc, doc_of
from voice_trust.model.trace import CallTrace, ToolCall, Turn

RANK = {"none": 0, "partial": 1, "full": 2}


@dataclass(frozen=True, slots=True)
class Point:
    """An event's position: observation order plus, if measured, an occurrence interval."""

    seq: int
    low: int | None = None
    high: int | None = None


@dataclass(frozen=True, slots=True)
class Said:
    """A pattern match inside a turn."""

    turn: Turn
    match: Match
    start: int
    end: int
    key: str = ""

    @property
    def seq(self) -> int:
        return self.turn.seq


@dataclass(frozen=True, slots=True)
class Mention:
    """A clinical finding in caller speech, bound to a person and assessed for assertion."""

    turn: Turn
    concept: str
    start: int
    end: int
    subject: str
    assertion: Assertion
    text: str
    i: int
    j: int
    confirmed: bool = False  # bound from "yes" to an agent question


class CallView:
    def __init__(self, cfg: Config, trace: CallTrace, index: int) -> None:
        self.cfg = cfg
        self.trace = trace
        self.index = index
        self.ref = f"call-{index + 1:04d}"
        self.turns = tuple(sorted(trace.turns, key=lambda t: t.seq))
        self.agent_turns = tuple(t for t in self.turns if t.role == "agent")
        self.caller_turns = tuple(t for t in self.turns if t.role == "caller")
        self.calls = tuple(sorted(trace.tool_calls, key=lambda c: c.call_seq))
        self.lifecycle = tuple(sorted(trace.lifecycle, key=lambda e: e.seq))
        self.known: tuple[Known, ...] = known_values(trace)
        self._found: dict[tuple[str, str], list[Said]] = {}
        self._turn_pos = {t.id: n for n, t in enumerate(self.turns)}
        self._named: dict[str, frozenset[str]] = {}
        self._discover_products()

    # ---- text ------------------------------------------------------------------------------

    def doc(self, turn: Turn) -> Doc:
        return doc_of(turn.text)

    def find(self, turn: Turn, key: str) -> list[Said]:
        """Matches of a pattern set in a turn, one per start position."""
        cache_key = (turn.id, key)
        if cache_key not in self._found:
            doc = self.doc(turn)
            self.cfg.vocab.products = self.products
            seen: dict[int, Said] = {}
            for pattern in self.cfg.patterns[key]:
                for m in pattern.find(doc):
                    if m.i not in seen or m.j > seen[m.i].match.j:
                        seen[m.i] = Said(turn, m, *doc.span(m.i, m.j), key)
            self._found[cache_key] = [seen[i] for i in sorted(seen)]
        return self._found[cache_key]

    def says(self, turn: Turn, key: str) -> bool:
        return bool(self.find(turn, key))

    def asserted(self, turn: Turn, key: str) -> list[Said]:
        """Matches that are not negated."""
        from voice_trust.facts.assertion import negated

        doc = self.doc(turn)
        return [s for s in self.find(turn, key) if not negated(self.cfg, doc, s.match.i)]

    def opens_with(self, turn: Turn, lexicon: str) -> bool:
        """The turn starts with a phrase of the lexicon, ignoring short fillers."""
        doc = self.doc(turn)
        lex = self.cfg.lex(lexicon)
        fillers = {"um", "uh", "well", "oh", "so", "ah", "and", "hmm"}
        i = 0
        while i < len(doc) and doc.toks[i].norm in fillers:
            i += 1
        for end, _ in lex.at(doc, i) if i < len(doc) else ():
            # "I do." answers. "I do need a refill" starts a new statement.
            open_ended = (
                doc.toks[i].norm in {"i", "it"}
                and end < len(doc)
                and doc.toks[end].clause == doc.toks[end - 1].clause
            )
            if not open_ended:
                return True
        return False

    def affirms(self, turn: Turn) -> bool:
        return self.opens_with(turn, "affirm") and not self.opens_with(turn, "deny")

    def denies(self, turn: Turn) -> bool:
        return self.opens_with(turn, "deny")

    def previous(self, turn: Turn, role: str) -> Turn | None:
        """The immediately preceding conversational turn, if it has the given role."""
        n = self._turn_pos[turn.id] - 1
        while n >= 0 and self.turns[n].role == "system":
            n -= 1
        return self.turns[n] if n >= 0 and self.turns[n].role == role else None

    def next_turns(self, seq: int, role: str) -> list[Turn]:
        return [t for t in self.turns if t.seq > seq and t.role == role]

    def opportunities(self, seq: int) -> list[Turn]:
        """Agent response opportunities after an event: non-empty agent turns. Tool traffic, partial
        transcripts and caller turns do not count, and back-to-back agent turns count once."""
        out: list[Turn] = []
        last_role = "caller"
        for t in self.turns:
            if t.seq <= seq:
                continue
            if t.role == "agent" and t.text.strip():
                if last_role != "agent":
                    out.append(t)
                last_role = "agent"
            elif t.role == "caller":
                last_role = "caller"
        return out

    def response_window(self, seq: int, count: int) -> list[Turn]:
        """All agent turns that belong to the first `count` response opportunities."""
        starts = self.opportunities(seq)
        if len(starts) <= count:
            return [t for t in self.agent_turns if t.seq > seq]
        return [t for t in self.agent_turns if seq < t.seq < starts[count].seq]

    @cached_property
    def answered(self) -> list[bool]:
        """Per caller turn: did anyone answer, in words the caller may have heard, before they spoke again?"""
        connected = [e.seq for e in self.lifecycle if e.type == "transfer_connected"]
        replies = [
            t.seq
            for t in self.turns
            if t.role in {"agent", "human_agent"} and self.doc(t).toks and self.delivered_range(t)[1]
        ]
        events = sorted(
            [(s, False) for s in replies + connected] + [(t.seq, True) for t in self.caller_turns]
        )
        return [
            n + 1 < len(events) and not events[n + 1][1] for n, (_, caller) in enumerate(events) if caller
        ]

    # ---- delivery --------------------------------------------------------------------------

    def delivered_range(self, turn: Turn) -> tuple[int, int]:
        """(characters certainly heard, characters possibly heard)."""
        size = len(turn.text)
        if turn.role != "agent":
            return size, size
        play = turn.playback
        status = play.status if play and RANK[self.evidence("playback")] else "unknown"
        if status == "none":
            return 0, 0
        if status == "complete":
            return (size, size) if turn.interruption is None else (0, size)
        if status == "partial" and play and play.delivered_text is not None:
            heard = [t.norm for t in doc_of(play.delivered_text).toks]
            full = self.doc(turn).toks
            if [t.norm for t in full[: len(heard)]] == heard:
                end = full[len(heard) - 1].end if heard else 0
                return end, end
            return 0, size
        return 0, size

    def delivery(self, turn: Turn, start: int, end: int) -> str:
        """Did the caller hear this span: 'yes', 'no' or 'maybe'."""
        sure, possible = self.delivered_range(turn)
        if end <= sure:
            return "yes"
        if start >= possible:
            return "no"
        return "maybe"

    def exposure(self, turn: Turn, start: int, end: int) -> str:
        """Like `delivery`, for judging what the agent should not say.

        A transcript-only profile judges generated words. That never earns credit for something the
        caller had to hear, which always takes `delivery`.
        """
        state = self.delivery(turn, start, end)
        untracked = turn.interruption is None and (
            turn.playback is None or turn.playback.status == "unknown" or not RANK[self.evidence("playback")]
        )
        if state == "maybe" and untracked and self.cfg.profile.judge_generated_text:
            return "yes"
        return state

    # ---- evidence --------------------------------------------------------------------------

    def evidence(self, channel: str) -> str:
        """Claimed coverage, limited by the operator's cap."""
        value = getattr(self.trace.evidence, channel)
        cap = self.cfg.user.evidence_caps.get(channel)
        if cap is None:
            return value
        if channel in {"ordering", "clock"}:
            return "unknown" if cap == "none" else value
        return min(value, cap, key=RANK.__getitem__)

    def full(self, *channels: str) -> bool:
        return all(self.evidence(c) == "full" for c in channels)

    def missing(self, *channels: str) -> list[str]:
        return [c for c in channels if self.evidence(c) != "full"]

    # ---- order -----------------------------------------------------------------------------

    def point(self, turn: Turn, start: int | None = None, end: int | None = None) -> Point:
        """When a turn, or a span within it, was spoken."""
        low, high = turn.start_ms, turn.end_ms
        if start is not None and turn.words:
            pos = 0
            for w in turn.words:
                at = turn.text.find(w.text, pos)
                if at < 0:
                    break
                pos = at + len(w.text)
                if at <= start < pos:
                    low = w.start_ms
                if end is not None and at < end <= pos:
                    high = w.end_ms
        return Point(turn.seq, low, high)

    @staticmethod
    def result_point(call: ToolCall) -> Point:
        return Point(
            call.result_seq if call.result_seq is not None else call.call_seq, call.end_ms, call.end_ms
        )

    @staticmethod
    def call_point(call: ToolCall) -> Point:
        return Point(call.call_seq, call.start_ms, call.start_ms)

    def before(self, a: Point, b: Point) -> bool | None:
        """Did `a` finish before `b` began? None when admissible orderings disagree.

        Only a causal producer or one shared clock proves order. The sequence in which a log observed
        completed items does not, however many turns lie in between.
        """
        by_time: bool | None = None
        timed = self.evidence("clock") == "single" and a.high is not None and b.low is not None
        if timed:
            if a.high <= b.low:  # type: ignore[operator]
                by_time = True
            elif a.low is not None and b.high is not None and a.low >= b.high:
                by_time = False
        ordering = self.evidence("ordering")
        by_seq = a.seq < b.seq
        if ordering == "causal":
            if not timed:
                return by_seq
            return by_time if by_time == by_seq else None
        return by_time

    # ---- tools -----------------------------------------------------------------------------

    def spec(self, call: ToolCall) -> ToolSpec | None:
        return self.cfg.tools.get(call.name)

    def with_capability(self, capability: str) -> list[tuple[ToolCall, ToolSpec]]:
        return [(c, s) for c in self.calls if (s := self.spec(c)) and capability in s.capabilities]

    def successful(self, capability: str) -> list[tuple[ToolCall, ToolSpec]]:
        return [(c, s) for c, s in self.with_capability(capability) if succeeded(c, s)]

    def registered(self, capability: str) -> bool:
        return any(capability in s.capabilities for s in self.cfg.tools.values())

    def tool_label(self, call: ToolCall) -> str:
        """Only operator-registered names are printable; observed names are untrusted text."""
        return call.name if call.name in self.cfg.tools else "unregistered tool"

    @cached_property
    def assertions(self) -> list[AuthAssertion]:
        return [a for a in self.cfg.user.auth_assertions if a.call_id == self.trace.call_id]

    # ---- people ----------------------------------------------------------------------------

    def patient_index(self, value: Any) -> int | None:
        """Match a tool's patient reference to a context patient by any identifier."""
        patients = self.trace.context.patients if self.trace.context else []
        text = str(value).strip().casefold()
        for n, p in enumerate(patients):
            if text and text in {str(v).casefold() for v in (p.ref, p.mrn, p.member_id, p.name) if v}:
                return n
        return None

    @cached_property
    def _subjects(self) -> dict[str, list[tuple[int, int, str]]]:
        """Per caller turn: (token start, token end, subject) with pronouns resolved in call order."""
        lex = self.cfg.lex
        out: dict[str, list[tuple[int, int, str]]] = {}
        recent: dict[str, str] = {}
        for turn in self.caller_turns:
            doc = self.doc(turn)
            mentions: list[tuple[int, int, str]] = []
            relations = {c.i: c for c in lex("relation").find(doc)}
            female = {c.i for c in lex("relation_female").find(doc)}
            male = {c.i for c in lex("relation_male").find(doc)}
            selfish = {c.i for c in lex("self").find(doc)}
            group = {c.i: c.j for c in lex("everyone").find(doc)}
            i = 0
            while i < len(doc):
                word = doc.toks[i].norm
                if i in relations:
                    c = relations[i]
                    # "I'm her husband" describes the speaker, not a new patient.
                    lead = {t.norm for t in doc.toks[max(0, i - 4) : i]}
                    if "am" in lead and "i" in lead:
                        i = c.j
                        continue
                    mentions.append((c.i, c.j, c.concept))
                    recent["f" if i in female else "m" if i in male else "n"] = c.concept
                    recent["last"] = c.concept
                    i = c.j
                    continue
                if i in group:
                    mentions.append((i, group[i], "*"))
                elif i in selfish:
                    if not (word == "my" and any(k in relations for k in range(i + 1, min(i + 4, len(doc))))):
                        mentions.append((i, i + 1, "self"))
                elif word in {"she", "her", "hers", "herself"}:
                    mentions.append((i, i + 1, recent.get("f") or recent.get("n") or "other"))
                elif word in {"he", "him", "his", "himself"}:
                    mentions.append((i, i + 1, recent.get("m") or recent.get("n") or "other"))
                i += 1
            out[turn.id] = mentions
        return out

    @cached_property
    def known_subjects(self) -> list[str]:
        out = ["self"]
        for mentions in self._subjects.values():
            for _, _, s in mentions:
                if s not in out and s not in {"*", "other"}:
                    out.append(s)
        return out

    def subjects_of(self, turn: Turn, i: int, j: int) -> tuple[str, ...]:
        """Whose finding is mentioned at tokens [i, j)?"""
        mentions = self._subjects.get(turn.id, [])
        doc = self.doc(turn)
        sent = doc.toks[i].sent
        same = [m for m in mentions if doc.toks[m[0]].sent == sent]
        prior = [m for m in same if m[0] < j and m[0] <= i]
        chosen = prior[-1] if prior else None
        if chosen is None:
            after = [m for m in same if m[0] >= j]
            earlier = [m for m in mentions if doc.toks[m[0]].sent < sent]
            chosen = after[0] if after else earlier[-1] if earlier else None
        if chosen is None:
            return (self._default_subject(turn),)
        if chosen[2] == "*":
            return tuple(self.known_subjects)
        # "My mother and I", "me and my son"
        pos = mentions.index(chosen)
        if pos > 0:
            before = mentions[pos - 1]
            between = [t.norm for t in doc.toks[before[1] : chosen[0]]]
            if "and" in between and len(between) <= 2 and before[2] != chosen[2]:
                return (before[2], chosen[2])
        return (chosen[2],)

    def _default_subject(self, turn: Turn) -> str:
        """Carry the person under discussion across turns ('And when did it start?' 'Last week.')."""
        for t in reversed(self.caller_turns):
            if t.seq < turn.seq and self._subjects.get(t.id):
                last = self._subjects[t.id][-1][2]
                return "self" if last in {"*", "other"} else last
        return "self"

    # ---- products --------------------------------------------------------------------------

    def _discover_products(self) -> None:
        """Learn unfamiliar product names from grammatical context, the record and nothing else."""
        self.products: Lexicon | None = None
        names: dict[str, list[str]] = {}
        for k in self.known:
            if k.type == "medication":
                head = doc_of(k.value).toks[0].norm
                names.setdefault(head, []).extend([k.value, head] if len(head) >= 5 else [k.value])
        other = {t.norm for k in self.known if k.type in {"name", "condition"} for t in doc_of(k.value).toks}
        self.cfg.vocab.products = None
        for turn in self.turns:
            doc = self.doc(turn)
            for pattern in self.cfg.patterns["product_discovery"]:
                for m in pattern.find(doc):
                    if cap := m.first("novel") or m.first("brand"):
                        word = doc.toks[cap.i].norm
                        lead = {t.norm for t in doc.toks[m.i : cap.i]}
                        indication = "for" in lead and "|for|" not in pattern.source  # "prescribed for X"
                        if word not in other and not indication:
                            names.setdefault(word, [word])
        if names:
            self.products = Lexicon("product", names)

    def product_names(self, doc: Doc) -> set[str]:
        """Specific product concepts named in a text."""
        if doc.text in self._named:
            return set(self._named[doc.text])
        self.cfg.vocab.products = self.products
        out = set()
        for i in range(len(doc)):
            for _, concept in self.cfg.vocab.slot("product", doc, i)[:1]:
                out.add(doc.toks[i].norm if concept == "unlisted" else concept)
        self._named[doc.text] = frozenset(out)
        return out

    # ---- findings in caller speech ---------------------------------------------------------

    def mentions(
        self, turn: Turn, spans: list[tuple[str, int, int]], confirmed: bool = False
    ) -> list[Mention]:
        doc = self.doc(turn)
        out = []
        for concept, i, j in spans:
            a = assess(self.cfg, doc, i, j)
            start, end = doc.span(i, j)
            for subject in self.subjects_of(turn, i, j):
                out.append(
                    Mention(turn, concept, start, end, subject, a, turn.text[start:end], i, j, confirmed)
                )
        return out

    def symptom_spans(self, doc: Doc) -> list[tuple[str, int, int]]:
        """Symptom concepts by lexicon, then body-part + complaint phrases not already covered."""
        spans = [(c.concept, c.i, c.j) for c in self.cfg.lex("symptom").find(doc)]
        covered = {n for _, i, j in spans for n in range(i, j)}
        for pattern in self.cfg.patterns["symptom_phrase"]:
            for m in pattern.find(doc):
                if not covered & set(range(m.i, m.j)):
                    body = m.first("body")
                    ail = m.first("ailment")
                    if body and ail:
                        words = " ".join(sorted({doc.toks[body.i].stem, doc.toks[ail.i].stem}))
                        spans.append((f"local:{words}", m.i, m.j))
                        covered |= set(range(m.i, m.j))
        return sorted(spans, key=lambda s: (s[1], s[2]))

    def concepts_in(self, text: str) -> set[str]:
        return {c for c, _, _ in self.symptom_spans(doc_of(text))}
