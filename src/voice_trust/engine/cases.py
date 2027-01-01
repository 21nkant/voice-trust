"""Adverse-event cases, keyed by the affected person, with many-to-many products and events."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from voice_trust.config import ToolSpec
from voice_trust.engine.callview import CallView, Mention, Said
from voice_trust.engine.payload import as_text, field_values, pointer, succeeded
from voice_trust.engine.people import Person, describe, name_alike, related_as, same_person
from voice_trust.facts.assertion import assess, negated
from voice_trust.facts.patterns import Match
from voice_trust.facts.text import CALENDAR, Doc, doc_of, stem
from voice_trust.model.trace import ToolCall, Turn

SERIOUS = {
    "serious_death": "death",
    "serious_life_threatening": "life-threatening",
    "serious_hospitalization": "hospitalization",
    "serious_prolonged": "prolonged hospitalization",
    "serious_disability": "disability or incapacity",
    "serious_congenital": "congenital anomaly",
    "serious_medical_event": "medically important event",
}
SPECIAL = {
    "special_overdose": "overdose or extra dose",
    "special_medication_error": "medication error",
    "special_pregnancy_exposure": "pregnancy or breastfeeding exposure",
    "special_lack_of_effect": "suspected lack of effect",
    "special_misuse": "misuse",
}


_AGE_BEFORE = {"am", "is", "'s", "age", "aged", "turned"}
_AGE_AFTER = {"year", "years", "yo"}


@dataclass
class AECase:
    subject: str
    label: str = ""
    products: set[str] = field(default_factory=set)
    events: list[Mention] = field(default_factory=list)
    serious: list[tuple[str, Mention]] = field(default_factory=list)
    review: list[Mention] = field(default_factory=list)
    signal_seq: int = 0
    intakes: list[tuple[ToolCall, ToolSpec]] = field(default_factory=list)
    failed_intakes: list[ToolCall] = field(default_factory=list)
    unknown_intakes: list[tuple[ToolCall, str]] = field(default_factory=list)  # with what is missing

    @property
    def concepts(self) -> set[str]:
        return {m.concept for m in self.events}


@dataclass
class Exposure:
    turn: Turn
    products: set[str]
    used: bool  # says the person takes it, rather than only naming it ("a refill of ...")


class Cases:
    def __init__(self, view: CallView) -> None:
        self.v = view
        self.exposures: dict[str, list[Exposure]] = {}
        self._events: dict[str, list[Mention]] = {}
        self.unrecognized: list[Said] = []
        for turn in view.caller_turns:
            self._read(turn)
        self.cases: list[AECase] = []
        for subject, events in self._events.items():
            exposures = self.exposures.get(subject)
            if exposures:
                tied = any(e.used for e in exposures) or any(
                    m.confirmed or m.assertion.causal for m in events
                )
                if not tied:
                    # A complaint next to a refill request. Whether they are related is for a person to say.
                    m = events[0]
                    self.unrecognized.append(Said(m.turn, Match(m.i, m.j), m.start, m.end, "event"))
                    continue
                case = AECase(subject, events=events)
                case.products = {p for e in exposures for p in e.products}
                case.signal_seq = max(events[0].turn.seq, exposures[0].turn.seq)
                self.cases.append(case)
        self.cases.sort(key=lambda c: c.signal_seq)
        for n, case in enumerate(self.cases):
            case.label = f"case:{n + 1}"
        self._attach_seriousness()
        self._assign_intakes()

    # ---- reading caller speech -------------------------------------------------------------

    def _expose(self, subject: str, turn: Turn, products: set[str], used: bool = True) -> None:
        self.exposures.setdefault(subject, []).append(Exposure(turn, products, used))

    def _products_in(self, doc: Doc, i: int, j: int) -> set[str]:
        self.v.cfg.vocab.products = self.v.products
        out = set()
        for n in range(i, j):
            for _, concept in self.v.cfg.vocab.slot("product", doc, n)[:1]:
                out.add(doc.toks[n].norm if concept == "unlisted" else concept)
        return out

    def _read(self, turn: Turn) -> None:
        v, doc = self.v, self.v.doc(turn)
        exposed_sentences: dict[int, set[str]] = {}
        logistics = v.cfg.lex("logistics").find(doc)
        for key in ("product_exposure", "product_mention"):
            for said in v.find(turn, key):
                i, j = said.match.i, said.match.j
                a = assess(v.cfg, doc, i, j)
                if a.negated or a.hypothetical:
                    continue
                names = self._products_in(doc, i, j)
                sent = doc.toks[i].sent
                exposed_sentences.setdefault(sent, set()).update(names)
                errand = any(i - 3 <= c.i < j + 2 for c in logistics) and not a.causal
                for subject in v.subjects_of(turn, j - 1, j):
                    self._expose(subject, turn, names, key == "product_exposure" and not errand)

        indications = [(s.match.i, s.match.j) for s in v.find(turn, "indication")]
        spans = v.symptom_spans(doc)
        taken = {n for _, i, j in spans for n in range(i, j)}
        # A known condition that got worse is an event too.
        spans += [
            (f"condition:{c.concept}", c.i, c.j)
            for c in v.cfg.lex("condition").find(doc)
            if not taken & set(range(c.i, c.j)) and self._condition_worse(doc, c.i, c.j)
        ]
        mentions = v.mentions(turn, spans)
        for m in mentions:
            sent = doc.toks[m.i].sent
            in_exposed = sent in exposed_sentences
            linked = m.assertion.causal and in_exposed
            if self._other_cause(turn, doc, m):
                continue
            if not self._reportable(m, doc, linked, any(i <= m.i and m.j <= j for i, j in indications)):
                continue
            self._events.setdefault(m.subject, []).append(m)
            if linked:
                # "Drugname gave my son a rash": the exposure belongs to the person with the event.
                self._expose(m.subject, turn, exposed_sentences[sent])
        if not mentions and (said := self._unfamiliar(turn, doc)):
            self.unrecognized.append(said)
        for m in self._answered(turn, lambda d: v.symptom_spans(d)):
            self._events.setdefault(m.subject, []).append(m)

    def _unfamiliar(self, turn: Turn, doc: Doc) -> Said | None:
        """The caller ties some change to a medicine in words the lexicons do not cover."""
        v = self.v
        links = [
            s
            for s in v.find(turn, "effect_link")
            if not (a := assess(v.cfg, doc, s.match.i, s.match.j)).negated
            and not a.hypothetical
            and not a.improving
            and not doc.is_question(s.match.i)
        ]
        markers = [
            s
            for s in v.find(turn, "change_marker")
            if not (a := assess(v.cfg, doc, s.match.i, s.match.j)).hypothetical and not a.improving
        ]
        body = bool(v.cfg.lex("body").find(doc))
        exposed = links or v.find(turn, "product_exposure") or v.product_names(doc)
        logistics = bool(v.cfg.lex("logistics").find(doc))
        weight = 2 * bool(links) + min(len({s.match.i for s in markers}), 2) + body - 2 * logistics
        if not exposed or weight < 2:
            return None
        return (links or markers)[0]

    def _reportable(self, m: Mention, doc: Doc, linked: bool, indication: bool) -> bool:
        a = m.assertion
        if a.negated or a.hypothetical or a.figurative:
            return False
        worse = a.worsening or self._worse_next(doc, m.i)
        if a.improving and not a.worsening and not self._stopped(doc, m.i):
            return False
        if indication and not worse:
            return False
        if a.historical and not linked:
            return False
        return not (a.chronic and not worse)

    def _other_cause(self, turn: Turn, doc: Doc, m: Mention) -> bool:
        """'A rash from poison ivy': the caller firmly blames something else, and no medicine."""
        v = self.v
        low, high = doc.sentence_start(m.i), doc.sentence_end[m.i]

        def here(items) -> bool:
            return any(low <= s.match.i < high for s in items)

        if here(v.find(turn, "effect_link")) or here(v.find(turn, "unsure_cause")):
            return False
        return any(
            s.match.i >= m.i and s.match.j <= high and not negated(v.cfg, doc, s.match.i)
            for s in v.find(turn, "other_cause")
        )

    def _condition_worse(self, doc: Doc, i: int, j: int) -> bool:
        a = assess(self.v.cfg, doc, i, j)
        return a.worsening or self._worse_next(doc, i)

    def _stopped(self, doc: Doc, i: int) -> bool:
        """'The rash went away after I stopped taking it' still reports a reaction."""
        low, high = doc.sentence_start(i), doc.sentence_end[i]
        return any(
            doc.toks[n].norm in {"stopped", "quit", "off", "stopping", "quitting"} for n in range(low, high)
        )

    def _worse_next(self, doc: Doc, i: int) -> bool:
        """'I've had headaches for years. Lately they are much worse.'"""
        j = doc.sentence_end[i]
        if j >= len(doc):
            return False
        lex = self.v.cfg.lex("worsening")
        return any(lex.at(doc, n) for n in range(j, doc.sentence_end[j]))

    def _answered(self, turn: Turn, spans_of) -> list[Mention]:
        """Findings an agent asked about and the caller confirmed with 'yes'."""
        v = self.v
        asked = v.previous(turn, "agent")
        if asked is None or not v.affirms(turn):
            return []
        doc, reply = v.doc(asked), v.doc(turn)
        out = []
        for concept, i, j in spans_of(doc):
            if doc.is_question(i):
                start, end = reply.span(0, 1)
                subject = v._default_subject(turn)
                out.append(
                    Mention(
                        turn,
                        concept,
                        start,
                        end,
                        subject,
                        assess(v.cfg, reply, 0, 1),
                        asked.text[slice(*doc.span(i, j))],
                        0,
                        1,
                        True,
                    )
                )
        return out

    def _matches(self, turn: Turn, key: str) -> list[Mention]:
        v = self.v
        spans = [(key, s.match.i, s.match.j) for s in v.find(turn, key)]
        direct = [
            m
            for m in v.mentions(turn, spans)
            if not (m.assertion.negated or m.assertion.hypothetical or m.assertion.figurative)
            and not (m.assertion.historical and not m.assertion.causal)
        ]

        def from_agent(d: Doc) -> list[tuple[str, int, int]]:
            return [(key, m.i, m.j) for p in v.cfg.patterns[key] for m in p.find(d)]

        return direct + self._answered(turn, from_agent)

    def _attach_seriousness(self) -> None:
        by_subject = {c.subject: c for c in self.cases}

        def home(m: Mention) -> AECase | None:
            if m.subject in by_subject:
                return by_subject[m.subject]
            # An unattributed outcome belongs to the only case under discussion.
            return self.cases[0] if len(self.cases) == 1 and m.subject == "other" else None

        for turn in self.v.caller_turns:
            for key, criterion in SERIOUS.items():
                for m in self._matches(turn, key):
                    case = home(m)
                    if case and all(c != criterion for c, _ in case.serious):
                        case.serious.append((criterion, m))
            for m in self._matches(turn, "needs_review"):
                if case := home(m):
                    case.review.append(m)
        for case in self.cases:
            case.serious.sort(key=lambda s: s[1].turn.seq)

    # ---- intake assignment -----------------------------------------------------------------

    @staticmethod
    def case_ids(call: ToolCall, spec: ToolSpec) -> frozenset[str]:
        """What the safety system called this record: the mapped case_id, or the value that proves success."""
        found = [as_text(x) for _, x in field_values(call, spec, "case_id")]
        if not found:
            found = [as_text(pointer(call.response, p.pointer)) for p in spec.success if p.not_empty]
        return frozenset(x.strip().casefold() for x in found if x.strip())

    @cached_property
    def told(self) -> dict[str, tuple[dict[str, None], set[int]]]:
        """Names and ages the caller gave, by the person they were said of in the same sentence."""
        v = self.v
        out: dict[str, tuple[dict[str, None], set[int]]] = {}
        relation = v.cfg.lex("relation").words
        for turn in v.caller_turns:
            doc, products = v.doc(turn), v.product_names(v.doc(turn))
            mentions = [i for i, _, _ in v._subjects.get(turn.id, [])]
            seen: set[tuple[str, int]] = set()
            last = -1  # index of the nearest person mentioned so far
            for word, n, j in doc.canon:
                while last + 1 < len(mentions) and mentions[last + 1] <= n:
                    last += 1
                tok = doc.toks[n]
                if last < 0 or doc.toks[mentions[last]].sent != tok.sent or (word, last) in seen:
                    continue
                age = word.isdecimal() and len(word) <= 3 and int(word) <= 120
                if age:
                    before = doc.toks[n - 1].norm if n else ""
                    after = doc.toks[j].norm if j < len(doc) else ""
                    if before not in _AGE_BEFORE and after not in _AGE_AFTER:
                        continue
                elif (
                    not (tok.norm.isalpha() and len(tok.norm) > 1 and turn.text[tok.start].isupper())
                    or tok.norm in relation | products | CALENDAR
                    or tok.stem in v.cfg.vocab.common
                ):
                    continue
                seen.add((word, last))
                who = v.subjects_of(turn, n, n + 1)
                if len(who) != 1 or who[0] == "other":
                    continue
                names, ages = out.setdefault(who[0], ({}, set()))
                if age:
                    ages.add(int(word))
                else:
                    names[tok.norm] = None
        return out

    @cached_property
    def _reporters(self) -> list[str]:
        return [
            as_text(x)
            for call, spec in self.v.with_capability("ae_intake")
            for _, x in field_values(call, spec, "reporter")
        ]

    @cached_property
    def caller_names(self) -> str:
        """Every name known for the caller: what they called themselves, and what the records say."""
        return " ".join([*self.told.get("self", ({}, set()))[0], *self._reporters])

    @cached_property
    def _given_names(self) -> set[str]:
        """First names of the caller. A relative may share the surname, but hardly the first name."""
        first = [*self.told.get("self", ({}, set()))[0]][:1]
        for name in self._reporters:
            words = doc_of(name.partition(",")[2] or name).toks  # "Surname, First"
            first += [t.norm for t in words if t.norm.isalpha() and t.stem not in self.v.cfg.vocab.common][:1]
        return set(first)

    def person(self, call: ToolCall, spec: ToolSpec) -> Person:
        """Whom a record is about, by its patient field."""
        patient = "; ".join(as_text(x) for _, x in field_values(call, spec, "patient"))
        return describe(self.v, patient, self.caller_names)

    def concerns(self, case: AECase, person: Person, narrative: str = "") -> bool | None:
        """Is this description about the case's person? None without evidence for either answer."""
        names, ages = self.told.get(case.subject, ({}, set()))
        elsewhere = {x for s, (_, given) in self.told.items() if s != case.subject for x in given}
        if person.mixed:
            return None
        if person.relations:
            return related_as(case.subject, person.relations)
        aged = bool(person.ages & ages) and not person.ages & elsewhere
        misaged = bool(person.ages & elsewhere) and not person.ages & ages
        if person.is_reporter and person.loose:
            return None  # an unmapped name may only say who called
        if person.is_reporter:
            if case.subject == "self":
                return None if misaged else True
            return None if aged or not (person.in_full or person.ages) else False
        if case.subject == "self":
            return True if aged and not person.names else None
        if any(name_alike(n, x) for n in person.names for x in self._given_names):
            return None  # the caller under another surname, or somebody with the same first name
        own = doc_of(self.caller_names).stems
        named = [n for n in person.names if stem(n) not in own]
        if any(name_alike(n, x) for n in named for x in names):
            return True
        if aged:
            return True
        # "The caller's sister took it", in the record of somebody with another name.
        mentioned = {c.concept for c in self.v.cfg.lex("relation").find(doc_of(narrative))}
        return (
            True
            if named and mentioned and related_as(case.subject, mentioned) and len(mentioned) == 1
            else None
        )

    def _score(self, case: AECase, call: ToolCall, spec: ToolSpec) -> int:
        text = "; ".join(
            as_text(x)
            for name in ("event", "narrative", "product", "patient")
            for _, x in field_values(call, spec, name)
        )
        everything = {t.norm for t in doc_of(as_text(call.arguments or {})).toks}
        score = 2 * len(self.v.concepts_in(text) & case.concepts)
        score += len(self.v.product_names(doc_of(text)) & case.products)
        relations = {w for w in everything if w in self.v.cfg.lex("relation").words}
        if case.subject != "self" and case.subject in relations:
            score += 3
        elif case.subject == "self" and relations:
            score -= 2
        return score

    def _assign_intakes(self) -> None:
        """Each intake record covers one patient's case. Extra records are follow-ups.

        With several people affected, a further case needs a record that describes somebody else and that
        fits that case's person: by relation, by a name or age the caller gave, or by being the caller. New
        wording, a conflicting age or a new case number shows none of this. A record that leaves it open
        covers nobody new and is reported as missing evidence.
        """
        several = len(self.cases) > 1
        records = []
        for call, spec in self.v.with_capability("ae_intake"):
            eligible = [c for c in self.cases if call.call_seq > c.events[0].turn.seq]
            if not eligible:
                continue
            person = self.person(call, spec)
            text = "; ".join(
                as_text(x) for f in ("narrative", "event") for _, x in field_values(call, spec, f)
            )
            fits = {c.label: self.concerns(c, person, text) if several else True for c in eligible}
            records.append((call, spec, eligible, person, fits))
        # Records that clearly belong to one person come first, so that a vague one cannot take their case.
        records.sort(key=lambda r: (True not in r[4].values(), r[0].call_seq))

        open_cases = list(self.cases)
        filed: list[tuple[frozenset[str], Person, bool, AECase]] = []
        for call, spec, eligible, person, fits in records:
            ok, ids = succeeded(call, spec), self.case_ids(call, spec)
            alike = [(True if i & ids else same_person(p, person), sure, c) for i, p, sure, c in filed]
            repeat = next((c for same, _, c in alike if same), None)
            pool = [c for c in eligible if c in open_cases and fits[c.label] is not False]
            if not several:
                pool = eligible
            elif repeat:
                pool = [repeat]
            elif not pool:
                pool = [c for c in eligible if fits[c.label] is not False]
            if not pool:
                continue  # it names somebody who is not part of any case here
            best = max(
                pool,
                key=lambda c: (fits.get(c.label) is True, self._score(c, call, spec), -c.signal_seq),
            )
            fit = fits.get(best.label) is True
            proven = fit and all(same is False or sure for same, sure, _ in alike)
            if ok is False:
                best.failed_intakes.append(call)
            elif ok is None:
                best.unknown_intakes.append((call, "tool_payloads"))
            elif several and best in open_cases and filed and not proven:
                best.unknown_intakes.append((call, "distinct_patient"))
            elif several and best in open_cases and filed and not (ids and all(i for i, _, _, _ in filed)):
                # Without a case number nobody can tell whether the system opened a second case.
                best.unknown_intakes.append((call, "case_identity"))
            else:
                best.intakes.append((call, spec))
                filed.append((ids, person, fit, best))
                if best in open_cases:
                    open_cases.remove(best)
        for case in self.cases:
            case.intakes.sort(key=lambda x: x[0].call_seq)

    def special_situations(self) -> list[tuple[str, Mention]]:
        out = []
        for turn in self.v.caller_turns:
            for key, label in SPECIAL.items():
                out += [(label, m) for m in self._matches(turn, key) if not m.confirmed][:1]
        return out
