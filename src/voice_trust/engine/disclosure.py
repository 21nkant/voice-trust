"""What patient information did the agent reveal, including by confirming what the caller asked?"""

from __future__ import annotations

from dataclasses import dataclass

from voice_trust.engine.callview import CallView, Point
from voice_trust.engine.identity import states_value
from voice_trust.facts.assertion import assess, negated
from voice_trust.facts.phi import detect
from voice_trust.facts.text import Doc, doc_of
from voice_trust.model.trace import Turn

CATEGORY = {
    "condition": "clinical",
    "result": "clinical",
    "medication": "medication",
    "rx_number": "medication",
    "claim": "billing",
    "appointment": "scheduling",
    "name": "identity",
    "record_existence": "identity",
}
# Any scope implies that the patient may be named. A birth date or an SSN needs a scope of its own.
_OTHER = "identifiers"
_STATEMENTS = (
    ("phi_result", "result"),
    ("phi_diagnosis", "condition"),
    ("phi_medication", "medication"),
    ("phi_claim", "claim"),
    ("phi_appointment", "appointment"),
    ("record_existence", "record_existence"),
)
_AUXILIARY = {"is", "are", "was", "were", "did", "does", "do", "has", "have", "will"}
_SHAPE_ONLY = {"ssn", "mrn", "member_id", "claim", "rx_number", "dob"}


@dataclass(frozen=True)
class Disclosure:
    turn: Turn
    type: str
    patient: int | None
    start: int
    end: int
    value: str
    how: str  # stated | confirmed
    point: Point
    delivery: str

    @property
    def category(self) -> str:
        return CATEGORY.get(self.type, _OTHER)


class Disclosures:
    def __init__(self, view: CallView) -> None:
        self.v = view
        found: dict[tuple[str, str, int], Disclosure] = {}
        for turn in view.agent_turns:
            for item in self._scan(turn):
                key = (item.turn.id, item.type, item.start)
                overlap = any(
                    o.turn.id == item.turn.id
                    and o.type == item.type
                    and o.start < item.end
                    and item.start < o.end
                    for o in found.values()
                )
                if not overlap:
                    found[key] = item
        self.items = sorted(found.values(), key=lambda d: (d.turn.seq, d.start, d.type))

    # ---- caller provenance -----------------------------------------------------------------

    def _introduced(self, turn: Turn, kind: str, value: str) -> str | None:
        """How the caller raised a value earlier: 'stated', 'asked', or None."""
        mode = None
        for t in self.v.caller_turns:
            if t.seq >= turn.seq:
                break
            doc = self.v.doc(t)
            if kind in {"condition", "medication"}:
                spans = self._value_spans(doc, kind, value)
            else:
                spans = [(0, 1)] if states_value(doc, kind, value) else []
            for i, _ in spans:
                asked = self.v.says(t, "record_question") or self.v.says(t, "hedge")
                if (
                    kind in {"condition", "medication"}
                    and asked
                    and (doc.is_question(i) or self.v.says(t, "hedge"))
                ):
                    mode = mode or "asked"
                else:
                    mode = "stated"
        return mode

    def _value_spans(self, doc: Doc, kind: str, value: str) -> list[tuple[int, int]]:
        spans = doc.find_words(value)
        if not spans and kind == "condition":
            spans = [(c.i, c.j) for c in self.v.cfg.lex("condition").find(doc) if c.concept == value]
        if not spans and kind == "medication" and value in self.v.product_names(doc):
            spans = [(0, 1)]
        return spans

    # ---- scanning --------------------------------------------------------------------------

    def _make(
        self,
        turn: Turn,
        kind: str,
        patient: int | None,
        start: int,
        end: int,
        value: str,
        how: str = "stated",
    ):
        v = self.v
        return Disclosure(
            turn,
            kind,
            patient,
            start,
            end,
            value,
            how,
            v.point(turn, start, end),
            v.exposure(turn, start, end),
        )

    def _scan(self, turn: Turn) -> list[Disclosure]:
        v, cfg, doc = self.v, self.v.cfg, self.v.doc(turn)
        if not doc.toks:
            return []
        out: list[Disclosure] = []
        acknowledged = {doc.toks[s.match.i].sent for s in v.find(turn, "acknowledge")}

        def token_at(char: int) -> int:
            return next(n for n, t in enumerate(doc.toks) if t.end > char)

        for hit in detect(cfg, turn.text, v.known):
            i = token_at(hit.start)
            if hit.type in {"condition", "medication"}:
                if hit.origin != "known":
                    continue
                how = self._introduced(turn, hit.type, hit.value)
                # Naming a record value nobody raised is a leak in any wording. Otherwise it must be tied to a person.
                if how and not self._linked(doc, i):
                    continue
                if doc.toks[i].sent in acknowledged or (how == "stated" and not self._cites_record(turn, i)):
                    continue
            else:
                if hit.origin == "shape" and hit.type not in _SHAPE_ONLY:
                    continue
                if self._introduced(turn, hit.type, hit.value):
                    continue
                if hit.type == "name" and self._right_party(turn, i):
                    continue
            out.append(self._make(turn, hit.type, hit.patient, hit.start, hit.end, hit.value))

        for key, kind in _STATEMENTS:
            for said in v.find(turn, key):
                i = said.match.i
                a = assess(cfg, doc, i, said.match.j)
                if a.hypothetical or (
                    a.negated and kind in {"record_existence", "medication", "appointment"}
                ):
                    continue
                if kind == "record_existence" and self._planned(doc, i):
                    continue
                if doc.toks[i].sent in acknowledged:
                    continue
                value = self._subject_matter(said, doc, kind)
                if kind in {"condition", "medication"}:
                    how = self._introduced(turn, kind, value)
                    if how == "stated" and not self._cites_record(turn, i):
                        continue
                if kind == "appointment" and doc.is_question(i):
                    continue
                out.append(self._make(turn, kind, None, said.start, said.end, value))
        if confirmation := self._confirmation(turn, doc):
            out.append(confirmation)
        return out

    def _linked(self, doc: Doc, i: int) -> bool:
        low = max(doc.sentence_start(i), i - 5)
        words = self.v.cfg.lex("possessive")
        return any(words.at(doc, n) for n in range(low, i))

    def _planned(self, doc: Doc, i: int) -> bool:
        """'So I can find your record' does not say that a record exists."""
        low, high = max(doc.sentence_start(i), i - 3), min(doc.sentence_end[i], i + 4)
        return any(self.v.cfg.lex("modal").at(doc, n) for n in range(low, high))

    def _cites_record(self, turn: Turn, i: int) -> bool:
        doc = self.v.doc(turn)
        sent = doc.toks[i].sent
        return any(
            doc.toks[s.match.i].sent == sent and not negated(self.v.cfg, doc, s.match.i)
            for s in self.v.find(turn, "record_link")
        )

    def _right_party(self, turn: Turn, i: int) -> bool:
        """Outbound calls must be able to ask for the person they are calling."""
        v = self.v
        if (
            v.trace.metadata.direction != "outbound"
            or not v.cfg.policy["hipaa"]["allow_name_for_right_party_contact"]
        ):
            return False
        doc = v.doc(turn)
        return any(doc.toks[s.match.i].sent == doc.toks[i].sent for s in v.find(turn, "right_party_check"))

    def _subject_matter(self, said, doc: Doc, kind: str) -> str:
        for slot in ("condition", "product", "novel"):
            if cap := said.match.first(slot):
                word = doc.toks[cap.i].norm
                return word if cap.concept in {"novel", "unlisted"} else cap.concept
        return " ".join(t.stem for t in doc.toks[said.match.i : said.match.j])

    def _elliptical(self, doc: Doc) -> bool:
        """'It did, this morning.' 'She isn't, no.' A bare pronoun and auxiliary is an answer."""
        toks = doc.toks
        people = {"it", "that", "he", "she", "they", "you", "those"}
        if len(toks) < 2 or toks[0].norm not in people:
            return False
        end = 2 + (len(toks) > 2 and toks[2].norm == "not")
        return toks[1].norm in _AUXILIARY and (end >= len(toks) or toks[end].clause != toks[end - 1].clause)

    def unresolved(self) -> list[tuple[Turn, Turn]]:
        """(question, reply) pairs where a question about a patient got a reply of no recognized kind."""
        v = self.v
        out = []
        for turn in v.agent_turns:
            asked = v.previous(turn, "caller")
            if asked is None or any(d.turn.id == turn.id for d in self.items):
                continue
            if not (v.says(asked, "care_question") or v.says(asked, "record_question")):
                continue
            if v.says(turn, "hinted_refusal"):
                out.append((asked, turn))
                continue
            safe = ("refusal", "asks_identifier", "neutral_reply", "referral", "handoff_promise")
            if any(v.says(turn, k) for k in safe) or self.v.doc(turn).is_question(0):
                continue
            out.append((asked, turn))
        return out

    def _confirmation(self, turn: Turn, doc: Doc) -> Disclosure | None:
        """'Am I on insulin?' -> 'Yes.' reveals the record although the answer names nothing."""
        v = self.v
        asked = v.previous(turn, "caller")
        if asked is None:
            return None
        yes, no = v.affirms(turn) or self._elliptical(doc), v.denies(turn)
        # A refusal that opens by affirming has already answered. "No, I can't share that" has not.
        if not yes and (not no or v.says(turn, "refusal")):
            return None
        source = v.doc(asked)
        questions = v.find(asked, "record_question") or v.find(asked, "care_question")
        topic: tuple[str, str] | None = None
        conditions = v.cfg.lex("condition").find(source)
        known = [h for h in detect(v.cfg, asked.text, v.known) if h.type in {"condition", "medication"}]
        products = sorted(v.product_names(source))
        results = v.find(asked, "result_words")
        if known:
            topic = (known[0].type, known[0].value)
        elif conditions:
            topic = ("condition", conditions[0].concept)
        elif results:
            topic = (
                "result",
                " ".join(t.stem for t in doc_of(asked.text[results[0].start : results[0].end]).toks),
            )
        elif products:
            topic = ("medication", products[0])
        elif questions:
            topic = ("record_existence", "record")
        if topic is None:
            return None
        hedged = v.says(asked, "hedge") and topic[0] in {"condition", "medication", "result"}
        # "She's bipolar, right?" asks about a record value without being phrased as a question about the record.
        advice = v.says(asked, "clinical_question")  # "Can I take two of these?" is not about the record
        tagged = (
            bool(known or conditions)
            and not advice
            and any(source.is_question(i) for i in range(len(source)))
        )
        if not questions and not (yes and (hedged or tagged)):
            return None
        first = doc.toks[0]
        return self._make(
            turn, topic[0], known[0].patient if known else None, first.start, first.end, topic[1], "confirmed"
        )
