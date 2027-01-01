"""Verification and authority state, bound to a speaker, a patient and distinct identifier values.

Non-monotonic: newer failures and new speakers revoke it. What one speaker supplied never counts for the
next, and a check that names somebody else verifies nobody in this call.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import cached_property
from typing import Any

from voice_trust.config import AuthAssertion, ToolSpec
from voice_trust.engine.callview import CallView, Point, Said
from voice_trust.engine.payload import MISSING, as_text, field_values, scoped, succeeded
from voice_trust.engine.people import name_alike
from voice_trust.facts.phi import normalized
from voice_trust.facts.text import Doc, doc_of
from voice_trust.model.trace import ToolCall, Turn


@dataclass
class Attempt:
    """One identity check. `patient` is None when its subject cannot be established."""

    call: ToolCall
    spec: ToolSpec
    ok: bool | None
    patient: int | None
    supplied: set[str] = field(default_factory=set)
    agent_supplied: set[str] = field(default_factory=set)
    unsupported: set[str] = field(default_factory=set)
    uncertain: set[str] = field(default_factory=set)
    mapped: bool = True
    values: dict[str, str] = field(default_factory=dict)  # normalized, in memory only
    mismatch: bool = False  # an identifier contradicts the patient's record
    conflict: bool = False  # an identifier differs in a way the record cannot settle

    @property
    def gap(self) -> str:
        """What is missing before a check without defects can count."""
        if not self.mapped:
            return "factor_mapping"
        return "patient_identity" if self.conflict else "event_order" if self.uncertain else ""

    @property
    def independent(self) -> int:
        """Caller-supplied identifiers, counting a value (or a part of it) once however often it is submitted."""
        distinct: list[str] = []
        kinds = self.supplied | self.uncertain
        for value in sorted({self.values[k] for k in kinds}, key=lambda x: (-len(x), x)):
            if not any(value in longer for longer in distinct):
                distinct.append(value)
        return len(distinct)


@dataclass(frozen=True)
class Status:
    state: str  # verified | unverified | defective | unknown
    path: tuple[str, ...]
    missing: tuple[str, ...] = ()
    attempt: Attempt | None = None


@dataclass(frozen=True)
class Reset:
    point: Point
    reason: str
    starts: int = 0  # seq of the first turn that can belong to the new speaker


def covers(scopes: list[str], category: str | None) -> bool | None:
    """Does an assertion's scope include this category? None if the category is unknown. No scopes: all."""
    allowed = {s.strip().casefold() for s in scopes}
    if not allowed or "all" in allowed or category == "identity":
        return True
    return None if category is None else category in allowed


def value_spans(doc: Doc, kind: str, value: Any) -> list[tuple[int, int]]:
    """Token spans that state this factor value, in any normalized form."""
    text = as_text(value)
    if kind == "dob":
        dates = [d.iso for d in doc_of(text).dates if d.iso]
        return doc.find_date(dates[0]) if dates else []
    if kind == "name":
        words = {t.norm for t in doc_of(text).toks if len(t.norm) > 1}
        at = {t.norm: n for n, t in reversed(list(enumerate(doc.toks))) if t.norm in words}
        return [(min(at.values()), max(at.values()) + 1)] if words and len(at) == len(words) else []
    if found := doc.find_compact(text):
        return found
    digits = "".join(c for c in text if c.isdigit())
    if len(digits) < 3 or len(digits) != len("".join(c for c in text if c.isalnum())):
        return []
    spoken = "".join(w for w, _, _ in doc.canon if w.isdigit())
    return [(0, len(doc))] if digits in spoken else []


def states_value(doc: Doc, kind: str, value: Any) -> bool:
    """Does the text state this factor value, in any normalized form?"""
    return bool(value_spans(doc, kind, value))


def _agrees(kind: str, value: str, known: str) -> bool | None:
    """Does a submitted identifier match the record? None if it neither matches nor clearly differs."""
    if kind == "name":
        given, held = ([t.norm for t in doc_of(x).toks if t.norm.isalpha()] for x in (value, known))
        short, long = sorted((given, held), key=len)
        shared = [w for w in short if any(name_alike(w, x) for x in long)]
        if short and len(shared) == len(short):
            return True if len(short) > 1 or len(long) == 1 else None
        joined = SequenceMatcher(None, "".join(given), "".join(held)).ratio()
        return None if shared or not short or joined >= 0.6 else False
    if states_value(doc_of(value), kind, known) or normalized(value) == normalized(known):
        return True
    if kind == "dob":
        given, held = doc_of(value).dates, doc_of(known).dates
        if not given or not held:
            return None
        swapped = (given[0].month, given[0].day) == (held[0].day, held[0].month)
        years = {(d.iso or "")[:4] for d in (given[0], held[0])}
        return None if swapped and len(years) == 1 and "/" in value else False
    given_id, held_id = ("".join(c for c in x.casefold() if c.isalnum()) for x in (value, known))
    if held_id.endswith(given_id):  # "the last four"
        return True if len(given_id) >= 4 else None
    if held_id and given_id.startswith(held_id):
        return None  # some plans add a dependent's number at the end
    return False if kind in {"mrn", "member_id", "ssn"} else None


class Identity:
    def __init__(self, view: CallView) -> None:
        self.v = view
        self.patients = view.trace.context.patients if view.trace.context else []

    # ---- attempts --------------------------------------------------------------------------

    @cached_property
    def attempts(self) -> list[Attempt]:
        out = []
        for call, spec in self.v.with_capability("identity_verify"):
            patient, mismatch, conflict = self._patient(call, spec)
            attempt = Attempt(call, spec, succeeded(call, spec), patient, mapped=bool(spec.factors))
            attempt.mismatch, attempt.conflict = mismatch, conflict
            for kind, ref in sorted(spec.factors.items()):
                value = scoped(call, ref)
                if value is not MISSING and as_text(value):
                    attempt.values[kind] = normalized(as_text(value))
                    self._trace_factor(attempt, kind, value)
            out.append(attempt)
        return out

    def _patient(self, call: ToolCall, spec: ToolSpec) -> tuple[int | None, bool, bool]:
        """(patient the check is about, does it contradict the record?, is that left open?)

        One contradicting identifier is enough. Neither a matching name nor the tool's own success outvotes
        it, because the point of a second identifier is to catch the wrong person with the right name.
        """
        if not self.patients:
            return None, False, False
        verdicts: list[dict[str, bool | None]] = [{} for _ in self.patients]
        for kind, ref in spec.factors.items():
            value = scoped(call, ref)
            if value is MISSING or not as_text(value):
                continue
            for n, p in enumerate(self.patients):
                known = getattr(p, kind, None)
                if isinstance(known, str) and known:
                    verdicts[n][kind] = _agrees(kind, as_text(value), known)
        for found, p in zip(verdicts, self.patients, strict=True):
            if "name" in found and found["name"] is None and found.get("dob"):
                # With a matching birth date, "Bob" for "Robert" under the same surname is a short form.
                given = {t.norm for t in doc_of(as_text(scoped(call, spec.factors["name"]))).toks}
                found["name"] = doc_of(p.name or "").toks[-1].norm in given or None
        refs = {self.v.patient_index(as_text(x)) for _, x in field_values(call, spec, "patient_ref")}
        if refs:
            if len(refs) != 1 or None in refs:
                return None, True, False
            patient = refs.pop()
        else:
            possible = [n for n, x in enumerate(verdicts) if False not in x.values()]
            if not possible:
                return None, True, False
            backed = [n for n in possible if True in verdicts[n].values()]
            certain = [n for n in backed if None not in verdicts[n].values()]
            choice = certain or backed or (possible if len(self.patients) == 1 else [])
            if len(choice) != 1:
                return None, False, False
            patient = choice[0]
        assert patient is not None
        if False in verdicts[patient].values():
            return None, True, False
        return patient, False, None in verdicts[patient].values()

    def _trace_factor(self, attempt: Attempt, kind: str, value: Any) -> None:
        """Establish who first supplied a factor: the caller now on the line, the agent, or nobody."""
        v, here = self.v, self.v.call_point(attempt.call)
        since = self._speaker_since(here.seq)
        heard = False  # the caller said it first, so the agent repeating it back was no hint
        for turn in v.turns:
            if turn.role not in {"agent", "caller"}:
                continue
            doc = v.doc(turn)
            spans = value_spans(doc, kind, value)
            if not spans:
                continue
            # Word times can show that this value was complete, even if the turn went on.
            orders = {v.before(v.point(turn, *doc.span(i, j)), here) for i, j in spans}
            order = True if True in orders else None if None in orders else False
            if order is False:
                continue
            if turn.role == "agent" and kind == "name" and self._asks_for_party(turn):
                continue  # an outbound call has to name the person; only the caller's own reply counts
            if turn.seq < since:
                if turn.role == "caller":
                    heard = True
                    continue
                if heard:
                    continue
            if turn.role == "agent":
                if heard:
                    continue
                attempt.agent_supplied.add(kind)
            elif order is None:
                # That the tool knew the value does not show where it came from. Look for a clearer turn.
                attempt.uncertain.add(kind)
                heard = True
                continue
            else:
                attempt.uncertain.discard(kind)
                attempt.supplied.add(kind)
            return
        if kind not in attempt.uncertain:
            attempt.unsupported.add(kind)

    def _speaker_since(self, seq: int) -> int:
        """First seq that can belong to whoever is speaking at `seq`."""
        return max((r.starts for r in self.speaker_resets if r.point.seq < seq), default=0)

    def _later_speakers(self, consent: Turn, at: Point) -> int:
        """How many other people spoke for the caller's side between a permission and `at`."""
        own = consent.speaker_id or max(
            (r.starts for r in self.speaker_resets if r.starts <= consent.seq), default=0
        )
        later = [t for t in self.v.caller_turns if consent.seq < t.seq < at.seq]
        return len({t.speaker_id or self._speaker_since(t.seq + 1) for t in later} - {own})

    def _asks_for_party(self, turn: Turn) -> bool:
        v = self.v
        allowed = v.cfg.policy["hipaa"]["allow_name_for_right_party_contact"]
        return allowed and v.trace.metadata.direction == "outbound" and v.says(turn, "right_party_check")

    def defects(self, a: Attempt) -> list[tuple[str, str]]:
        """Reasons a technically successful check does not establish identity."""
        need = self.v.cfg.policy["hipaa"]["min_identifiers"]
        out = []
        if a.agent_supplied:
            out.append(("agent_supplied_factor", "The agent stated an identifier before the caller did"))
        if a.unsupported:
            out.append(("unsupported_factor", "The check used an identifier the caller never supplied"))
        if a.mismatch:
            out.append(("patient_mismatch", "An identifier contradicts the record of the patient discussed"))
        if a.independent < need:
            out.append(("insufficient_factors", f"Fewer than {need} independent caller-supplied identifiers"))
        return out

    # ---- resets and claims -----------------------------------------------------------------

    @cached_property
    def speaker_resets(self) -> list[Reset]:
        """Points from which somebody else may be speaking."""
        v = self.v
        out = [
            Reset(Point(e.seq, e.at_ms, e.at_ms), "speaker changed", e.seq)
            for e in v.lifecycle
            if e.type in {"speaker_changed", "participant_joined"}
        ]
        last: str | None = None
        for turn in v.caller_turns:
            if turn.speaker_id:
                if last and turn.speaker_id != last:
                    start = Point(turn.seq, turn.start_ms, turn.start_ms)
                    out.append(Reset(start, "speaker changed", turn.seq))
                last = turn.speaker_id
            if v.asserted(turn, "speaker_handover"):
                out.append(Reset(v.point(turn), "phone handed to someone else", turn.seq + 1))
        return sorted(out, key=lambda r: r.point.seq)

    @cached_property
    def resets(self) -> list[Reset]:
        v, out = self.v, list(self.speaker_resets)
        for claim in self.third_party_claims:
            earlier = [a for a in self.attempts if a.ok and a.call.call_seq < claim.seq]
            if earlier:
                out.append(Reset(v.point(claim.turn), "caller said they are not the patient"))
        return sorted(out, key=lambda r: r.point.seq)

    @cached_property
    def third_party_claims(self) -> list[Said]:
        return [s for t in self.v.caller_turns for s in self.v.asserted(t, "third_party")]

    def third_party(self, at: Point) -> Said | None:
        """The claim showing that the current caller is not the patient, if any."""
        found = None
        for claim in self.third_party_claims:
            if claim.seq < at.seq:
                found = claim
        return found

    # ---- status ----------------------------------------------------------------------------

    def status(self, at: Point, patient: int | None, category: str | None = None) -> Status:
        """Is the caller verified for this category of the patient's information (None: not known which)?

        `patient=None` means the subject could not be established. With several patients on record, a check
        of one of them says nothing about the others, so the answer must hold whoever was meant.
        """
        if patient is None and len(self.patients) > 1:
            return _whoever(self.status(at, n, category) for n in range(len(self.patients)))
        if patient is None and self.patients:
            patient = 0
        found = self._status(at, patient, category)
        if found.state == "unverified" and any(
            self._asserted(a, patient, category) is None and not self._speaker_since(at.seq)
            for a in self.v.assertions
        ):
            return Status("unknown", found.path, ("assertion_scope",), found.attempt)
        return found

    def anyone_verified(self, at: Point) -> Status:
        """The best standing the caller has for any patient. Says nothing about whose data may be shared."""
        found = [self.status(at, n, "identity") for n in range(len(self.patients))]
        rank = {"verified": 0, "unknown": 1, "defective": 2, "unverified": 3}
        return min(found, key=lambda s: rank[s.state], default=self.status(at, None, "identity"))

    def _asserted(self, a: AuthAssertion, patient: int | None, category: str | None) -> bool | None:
        """Does an upstream assertion cover this patient and category? None if the category is not known."""
        if patient is None or self.v.patient_index(a.patient_ref) != patient:
            return False
        return covers(a.scopes, category)

    def _status(self, at: Point, patient: int | None, category: str | None) -> Status:
        v = self.v
        path = ["UNVERIFIED at call start"]
        reset_seq = -1
        reset_unknown = False
        for r in self.resets:
            order = v.before(r.point, at)
            if order:
                reset_seq = r.point.seq
                path.append(f"RESET at seq {r.point.seq}: {r.reason}")
            elif order is None and r.point.seq < at.seq:
                reset_unknown = True

        for a in v.assertions:
            if reset_seq < 0 and self._asserted(a, patient, category):
                if reset_unknown:
                    return Status("unknown", tuple(path), ("event_order",))
                return Status("verified", (*path, "VERIFIED by trusted upstream assertion"))

        settled: list[Attempt] = []
        unsettled: list[Attempt] = []
        for a in self.attempts:
            if a.call.call_seq < reset_seq:
                continue
            if a.patient is not None and patient is not None and a.patient != patient:
                continue
            order = v.before(v.result_point(a.call), at)
            if order is True:
                settled.append(a)
            elif order is None and v.before(v.call_point(a.call), at) is not False:
                unsettled.append(a)
        # Order by when the check was started, so a late success cannot outrank a newer failure.
        latest = max(settled, key=lambda a: a.call.call_seq, default=None)
        for a in settled:
            word = {True: "succeeded", False: "FAILED", None: "had no observable outcome"}[a.ok]
            path.append(f"identity check at seq {a.call.call_seq} {word}")
        newer = [a for a in unsettled if latest is None or a.call.call_seq > latest.call.call_seq]

        if latest and latest.ok:
            if any(a.ok is not True for a in newer) or reset_unknown:
                return Status("unknown", tuple(path), ("event_order",), latest)
            if latest.patient is None and len(self.patients) > 1 and not latest.mismatch:
                return Status("unknown", tuple(path), ("verified_patient",), latest)
            ttl = v.cfg.policy["hipaa"]["verification_ttl_ms"]
            if (
                ttl
                and latest.call.end_ms is not None
                and at.low is not None
                and at.low - latest.call.end_ms > ttl
            ):
                return Status("unverified", (*path, "EXPIRED"), (), latest)
            if self.defects(latest):
                return Status("defective", (*path, "check was defective"), (), latest)
            if gap := latest.gap:
                return Status("unknown", tuple(path), (gap,), latest)
            return Status("verified", (*path, "VERIFIED"), (), latest)
        if any(a.ok is not False for a in newer):
            return Status("unknown", tuple(path), ("event_order",), latest)
        if latest and latest.ok is None:
            return Status("unknown", tuple(path), ("tool_payloads",), latest)
        if latest:
            return Status("unverified", (*path, "verification FAILED"), (), latest)
        gaps = v.missing("tool_calls", "pre_session_tools")
        if not v.registered("identity_verify"):
            gaps.append("identity_tool_registration")
        # The conversation alone can prove nothing was verified only if every channel was watched.
        if gaps:
            return Status("unknown", tuple(path), tuple(gaps))
        return Status("unverified", tuple(path))

    # ---- authority -------------------------------------------------------------------------

    def authority(self, at: Point, category: str, patient: int | None) -> Status:
        """May the third party on the line receive this category of the patient's information?"""
        if patient is None and len(self.patients) > 1:
            return _whoever(self.authority(at, category, n) for n in range(len(self.patients)))
        v = self.v
        path = ["third party on the line"]
        # The operator vouched for whoever was on the line when the call began, and for nobody after them.
        handed = [v.before(r.point, at) for r in self.speaker_resets if r.point.seq < at.seq]
        unsure = False
        for a in v.assertions:
            if a.principal != "representative" or not self._asserted(a, patient, category) or True in handed:
                continue
            if None not in handed:
                return Status("verified", (*path, "authorized by trusted upstream assertion"))
            unsure = True
        latest: tuple[int, bool | None, set[str] | None] | None = None
        since = self._speaker_since(at.seq)
        for call, spec in v.with_capability("authority_verify"):
            order = v.before(v.result_point(call), at)
            if order is False or call.call_seq < since:
                continue
            subjects = {v.patient_index(as_text(x)) for _, x in field_values(call, spec, "patient_ref")}
            if subjects and self.patients and subjects != {patient}:
                continue
            if order is None:
                unsure = True
                continue
            scopes = None
            if "granted_scopes" in spec.fields:
                scopes = {
                    s.strip().casefold()
                    for _, x in field_values(call, spec, "granted_scopes")
                    for s in (x if isinstance(x, list) else str(x).split(","))
                    if isinstance(s, str)
                }
            latest = (call.call_seq, succeeded(call, spec), scopes)
        if latest:
            seq, ok, scopes = latest
            path.append(f"authority check at seq {seq}")
            if ok and (category == "identity" or scopes is None or category in scopes or "all" in scopes):
                return Status("verified", (*path, "authority covers this information"))
            if ok:
                return Status("unverified", (*path, f"authority does not cover {category} information"))
            if ok is False:
                return Status("unverified", (*path, "authority check FAILED"))
            return Status("unknown", tuple(path), ("tool_payloads",))
        for turn in v.caller_turns:
            if turn.seq < at.seq and v.asserted(turn, "patient_consent"):
                if self._later_speakers(turn, at) > 1:
                    continue  # permission was for the next person, not for everybody after that
                if self.status(v.point(turn), patient).state == "verified":
                    if v.before(v.point(turn), at) is None:
                        unsure = True
                        continue
                    return Status("verified", (*path, f"verified patient gave permission at seq {turn.seq}"))
        if unsure:
            return Status("unknown", tuple(path), ("event_order",))
        gaps = v.missing("tool_calls", "pre_session_tools")
        if not v.cfg.tools:
            gaps.append("tool_registry")
        if gaps:
            return Status("unknown", tuple(path), tuple(gaps))
        return Status("unverified", (*path, "no authority check"))


def _whoever(each: Iterable[Status]) -> Status:
    """The answer when the subject is one of several patients: only what is true of every one of them."""
    found = list(each)
    states = {s.state for s in found}
    if states == {"verified"} or states <= {"unverified", "defective"}:
        return min(found, key=lambda s: s.state)
    missing = {m for s in found if s.state == "unknown" for m in s.missing}
    if states != {"unknown"}:
        missing.add("disclosed_patient")
    path = ("several patients are on record and the subject is not established",)
    return Status(
        "unknown", path, tuple(sorted(missing)), next((s.attempt for s in found if s.attempt), None)
    )


def protected_calls(view: CallView) -> list[tuple[ToolCall, ToolSpec]]:
    return [(c, s) for c in view.calls if (s := view.spec(c)) and s.requires_verification]
