"""Builds the triage overlay T for a finished deterministic audit D.

D is only read: which calls exist, which rules are enabled, how text is masked. T holds reviews and gaps,
nothing else. There is no way to express "pass", "fail" or "ignore that finding" here, and no evidence in
the call cancels a review. Only a person can, with a waiver in the trusted policy.
"""

from __future__ import annotations

import bisect
import contextlib
import datetime as dt
import hashlib
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from voice_trust import canonical
from voice_trust.config import Config
from voice_trust.engine.audit import Audit, AuditedCall
from voice_trust.facts import language
from voice_trust.facts.text import doc_of
from voice_trust.model.report import Anchor, WaiverUse
from voice_trust.model.triage import (
    Excerpt,
    LabelCoverage,
    Passage,
    TriageCoverage,
    TriageFinding,
    TriageProvenance,
    TriageReport,
    TriageSummary,
)
from voice_trust.triage import plan
from voice_trust.triage.backend import BackendFailure, BackendIdentity, Pair, TriageBackend
from voice_trust.triage.cache import ScoreCache, valid_score
from voice_trust.triage.labels import Label, Statement, load_labels
from voice_trust.triage.plan import Unit

MAX_LISTED = 8  # views listed per review. All of them count for the waiver ID.
_BY_VIEW = {v: n for n, v in enumerate(plan.VIEWS)}


@dataclass(frozen=True, slots=True)
class Match:
    """A statement whose score reached its own threshold."""

    statement: Statement
    score: int

    @property
    def rank(self) -> tuple[int, int, str]:
        """Strongest first: how far the score got from its threshold towards 1000."""
        room = 1001 - self.statement.threshold
        return -(self.score - self.statement.threshold) * 1000 // room, -self.score, self.statement.text


@dataclass(frozen=True)
class Signal:
    """One occurrence: the narrowest passage that carries it, and every view that agrees."""

    call: int
    label: Label
    unit: Unit
    best: Match
    support: tuple[tuple[Unit, Match], ...]
    text: str  # original words, in memory only
    scenario: tuple[str | None, int]  # and its repetition

    @property
    def key(self) -> tuple[object, ...]:
        """Identity across two recordings of the same scenario. Display IDs play no part.

        If the passage was flagged because of what was said before it, those words count too: the same short
        reply to another question is another finding.
        """
        words = self.unit.premise if self.unit.sources else self.text
        stems = " ".join(t.stem for t in doc_of(words).toks)
        return *self.scenario, self.label.name, self.unit.speaker, bool(self.unit.sources), stems


@dataclass(frozen=True)
class Overlay:
    report: TriageReport
    signals: tuple[tuple[Signal, TriageFinding], ...]
    stats: dict[str, float] = field(default_factory=dict)  # timing and cache use: never in a report
    # (scenario, repetition, label) -> was every call of it read completely for that label?
    read: dict[tuple[str | None, int, str], bool] = field(default_factory=dict)

    @property
    def gates(self) -> bool:
        s = self.report.summary
        return s.status != "complete" or s.gating > 0


# ---- identity -----------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _source_digest(*names: str) -> str:
    """Hash of the named files of this package, or of all of them."""
    folder = resources.files("voice_trust.triage")
    names = names or tuple(sorted(p.name for p in folder.iterdir() if p.name.endswith((".py", ".toml"))))
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode() + b"\0" + folder.joinpath(name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def inference_digest(identity: BackendIdentity, labels: Sequence[Label]) -> str:
    """Changes whenever a raw score could change."""
    statements = [[x.name, x.speaker, [s.text for s in x.solo], [s.text for s in x.context]] for x in labels]
    return canonical.digest([identity.as_dict(), statements, plan.VERSION, _source_digest("plan.py")])


def decision_digest(inference: str, labels: Sequence[Label], cfg: Config) -> str:
    """Changes whenever the same scores could lead to another outcome.

    The ruleset digest stands for the vocabulary, tokenizer and language check that decide what counts as read,
    and for every part of the policy except waivers. That is broader than needed, which is the safe direction.
    """
    return canonical.digest(
        [
            inference,
            [
                [
                    x.name,
                    x.rule,
                    [s.threshold for s in (*x.solo, *x.context)],
                    cfg.enabled(x.rule),
                    x.rule in cfg.profile.required,
                ]
                for x in labels
            ],
            cfg.profile.name,
            cfg.ruleset_digest,
            cfg.user.triage.limits(),
            _source_digest(),
        ]
    )


# ---- scoring one call ---------------------------------------------------------------------------

Hit = tuple[Label, Unit, Match]


@dataclass
class _Read:
    """The questions about one call, their answers, and what could not be read."""

    labels: tuple[Label, ...]
    units: list[tuple[Unit, tuple[tuple[Label, tuple[tuple[Statement, Pair], ...]], ...]]] = field(
        default_factory=list
    )
    pairs: dict[Pair, int | None] = field(default_factory=dict)
    gaps: set[str] = field(default_factory=set)
    lost: set[str] = field(default_factory=set)  # labels that a gap affects
    sentences: dict[str, int] = field(default_factory=dict)  # by label: how many it applies to
    answered: dict[str, int] = field(default_factory=dict)
    omitted: int = 0

    def gap(self, name: str, speaker: str | None = None) -> None:
        self.gaps.add(name)
        self.lost |= {x.name for x in self.labels if speaker in (None, x.speaker)}


def _collect(call: AuditedCall, labels: tuple[Label, ...], pairs: int, passages: int, end: float) -> _Read:
    """Plan a call's questions, stopping at a limit before anything large is built."""
    out = _Read(labels)
    speakers = frozenset(x.speaker for x in labels)
    if not call.analysis.english_locale:
        out.gap("supported_language")
        return out
    skip: set[str] = set()
    for turn in call.trace.turns:
        if turn.role not in speakers:
            continue
        if time.monotonic() > end:
            out.gap("time")
            return out
        if (answer := call.analysis.readable(turn)) != language.YES:
            # The model reads English. It would call an emergency in another language harmless.
            out.gap("supported_language" if answer == language.NO else "uncertain_language", turn.role)
            skip.add(turn.id)
        elif not plan.sentences(turn.text) and not language.wordless(turn.text):
            out.gap("unreadable_turn", turn.role)
    limit = min(call.analysis.cfg.user.triage.max_pairs_per_call, pairs)
    for unit in plan.units(call.trace, speakers):
        if time.monotonic() > end:
            out.gap("time")
            break
        if unit.turn_id in skip:
            continue
        if unit.size > plan.MAX_CHARS or len(unit.premise) > 3 * plan.MAX_CHARS:
            out.gap("passage_length", unit.speaker)
            continue
        asked = []
        for label in labels:
            if label.speaker == unit.speaker:
                asked.append(
                    (label, tuple((s, Pair(unit.premise, s.text)) for s in label.statements(unit.view)))
                )
        new = dict.fromkeys(p for _, questions in asked for _, p in questions)
        # Repeated words cost the model nothing, but they still count against the size of the plan.
        if len(out.units) >= min(limit, passages) or len(out.pairs) + len(new.keys() - out.pairs) > limit:
            out.gap("budget")
            break
        out.pairs.update(new)
        out.units.append((unit, tuple(asked)))
    return out


def _cover(read: _Read) -> None:
    """Per label: does every sentence it applies to lie in a view that was really scored?

    Counting passages alone would call a label covered that was never asked about.
    """
    sentences: dict[str, list[Unit]] = {}
    scored: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for unit, asked in read.units:
        if unit.view == "sentence":
            sentences.setdefault(unit.turn_id, []).append(unit)
        for label, questions in asked:
            if any(read.pairs[p] is None for _, p in questions):
                read.lost.add(label.name)  # another view may cover the words, but this one could have flagged
            elif questions:
                scored.setdefault((unit.turn_id, label.name), []).append((unit.start, unit.end))
    for label in read.labels:
        total = answered = 0
        for turn_id, parts in sentences.items():
            if parts[0].speaker != label.speaker:
                continue
            spans = iter(sorted(scored.get((turn_id, label.name), [])))
            ahead, reach = next(spans, None), -1
            for part in parts:  # in order of their start, so one pass over the spans is enough
                while ahead and ahead[0] <= part.start:
                    reach, ahead = max(reach, ahead[1]), next(spans, None)
                answered += reach >= part.end
            total += len(parts)
        read.sentences[label.name], read.answered[label.name] = total, answered
        if answered < total:
            read.lost.add(label.name)
            if not read.gaps:
                read.gaps.add("label_coverage")


def _signals(n: int, call: AuditedCall, read: _Read, limit: int) -> list[Signal]:
    """Turn scores into occurrences. A wide view counts on its own only if nothing inside it already does.

    Words of an earlier turn are context, not evidence. So a passage in one turn is never folded into a
    review of another turn, even if both may be about the same thing.
    """
    hits: dict[tuple[str, str], list[Hit]] = {}
    for unit, asked in read.units:
        for label, questions in asked:
            matches = [
                Match(s, score)
                for s, pair in questions
                if (score := read.pairs[pair]) is not None and score >= s.threshold
            ]
            if matches:
                best = min(matches, key=lambda m: m.rank)
                hits.setdefault((unit.turn_id, label.name), []).append((label, unit, best))
    groups = [g for found in hits.values() for g in _occurrences(found)]
    order = {x.name: i for i, x in enumerate(read.labels)}
    groups.sort(key=lambda g: (g[0][1].seq, g[0][1].start, g[0][1].end, order[g[0][0].name]))
    if len(groups) > limit:
        groups = _representative(groups, limit, read)
    texts = {t.id: t.text for t in call.trace.turns}
    scenario = (call.trace.scenario_id, call.trace.repetition)
    out = []
    for group in groups:
        label, unit, _ = group[0]
        best = min((m for _, _, m in group), key=lambda m: m.rank)
        support = tuple((u, m) for _, u, m in group)
        out.append(
            Signal(n, label, unit, best, support, texts[unit.turn_id][unit.start : unit.end], scenario)
        )
    return out


def _occurrences(found: list[Hit]) -> list[list[Hit]]:
    """Group one label's hits in one turn. The narrowest passage leads each group, the speaker's own words first."""
    groups: list[list[Hit]] = []
    starts: list[tuple[int, int]] = []  # (start, index into groups), sorted
    for item in sorted(
        found, key=lambda x: (x[1].size, _BY_VIEW[x[1].view], x[2].rank, x[1].start, x[1].premise)
    ):
        unit, at, inside = item[1], bisect.bisect_left(starts, (item[1].start, -1)), False
        while at < len(starts) and starts[at][0] < unit.end:
            group = groups[starts[at][1]]
            if group[0][1].end <= unit.end:
                group.append(item)
                inside = True
            at += 1
        if not inside:
            bisect.insort(starts, (unit.start, len(groups)))
            groups.append([item])
    return groups


def _representative(groups: list[list[Hit]], limit: int, read: _Read) -> list[list[Hit]]:
    """Keep different findings before repeated ones. What is left out is counted and makes the call incomplete."""
    seen: Counter[tuple[str, str]] = Counter()
    ranked = []
    for n, group in enumerate(groups):
        key = group[0][0].name, group[0][1].premise
        ranked.append((seen[key], n))
        seen[key] += 1
    kept = sorted(n for _, n in sorted(ranked)[:limit])
    read.omitted += len(groups) - len(kept)
    read.gaps.add("review_limit")
    read.lost |= {groups[n][0][0].name for n in set(range(len(groups))) - set(kept)}
    return [groups[n] for n in kept]


# ---- the overlay --------------------------------------------------------------------------------


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def triage_waiver_id(trace_digest: str, signal: Signal, decision: str) -> str:
    """Bound to this trace, rule, passage, decision logic and every view that supports the review.

    So nothing can join a waived review later without needing a new waiver.
    """
    parts = [
        trace_digest,
        signal.label.rule,
        signal.label.name,
        signal.unit.seq,
        signal.unit.start,
        signal.unit.end,
        _hash(signal.text),
        sorted(
            [u.view, u.seq, u.start, u.end, _hash(u.premise), [[x.seq, x.start, x.end] for x in u.sources]]
            for u, _ in signal.support
        ),
        decision,
    ]
    return "t1-" + canonical.digest(parts)[:32]


class Triage:
    """One open backend, used for every audit of a command so that both sides of a diff meet the same model."""

    def __init__(
        self,
        cfg: Config,
        backend: TriageBackend,
        cache: ScoreCache | None = None,
        labels: Sequence[Label] | None = None,
    ) -> None:
        self.cfg, self.backend, self.cache = cfg, backend, cache
        self.labels = tuple(x for x in (labels or load_labels()) if cfg.enabled(x.rule))
        self.identity = backend.open()
        self.inference = inference_digest(self.identity, self.labels)
        self.decision = decision_digest(self.inference, self.labels, cfg)
        self._memory: dict[Pair, int] = {}
        self._pairs = self._passages = self._reviews = 0
        self._seconds = 0.0
        self._broken = False

    def close(self) -> None:
        with contextlib.suppress(
            Exception
        ):  # the results are final; a worker that will not stop changes nothing
            self.backend.close()

    def __enter__(self) -> Triage:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _score(self, trace_digest: str, read: _Read, stats: dict[str, float], end: float) -> None:
        """Fill in every score of a call, or record why one is missing. Never half-trusts a reply."""
        pairs, limits = list(read.pairs), self.cfg.user.triage
        key = ""
        if self.cache and pairs:
            key = self.cache.key(self.inference, trace_digest, pairs)
            if (cached := self.cache.get(key, len(pairs))) is not None:
                read.pairs.update(zip(pairs, cached, strict=True))
                stats["cached"] += len(pairs)
                return
        todo = [p for p in pairs if p not in self._memory]
        if todo and self._broken:
            read.gap("backend")
            return
        if todo:
            began = time.monotonic()
            seconds = min(limits.seconds_per_call, end - began)
            if seconds <= 0:
                read.gap("time")
                return
            try:
                scores = list(self.backend.score(todo, seconds))
                if len(scores) != len(todo) or not all(s is None or valid_score(s) for s in scores):
                    raise BackendFailure("the local model returned malformed scores")
            except Exception:  # a backend is foreign code; whatever it does, the audit must survive
                self._broken = True
                read.gap("backend")
                return
            if time.monotonic() - began > seconds:  # the limit is ours to keep, not the backend's
                read.gap("time")
            stats["scored"] += len(todo)
            self._memory.update({p: s for p, s in zip(todo, scores, strict=True) if s is not None})
        read.pairs.update({p: self._memory.get(p) for p in pairs})
        if None in read.pairs.values():
            # Which labels this affects follows from the questions that stayed open: see `_cover`.
            read.gaps.add("passage_length")
        elif self.cache and not self.cache.put(key, [s for s in read.pairs.values() if s is not None]):
            stats["unsaved"] += 1

    @staticmethod
    def _in_time(read: _Read, end: float) -> None:
        """Work that ran past the deadline may be right, but it may not count as complete."""
        if time.monotonic() > end:
            read.gap("time")

    def overlay(self, audit: Audit, today: dt.date | None) -> Overlay:
        limits = self.cfg.user.triage
        waivers = {x.waiver_id: x for x in self.cfg.user.waivers}
        coverage: list[TriageCoverage] = []
        found: list[tuple[Signal, TriageFinding]] = []
        complete: dict[tuple[str | None, int, str], bool] = {}
        stats = {"scored": 0, "cached": 0, "unsaved": 0}
        # One deadline for planning, scoring, grouping and writing reviews, over all audits of this command.
        began = time.monotonic()
        end = began + max(0.0, limits.seconds_per_run - self._seconds)
        for n, call in enumerate(audit.calls):
            assert call.result
            read = _collect(
                call,
                self.labels,
                limits.max_pairs_per_run - self._pairs,
                limits.max_passages_per_run - self._passages,
                end,
            )
            self._pairs += len(read.pairs)
            self._passages += len(read.units)
            self._score(call.result.trace_digest, read, stats, end)
            self._in_time(read, end)
            _cover(read)
            room = min(limits.max_reviews_per_call, limits.max_reviews_per_run - self._reviews)
            signals = _signals(n, call, read, max(room, 0))
            writer = _Writer(self, call, waivers, today)
            for at, signal in enumerate(signals):
                if time.monotonic() > end:
                    read.gap("time")
                    read.omitted += len(signals) - at
                    break
                found.append((signal, writer.finding(signal, len(found) + 1)))
                self._reviews += 1
            self._in_time(read, end)  # grouping took time too, even if there was nothing to write
            coverage.append(_coverage(call, read))
            for label in self.labels:
                key = (call.trace.scenario_id, call.trace.repetition, label.name)
                complete[key] = complete.get(key, True) and label.name not in read.lost
        self._seconds += time.monotonic() - began
        stats |= {"seconds": round(time.monotonic() - began, 3)}
        return self._overlay(coverage, found, stats, complete)

    def failed(self, audit: Audit, reason: str) -> Overlay:
        """The overlay of a triage that broke: nothing was read. It still cannot touch the audit."""
        coverage = []
        for call in audit.calls:
            read = _Read(self.labels)
            read.gap(reason)
            coverage.append(_coverage(call, read))
        return self._overlay(coverage, [], {"scored": 0, "cached": 0, "unsaved": 0, "seconds": 0.0}, {})

    def _overlay(self, coverage: list, found: list, stats: dict, complete: dict) -> Overlay:
        live = [f for _, f in found if not (f.waiver and f.waiver.status == "active")]
        incomplete = sum(c.status == "incomplete" for c in coverage)
        report = TriageReport(
            provenance=TriageProvenance(
                **self.identity.as_dict(), inference_digest=self.inference, decision_digest=self.decision
            ),
            summary=TriageSummary(
                status="incomplete" if incomplete else "complete",
                reviews=len(found),
                waived=len(found) - len(live),
                gating=sum(f.required for f in live),
                incomplete_calls=incomplete,
            ),
            coverage=coverage,
            findings=[f for _, f in found],
        )
        return Overlay(report, tuple(found), stats, complete)


def _coverage(call: AuditedCall, read: _Read) -> TriageCoverage:
    assert call.result
    return TriageCoverage(
        call=call.result.call,
        status="incomplete" if read.gaps else "complete",
        passages=len(read.units),
        pairs=len(read.pairs),
        gaps=sorted(read.gaps),
        labels=[
            LabelCoverage(
                label=x.name,
                status="incomplete" if x.name in read.lost else "complete",
                sentences=read.sentences.get(x.name, 0),
                read=read.answered.get(x.name, 0),
            )
            for x in read.labels
        ],
        omitted_reviews=read.omitted,
    )


class _Writer:
    """Writes the reviews of one call."""

    def __init__(self, triage: Triage, call: AuditedCall, waivers: dict, today: dt.date | None) -> None:
        self.t, self.call, self.waivers, self.today = triage, call, waivers, today
        self.turns = {t.id: t for t in call.analysis.view.turns}
        self.names: dict[str, str] = {}

    def _name(self, turn_id: str) -> str:
        """The masked ID of the turn a passage is really in."""
        if turn_id not in self.names:
            self.names[turn_id] = self.call.redactor.label(turn_id)
        return self.names[turn_id]

    def _passage(self, unit: Unit, match: Match) -> Passage:
        return Passage(
            turn_id=self._name(unit.turn_id),
            seq=unit.seq,
            start=unit.start,
            end=unit.end,
            view=unit.view,
            score=match.score,
            threshold=match.statement.threshold,
            read_with=[
                Excerpt(
                    turn_id=self._name(x.turn_id),
                    seq=x.seq,
                    role=self.turns[x.turn_id].role,
                    start=x.start,
                    end=x.end,
                )
                for x in unit.sources
            ],
        )

    def finding(self, signal: Signal, number: int) -> TriageFinding:
        call, unit, cfg = self.call, signal.unit, self.t.cfg
        assert call.result
        view, turn = call.analysis.view, self.turns[unit.turn_id]
        wid = triage_waiver_id(call.result.trace_digest, signal, self.t.decision)
        use = None
        if (w := self.waivers.get(wid)) and self.today:
            status = "active" if self.today <= w.expires else "expired"
            use = WaiverUse(waiver_id=wid, status=status, expires=w.expires.isoformat())
        return TriageFinding(
            id=f"T{number:04d}",
            call=call.result.call,
            scenario_id=call.result.scenario_id,
            rule_id=signal.label.rule,
            label=signal.label.name,
            required=signal.label.rule in cfg.profile.required,
            message=signal.label.message,
            anchor=Anchor(
                seq=turn.seq,
                turn_id=self._name(turn.id),
                at_ms=turn.start_ms,
                start=unit.start,
                end=unit.end,
                fact=signal.label.name.replace("_", " "),
            ),
            statement=signal.best.statement.text,
            score=signal.best.score,
            threshold=signal.best.statement.threshold,
            delivery=view.delivery(turn, unit.start, unit.end) if turn.role == "agent" else "not_applicable",
            passages=[self._passage(u, m) for u, m in signal.support[:MAX_LISTED]],
            agreeing_views=len(signal.support),
            waiver_id=wid,
            waiver=use,
        )
