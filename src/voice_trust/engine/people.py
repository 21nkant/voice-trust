"""Do two descriptions in the call's records mean the same person?

Two spellings are not two people, and neither are two case numbers. Only a real difference (another name,
relation, age or birth date) shows a second person, and only shared details show the same one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import get_close_matches

from voice_trust.engine.callview import CallView
from voice_trust.facts.text import Doc, doc_of

# Wide words for a relation, and the narrow ones they include.
_WIDER = {
    "child": {"son", "daughter"},
    "partner": {"husband", "wife", "boyfriend", "girlfriend"},
    "parent": {"mother", "father"},
}


def related_as(subject: str, relations: set[str]) -> bool:
    """Can these recorded relations name this subject? A 'son' is also somebody's 'child'."""
    return any(
        r == subject or r in _WIDER.get(subject, ()) or subject in _WIDER.get(r, ()) for r in relations
    )


@dataclass
class Person:
    names: list[str] = field(default_factory=list)
    initials: str = ""
    relations: set[str] = field(default_factory=set)
    ages: set[int] = field(default_factory=set)
    born: set[str] = field(default_factory=set)
    sex: str = ""
    index: int | None = None  # position among the patients in context
    is_reporter: bool = False  # nothing here but the caller's own name, or part of it, or "self"
    in_full: bool = False  # "self", or more than one part of the caller's name
    mixed: bool = False  # names the caller and a relative, so it could be either
    loose: bool = False  # read from text that nobody mapped to the patient


def describe(view: CallView, text: str, reporter: str = "", strict: bool = False) -> Person:
    """Read a person out of a record. `reporter` holds every name known for the caller.

    `strict` is for text with no field mapping: only capitalized or known words are names there, and "the
    caller" may just say who reported it.
    """
    lex, doc = view.cfg.lex, doc_of(text)
    out = Person(index=view.patient_index(text), loose=strict)
    dated = {n for d in doc.dates for n in range(d.i, d.j)}
    out.born = {d.iso for d in doc.dates if d.iso}
    related = lex("relation").find(doc)
    out.relations = {c.concept for c in related}
    skip = dated | {n for c in related for n in range(c.i, c.j)}
    for name in ("person_filler", "placeholder", "reporter_role"):
        skip |= {n for c in lex(name).find(doc) for n in range(c.i, c.j)}
    words = {t.norm for t in doc.toks}
    female = bool(words & {"female", "woman", "girl", "f", "mrs", "ms"} or lex("relation_female").find(doc))
    male = bool(words & {"male", "man", "boy", "m", "mr"} or lex("relation_male").find(doc))
    if female != male:
        out.sex = "f" if female else "m"
    known = {t.norm for k in view.known if k.type == "name" for t in doc_of(k.value).toks}
    for word, i, _ in doc.canon:
        if i not in dated and word.isdecimal() and len(word) <= 3 and int(word) <= 120:
            out.ages.add(int(word))
    for n, tok in enumerate(doc.toks):
        if n in skip or not tok.norm.isalpha():
            continue
        # "Sister of <name>": the name belongs to somebody else.
        if any(c.j <= n and "of" in {t.norm for t in doc.toks[c.j : n]} for c in related):
            continue
        raw = text[tok.start : tok.end]
        if 2 <= len(raw) <= 3 and raw.isupper() and not out.names:
            out.initials = raw.casefold()
        elif raw[0].isupper() or tok.norm in known or (not strict and tok.stem not in view.cfg.vocab.common):
            out.names.append(tok.norm)
    told = {t.norm for t in doc_of(reporter).toks if t.norm.isalpha()}
    shared = [n for n in out.names if _in(n, sorted(told))]
    named = bool(out.names) and (len(shared) == len(out.names) or len(shared) > 1)
    named = named or (len(out.initials) > 1 and set(out.initials) <= {t[0] for t in told})
    own = not strict and any(_says_self(doc, n) for n in range(len(doc)))
    if out.relations:
        # "(sister)" after the caller's own name, or "not the sister", says two things at once.
        out.mixed = named or own or bool(words & {"not", "no", "non"})
    else:
        out.is_reporter = named or (own and not out.names)
        out.in_full = out.is_reporter and (own or len(out.names) > 1)
    return out


def _says_self(doc: Doc, n: int) -> bool:
    """Is token n the caller, rather than somebody related to them ('caller's sister', 'sister of caller')?"""
    if doc.toks[n].norm not in {"self", "caller", "reporter", "myself", "me", "i"}:
        return False
    before = {t.norm for t in doc.toks[max(0, n - 2) : n]}
    return not (before & {"of", "to"} or (n + 1 < len(doc) and doc.toks[n + 1].norm == "'s"))


def name_alike(a: str, b: str) -> bool:
    """The same name, a misspelling, an initial or a short form."""
    short, long = sorted((a, b), key=len)
    if a == b or (len(short) in {1, 3, 4} and long.startswith(short)):
        return True
    return len(short) > 3 and bool(get_close_matches(a, [b], 1, 0.8))


def _in(name: str, names: list[str]) -> bool:
    return any(name_alike(name, x) for x in names)


def _ages(a: Person, b: Person) -> int | None:
    """Smallest difference between the stated ages."""
    return min((abs(x - y) for x in a.ages for y in b.ages), default=None)


def same_person(a: Person, b: Person) -> bool | None:
    """True or False only with evidence for it."""
    if a.index is not None and b.index is not None:
        return a.index == b.index
    if a.mixed or b.mixed:
        return None
    gap = _ages(a, b)
    same_birth = bool(a.born & b.born)
    other_birth = bool(a.born and b.born and not same_birth)
    clash = other_birth or (gap or 0) > 2 or bool(a.sex and b.sex and a.sex != b.sex)
    if a.is_reporter and b.is_reporter:
        # Both name the caller. A conflicting age is an error in one of them, not a second person, and a
        # surname alone may be a relative's.
        return True if not clash and (gap == 0 or same_birth or (a.in_full and b.in_full)) else None
    if a.names and b.names:
        short, long = sorted((a.names, b.names), key=len)
        matched = [n for n in short if _in(n, long)]
        if len(matched) == len(short):
            if clash or a.relations != b.relations:
                return None  # a parent and child can share a name
            if gap != 0 and not same_birth and any(n not in long for n in short):
                return None  # a misspelling, or a sibling with a similar name
            return True if len(short) > 1 or len(long) == 1 else None
        if same_birth:
            return None
        if not matched and len(short) == 1:
            return None  # a first name and a surname can belong together
        return None if matched and gap == 0 else False  # a nickname, or a twin
    if same_birth and not (a.relations and b.relations and a.relations != b.relations):
        return True
    if other_birth or (gap or 0) > 1 or (a.sex and b.sex and a.sex != b.sex):
        return False
    if a.relations and b.relations:
        if a.relations == b.relations:
            return True
        neutral = {"child", "partner", "parent", "relative", "friend", "client", "caregiver"}
        return None if (a.relations | b.relations) & neutral else False
    if (a.is_reporter and b.relations) or (b.is_reporter and a.relations):
        return False  # the caller, and the caller's sister
    return None
