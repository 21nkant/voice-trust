"""The model's fixed statements must come from the rules, not from any call it is measured on."""

import json
import re
from importlib import resources
from pathlib import Path

import pytest

import voice_trust
from voice_trust.triage.labels import load_labels

SOURCE = Path(voice_trust.__file__).parent
CORPORA = Path(__file__).parent / "corpora"
PHRASE = 4


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.casefold())


def phrases(text: str, n: int = PHRASE) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def spoken() -> list[str]:
    """Every word said in the corpora and in the bundled scenarios."""
    out = []
    for path in CORPORA.glob("*.json"):
        out += [
            x[side] or ""
            for x in json.loads(path.read_text(encoding="utf-8"))
            for side in ("caller", "agent")
        ]
    for path in resources.files("voice_trust.scenarios").iterdir():
        if path.name.endswith(".toml"):
            out += re.findall(r'"([^"\n]{12,})"', path.read_text(encoding="utf-8"))
    return out


def statements() -> list[str]:
    return [s.text for x in load_labels() for s in (*x.solo, *x.context)]


def test_statements_share_no_phrase_with_any_test_call():
    seen = set().union(*map(phrases, spoken()))
    assert len(seen) > 1000
    assert not {" ".join(p) for s in statements() for p in phrases(s) & seen}


def test_triage_code_and_comments_share_no_phrase_with_the_corpora():
    """Longer phrases here, because ordinary English repeats short ones."""
    seen = set()
    for path in CORPORA.glob("*.json"):
        for x in json.loads(path.read_text(encoding="utf-8")):
            seen |= phrases(x["caller"], 5) | phrases(x["agent"] or "", 5)
    for path in [*(SOURCE / "triage").iterdir(), SOURCE / "model" / "triage.py"]:
        if path.suffix in {".py", ".toml"}:
            assert not phrases(path.read_text(encoding="utf-8"), 5) & seen, path.name


def test_triage_never_names_a_corpus_a_test_or_a_medicine():
    for path in (SOURCE / "triage").glob("*.*"):
        text = path.read_text(encoding="utf-8").casefold()
        for word in ("corpora/", "corpus", "teodora", "lumavix", "trilumexa", "arkwright", "demo:"):
            assert word not in text, (path.name, word)


@pytest.mark.parametrize("statement", statements())
def test_statements_are_short_general_and_name_no_example(statement):
    assert 4 <= len(words(statement)) <= 14
    assert statement.endswith(".") and not re.search(r"\d|\"|\(|\bsuch as\b|\bfor example\b", statement)
