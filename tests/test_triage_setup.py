"""`triage setup` and `triage remove` delete folders. They may only ever delete what voice-trust made."""

import os
import shutil
import sys
from pathlib import Path

import pytest

from test_triage_files import link_folder
from test_triage_isolation import small_runtime, verify_runtime  # noqa: F401
from voice_trust import cli
from voice_trust.triage import files, runtime, sandbox_win
from voice_trust.triage.backend import TriageUnavailable

KEY = "0123456789abcdef"


@pytest.fixture
def installed(small_runtime, monkeypatch):  # noqa: F811
    """The tiny runtime, without touching this machine's container."""
    calls = []
    monkeypatch.setattr(sandbox_win, "supported", lambda: True)
    monkeypatch.setattr(sandbox_win, "register", lambda: calls.append("register"))
    monkeypatch.setattr(sandbox_win, "unregister", lambda: calls.append("unregister"))
    monkeypatch.setattr(sandbox_win, "container_sid", lambda: "S-1-15-2-1")
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: type("Done", (), {"returncode": 0}))
    return small_runtime[1]


@pytest.fixture
def precious(tmp_path):
    """Somebody else's folder. It must look the same after every test."""
    folder = tmp_path / "precious"
    (folder / "deep").mkdir(parents=True)
    (folder / "sentinel.txt").write_text("keep me")
    (folder / "deep" / "sentinel.txt").write_text("keep me too")
    yield folder
    assert (folder / "sentinel.txt").read_text() == "keep me"
    assert (folder / "deep" / "sentinel.txt").read_text() == "keep me too"
    assert sorted(p.name for p in folder.iterdir()) == ["deep", "sentinel.txt"]


def leftovers(folder: Path) -> list[str]:
    return [p.name for p in folder.iterdir() if p.name.endswith(".tmp")]


@pytest.mark.parametrize("action", [runtime.install_runtime, runtime.remove_runtime])
@pytest.mark.parametrize("level", ["home", "runtime"])
def test_a_link_above_the_runtime_stops_everything(installed, precious, action, level):
    """The junction used to be resolved first, so that its target was deleted."""
    place = installed.parent.parent if level == "home" else installed.parent
    shutil.rmtree(place)
    link_folder(place, precious)
    with pytest.raises(TriageUnavailable, match="link or junction"):
        action()


def test_setup_refuses_a_link_in_place_of_the_runtime(installed, precious):
    shutil.rmtree(installed)
    link_folder(installed, precious)
    with pytest.raises(TriageUnavailable, match="not made by voice-trust"):
        runtime.install_runtime()
    assert not leftovers(installed.parent)


def test_a_marker_behind_a_link_does_not_help(installed, tmp_path):
    """Even a real runtime elsewhere is not deleted through a link."""
    real = tmp_path / "elsewhere" / KEY
    real.parent.mkdir()
    installed.rename(real)
    link_folder(installed, real)
    before = sorted(real.rglob("*"))
    with pytest.raises(TriageUnavailable):
        runtime.install_runtime()
    assert runtime.remove_runtime() == [installed]
    assert sorted(real.rglob("*")) == before


@pytest.mark.parametrize(
    "marker", [None, b"", b"voice-trust", b"voice-trust private runtime ffffffffffffffff\n"]
)
def test_setup_refuses_a_folder_it_did_not_make(installed, marker):
    shutil.rmtree(installed)
    installed.mkdir()
    (installed / "thesis.docx").write_text("keep me")
    if marker is not None:
        (installed / runtime.MARKER).write_bytes(marker)
    with pytest.raises(TriageUnavailable, match="not made by voice-trust"):
        runtime.install_runtime()
    assert runtime.remove_runtime() == [installed]
    assert (installed / "thesis.docx").read_text() == "keep me" and not leftovers(installed.parent)


def test_setup_repairs_its_own_runtime_and_looks_behind_no_link_in_it(installed, precious):
    (installed / "worker.py").write_bytes(b"planted")
    link_folder(installed / "Lib" / "more", precious)
    link_folder(installed / "extra", precious)
    assert runtime.install_runtime() == installed
    assert verify_runtime() and not (installed / "extra").exists()
    assert not leftovers(installed.parent)


def test_setup_from_nothing_and_again(installed):
    shutil.rmtree(installed.parent.parent)
    assert runtime.install_runtime() == installed
    made = os.stat(installed / "worker.py").st_mtime_ns
    assert runtime.install_runtime() == installed  # intact, so it is left as it is
    assert os.stat(installed / "worker.py").st_mtime_ns == made


def test_a_staging_folder_is_never_one_that_exists(installed, monkeypatch):
    """Its name used to follow from the process number, and whatever had that name was deleted."""
    old = installed.with_name(f"{KEY}.{os.getpid()}.tmp")
    old.mkdir()
    (old / "sentinel.txt").write_text("keep me")
    (installed / "worker.py").write_bytes(b"planted")
    runtime.install_runtime()
    assert (old / "sentinel.txt").read_text() == "keep me"
    assert leftovers(installed.parent) == [old.name]


@pytest.mark.parametrize("step", ["_fill", "_swap"])
def test_a_failed_setup_keeps_the_old_folder_and_cleans_up(installed, monkeypatch, step):
    (installed / "worker.py").write_bytes(b"planted")
    real = getattr(runtime, step)

    def fail(*args):
        if step == "_fill":
            real(*args)
        raise OSError("disk full")

    monkeypatch.setattr(runtime, step, fail)
    with pytest.raises(TriageUnavailable, match="cannot create"):
        runtime.install_runtime()
    assert (installed / "worker.py").read_bytes() == b"planted" and not leftovers(installed.parent)


def test_a_swap_that_fails_halfway_is_undone(installed, monkeypatch):
    (installed / "worker.py").write_bytes(b"planted")
    real, count = os.rename, []

    def rename(a, b):
        count.append(a)
        if len(count) == 2:
            raise OSError("no")
        real(a, b)

    monkeypatch.setattr(runtime.os, "rename", rename)
    with pytest.raises(TriageUnavailable, match="cannot create"):
        runtime.install_runtime()
    assert (installed / "worker.py").read_bytes() == b"planted" and not leftovers(installed.parent)


def test_remove_deletes_runtimes_and_nothing_else(installed, precious, capsys):
    root = installed.parent
    (root / "notes").mkdir()
    (root / "notes" / "sentinel.txt").write_text("keep me")
    (root / "sentinel.txt").write_text("keep me")
    link_folder(root / "fedcba9876543210", precious)
    link_folder(installed / "Lib" / "more", precious)
    half = root / f"{KEY}.abc_12.tmp"
    half.mkdir()
    (half / runtime.MARKER).write_bytes(runtime._mark(KEY))
    assert cli.main(["triage", "remove"]) == 0
    assert sorted(p.name for p in root.iterdir()) == ["fedcba9876543210", "notes", "sentinel.txt"]
    assert (root / "notes" / "sentinel.txt").read_text() == "keep me"
    assert capsys.readouterr().err.count("Left alone") == 3


def test_remove_leaves_nothing_of_its_own(installed):
    (installed.parent.parent / "models").mkdir()
    assert runtime.remove_runtime() == []
    assert [p.name for p in installed.parent.parent.iterdir()] == ["models"]
    assert runtime.remove_runtime() == []  # nothing there is fine


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_the_folder_cannot_become_a_link_during_setup(tmp_path):
    """The check is worth something only if its answer cannot change before the deletion."""
    inner = tmp_path / "home" / "runtime"
    inner.mkdir(parents=True)
    with files.held_folder(inner, "runtime folder"):
        for folder in (inner, inner.parent):
            with pytest.raises(OSError):
                folder.rename(folder.with_name("moved"))
        (inner / "child").mkdir()
        (inner / "child").rename(inner / "renamed")
    inner.rename(inner.with_name("moved"))


def test_a_runtime_in_use_is_reported_not_half_deleted(installed):
    if sys.platform != "win32":
        pytest.skip("Windows file sharing")
    with files.open_local(installed / "worker.py"), pytest.raises(TriageUnavailable, match="in use"):
        runtime.remove_runtime()
    assert runtime._ours(installed)  # so that the next attempt still recognizes it
    assert runtime.remove_runtime() == [] and not installed.exists()
