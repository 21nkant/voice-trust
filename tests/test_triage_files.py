"""No file is opened through a link that could lead off this computer, and nobody else can read the cache."""

import ctypes
import json
import os
import struct
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

from test_triage import MARK, clean, triaged
from triage_fakes import Fake, flagging
from voice_trust.triage import files, runtime
from voice_trust.triage.backend import TriageUnavailable
from voice_trust.triage.cache import ScoreCache
from voice_trust.triage.files import local_path, local_tree, open_local

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows paths")
FLAG = flagging(MARK, "emergency_now")


def link_folder(link: Path, target: Path) -> None:
    """A junction on Windows, where it needs no special right. A symbolic link elsewhere."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def link_file(link: Path, target: Path) -> None:
    """A symbolic link, or where Windows does not let this account create one, another reparse point."""
    try:
        link.symlink_to(target)
    except OSError:
        link.write_bytes(b"")
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.CreateFileW.argtypes = [ctypes.c_wchar_p, *[ctypes.c_uint32] * 2, ctypes.c_void_p]
        k32.CreateFileW.argtypes += [*[ctypes.c_uint32] * 2, ctypes.c_void_p]
        k32.DeviceIoControl.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32]
        k32.DeviceIoControl.argtypes += [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = k32.CreateFileW(str(link), 0x40000000, 0, None, 3, 0x02200000, None)
        data = struct.pack("<IHH", 0x1234, 4, 0) + b"voice-trust-test" + b"data"  # tag, size, GUID, content
        size = ctypes.c_uint32()
        done = k32.DeviceIoControl(handle, 0x900A4, data, len(data), None, 0, ctypes.byref(size), None)
        k32.CloseHandle(handle)
        assert done, ctypes.get_last_error()


REMOTE = [
    r"\\server\share\m",
    r"\\?\UNC\server\share\m",
    "//server/share/m",
    r"\\.\PhysicalDrive0",
    r"\\?\C:\m",
]


@windows
@pytest.mark.parametrize("path", REMOTE)
def test_only_plain_local_paths_are_followed(path, monkeypatch):
    with monkeypatch.context() as patch, pytest.raises(TriageUnavailable, match="local drive"):
        patch.setattr(files.os, "lstat", lambda p: pytest.fail("looked at a remote path"))
        local_path(Path(path), "model folder")


@windows
@pytest.mark.parametrize("target", [r"\\server\share", r"\\?\UNC\server\share", r"\??\UNC\server\share"])
def test_a_link_to_a_server_is_read_but_never_followed(tmp_path, monkeypatch, target):
    (tmp_path / "real").mkdir()
    link_folder(tmp_path / "link", tmp_path / "real")
    with monkeypatch.context() as patch, pytest.raises(TriageUnavailable, match="local drive"):
        patch.setattr(files.os, "readlink", lambda p: target)
        for name in ("open", "stat", "scandir"):
            patch.setattr(files.os, name, lambda *a, **k: pytest.fail("opened something"))
        local_path(tmp_path / "link" / "deeper", "model folder")


@windows
def test_a_mapped_network_drive_is_refused(monkeypatch):
    monkeypatch.setattr(files, "_k32", type("K", (), {"GetDriveTypeW": staticmethod(lambda d: 4)}))
    with pytest.raises(TriageUnavailable, match="local drive"):
        local_path(Path("Z:/model"), "model folder")


def test_a_local_link_above_the_folder_is_resolved(tmp_path):
    (tmp_path / "real" / "deep").mkdir(parents=True)
    link_folder(tmp_path / "link", tmp_path / "real")
    assert local_path(tmp_path / "link" / "deep", "x").samefile(tmp_path / "real" / "deep")
    assert "link" not in local_path(tmp_path / "link" / "deep", "x").parts


def test_links_in_a_circle_end(tmp_path):
    (tmp_path / "a").mkdir()
    link_folder(tmp_path / "b", tmp_path / "a")
    (tmp_path / "a").rmdir()
    link_folder(tmp_path / "a", tmp_path / "b")
    with pytest.raises(TriageUnavailable, match="too many links"):
        local_path(tmp_path / "a" / "x", "x")


def test_a_link_inside_a_trusted_folder_is_refused(tmp_path):
    outside, root = tmp_path / "outside", tmp_path / "root"
    outside.mkdir()
    (outside / "planted.py").write_text("x")
    (root / "Lib").mkdir(parents=True)
    (root / "Lib/a.py").write_text("x")
    assert [p.name for p in local_tree(root)] == ["a.py"]
    link_folder(root / "Lib" / "more", outside)
    with pytest.raises(OSError, match="link"):
        list(local_tree(root))


def test_a_linked_file_is_not_opened(tmp_path):
    (tmp_path / "real").write_bytes(b"x")
    link_file(tmp_path / "link", tmp_path / "real")
    with open_local(tmp_path / "real") as handle:
        assert handle.read() == b"x"
    with pytest.raises(OSError):
        open_local(tmp_path / "link")


def test_a_linked_model_file_is_refused(tmp_path):
    for name in runtime.model_spec().files:
        (tmp_path / f"real-{name}").write_bytes(b"x")
        link_file(tmp_path / name, tmp_path / f"real-{name}")
    with pytest.raises(TriageUnavailable, match="ordinary local file"), ExitStack() as held:
        runtime.verify_model(tmp_path, held)


def test_a_folder_is_not_a_file(tmp_path):
    with pytest.raises(OSError):
        open_local(tmp_path)


@windows
def test_an_open_file_cannot_be_changed(tmp_path):
    path = tmp_path / "a"
    path.write_bytes(b"x")
    with open_local(path):
        for change in (lambda: path.write_bytes(b"y"), path.unlink, lambda: path.rename(tmp_path / "b")):
            with pytest.raises(OSError):
                change()
        assert path.read_bytes() == b"x"
    path.write_bytes(b"y")


# ---- the cache ----------------------------------------------------------------------------------


def filled(cfg, folder: Path) -> Path:
    triaged(cfg, Fake(FLAG), clean(), cache=ScoreCache(folder))
    (entry,) = folder.rglob("*.json")
    return entry


def computed_again(cfg, folder: Path) -> bool:
    backend = Fake(FLAG)
    _, composed, _ = triaged(cfg, backend, clean(), cache=ScoreCache(folder))
    assert composed.triage.findings
    return backend.calls == 1


def test_an_oversized_entry_is_not_read_whole(cfg, tmp_path, monkeypatch):
    entry = filled(cfg, tmp_path)
    assert not computed_again(cfg, tmp_path)
    entry.write_bytes(entry.read_bytes() + b" " * 50_000_000)  # still valid JSON
    sizes = []
    real = files.open_local

    def watched(path):
        handle = real(path)

        class Reader:
            __enter__ = lambda self: self  # noqa: E731
            __exit__ = lambda self, *_: handle.close()  # noqa: E731

            def read(self, n):
                sizes.append(n)
                return handle.read(n)

        return Reader()

    monkeypatch.setattr("voice_trust.triage.cache.open_local", watched)
    assert computed_again(cfg, tmp_path)
    assert sizes and max(sizes) < 10_000


def test_linked_entries_and_folders_are_not_used(cfg, tmp_path):
    entry = filled(cfg, tmp_path / "one")
    (tmp_path / "two").mkdir()
    link_folder(tmp_path / "two" / entry.parent.name, entry.parent)
    before = entry.read_bytes()
    assert computed_again(cfg, tmp_path / "two")
    assert entry.read_bytes() == before
    moved = entry.with_suffix(".moved")
    entry.rename(moved)
    link_file(entry, moved)
    assert computed_again(cfg, tmp_path / "one")


@windows
def test_the_cache_refuses_a_network_folder():
    with pytest.raises(TriageUnavailable, match="local drive"):
        ScoreCache(Path(r"\\server\share\cache"))


def test_only_this_user_can_open_the_cache(cfg, tmp_path):
    entry = filled(cfg, tmp_path)
    if sys.platform != "win32":
        assert os.stat(entry.parent).st_mode & 0o077 == 0
        return

    def listed(path: Path) -> list[str]:
        out = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True).stdout
        return [x.replace(str(path), "").strip() for x in out.splitlines()[:-1] if ":" in x]

    user = subprocess.run(["whoami"], capture_output=True, text=True, check=True).stdout.strip()
    mine = listed(entry.parent)
    assert len(mine) == 2 and any(user.casefold() in x.casefold() for x in mine)
    assert not any("(I)" in x for x in mine)  # nothing inherited from the folder above
    assert len(listed(entry)) == 2
    above = subprocess.run(["icacls", str(tmp_path)], capture_output=True, text=True, check=True).stdout
    ScoreCache(tmp_path).put("0" * 64, [1])
    assert subprocess.run(["icacls", str(tmp_path)], capture_output=True, text=True).stdout == above
    assert json.loads(entry.read_text())["scores"]
