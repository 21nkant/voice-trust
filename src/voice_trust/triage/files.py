"""Opens files that are certainly on this computer, and keeps them from changing while they are in use.

The container keeps the worker off the network, but this process opens the model, runtime and cache files
itself. A link inside a local folder can lead to a file server, and opening it is network traffic that no
socket hook sees. So paths are followed one step at a time, links are read and never opened, and every file
is opened in a way that does not follow a last link. On Windows, an open file cannot be written, renamed or
deleted by anybody until it is closed.
"""

from __future__ import annotations

import ctypes
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from voice_trust.triage.backend import TriageUnavailable

_REPARSE = 0x400
_LINKS = {0xA000000C, 0xA0000003}  # symbolic link, junction
_LOCAL_DRIVES = {2, 3, 5, 6}  # removable, fixed, optical, RAM

if sys.platform == "win32":
    import msvcrt
    from ctypes import wintypes as w

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _k32.GetDriveTypeW.argtypes = [w.LPCWSTR]
    _k32.CreateFileW.restype = w.HANDLE
    _k32.CreateFileW.argtypes = [
        w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE,
    ]  # fmt: skip
    _k32.GetFinalPathNameByHandleW.argtypes = [w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD]
    _k32.GetCurrentProcess.restype = w.HANDLE
    _k32.CloseHandle.argtypes = [w.HANDLE]
    _k32.LocalFree.argtypes = [ctypes.c_void_p]
    _adv.OpenProcessToken.argtypes = [w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE)]
    _adv.GetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
    _adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    _adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        w.LPCWSTR, w.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]  # fmt: skip
    _adv.SetFileSecurityW.argtypes = [w.LPCWSTR, w.DWORD, ctypes.c_void_p]


def is_link(info: os.stat_result) -> bool:
    """A link, a junction, a mount point or an online-only cloud file."""
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _REPARSE)


def _on_local_drive(text: str) -> bool:
    if sys.platform != "win32":
        return not text.startswith("//")
    drive = os.path.splitdrive(text)[0]
    return len(drive) == 2 and drive[1] == ":" and _k32.GetDriveTypeW(drive + "\\") in _LOCAL_DRIVES


def local_path(path: Path, what: str) -> Path:
    """`path` with every link replaced by its target, without ever opening anything that is not local."""
    text = os.path.abspath(path)
    for _ in range(40):
        if not _on_local_drive(text):
            raise TriageUnavailable(f"the {what} must be on a local drive, not a network location")
        root, *parts = Path(text).parts
        at = root
        for n, part in enumerate(parts):
            at = os.path.join(at, part)
            try:
                info = os.lstat(at)
            except OSError:
                return Path(text)  # nothing there yet, so nothing beyond it can be a link
            if not is_link(info):
                continue
            if not stat.S_ISLNK(info.st_mode) and getattr(info, "st_reparse_tag", 0) not in _LINKS:
                raise TriageUnavailable(f"the {what} must be in an ordinary folder, not in online storage")
            target = os.readlink(at).removeprefix("\\\\?\\").removeprefix("\\??\\")
            if target.upper().startswith("UNC\\"):
                target = "\\\\" + target[4:]
            text = os.path.abspath(os.path.join(os.path.dirname(at), target, *parts[n + 1 :]))
            break
        else:
            return Path(text)
    raise TriageUnavailable(f"the {what} has too many links in its path")


def open_local(path: Path) -> BinaryIO:
    """Open an ordinary file for reading. `path` comes from `local_path` or `local_tree`. Raises OSError."""
    if sys.platform != "win32":
        handle = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            handle.close()
            raise OSError("not an ordinary file")
        return handle
    # Read access, shared with readers only. 0x00200000: open a link itself instead of its target.
    raw = _k32.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x00200000, None)
    if raw in (None, w.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    handle = os.fdopen(msvcrt.open_osfhandle(raw, os.O_RDONLY), "rb")
    buffer = ctypes.create_unicode_buffer(32_768)
    size = _k32.GetFinalPathNameByHandleW(raw, buffer, len(buffer), 0)
    final = buffer.value.removeprefix("\\\\?\\")
    info = os.fstat(handle.fileno())
    if not 0 < size < len(buffer) or not _on_local_drive(final) or is_link(os.lstat(path)):
        handle.close()
        raise OSError("not a local file")
    if not stat.S_ISREG(info.st_mode):
        handle.close()
        raise OSError("not an ordinary file")
    return handle


def local_tree(folder: Path) -> Iterator[Path]:
    """Every file below `folder`. Raises OSError at the first link, before looking behind it."""
    pending = [folder]
    while pending:
        at = pending.pop()
        if is_link(os.lstat(at)):
            raise OSError("a link inside a trusted folder")
        with os.scandir(at) as entries:
            for entry in entries:
                info = os.lstat(entry.path)
                if is_link(info):
                    raise OSError("a link inside a trusted folder")
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(entry.path))
                else:
                    yield Path(entry.path)


def unlinked_path(path: Path, what: str) -> Path:
    """`path` itself, or an error if any part of it is a link. For places where files get deleted."""
    plain = Path(os.path.abspath(path))
    if local_path(plain, what) != plain:
        raise TriageUnavailable(f"the {what} must not be behind a link or junction: {plain}")
    return plain


@contextmanager
def held_folder(folder: Path, what: str) -> Iterator[None]:
    """Keep a folder where it is. On Windows, neither it nor a folder above it can be replaced meanwhile."""
    raw = None
    if sys.platform == "win32":
        # Listing access, shared with readers and writers but not for deletion or renaming. Asking only for
        # attributes would not be enough: Windows then ignores what may be shared.
        # 0x02200000: open folders too, and a link itself instead of its target.
        raw = _k32.CreateFileW(str(folder), 0x1, 3, None, 3, 0x02200000, None)
        if raw in (None, w.HANDLE(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        unlinked_path(folder, what)  # only now, when the answer can no longer change
        yield
    finally:
        if raw is not None:
            _k32.CloseHandle(raw)


def _user_sid() -> str:
    token, size, text = w.HANDLE(), w.DWORD(), ctypes.c_void_p()
    if not _adv.OpenProcessToken(_k32.GetCurrentProcess(), 0x8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        buffer = ctypes.create_string_buffer(256)
        if not _adv.GetTokenInformation(token, 1, buffer, len(buffer), ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        sid = ctypes.c_void_p.from_buffer(buffer)
        if not _adv.ConvertSidToStringSidW(sid, ctypes.byref(text)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.wstring_at(text)
        finally:
            _k32.LocalFree(text)
    finally:
        _k32.CloseHandle(token)


def private_folder(folder: Path) -> None:
    """Create a folder that only this user and the system can open. Raises OSError.

    Unix permission bits mean nothing to Windows, so there it gets an access list of its own.
    """
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if is_link(os.lstat(folder)):
        raise OSError("a link instead of a folder")
    if sys.platform != "win32":
        os.chmod(folder, 0o700)
        return
    rules = f"D:P(A;OICI;FA;;;{_user_sid()})(A;OICI;FA;;;SY)"
    descriptor = ctypes.c_void_p()
    if not _adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        rules, 1, ctypes.byref(descriptor), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # 0x4: the access list. 0x80000000: and nothing is inherited from the folder above.
        if not _adv.SetFileSecurityW(str(folder), 0x80000004, descriptor):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _k32.LocalFree(descriptor)
