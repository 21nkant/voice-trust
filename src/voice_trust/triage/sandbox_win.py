"""Starts one process that Windows itself keeps off the network.

Python audit hooks cannot see native code, so they cannot prove that an inference library stays offline.
An AppContainer without capabilities can: the kernel refuses its sockets, including loopback, whatever the
code inside tries. A job object adds a memory ceiling, forbids child processes and ends the worker with
its parent. The worker inherits three handles (stdin, stdout, a null stderr) and no environment.

This is the only place in voice-trust that starts a process for triage. It does not loosen the egress guard.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import queue
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from voice_trust.errors import VoiceTrustError

CONTAINER = "voice-trust.triage"
_SUSPENDED, _EXTENDED, _NO_CONSOLE, _UNICODE_ENV = 0x4, 0x80000, 0x8, 0x400
_ATTR_HANDLES, _ATTR_SECURITY, _ATTR_CHILDREN = 0x00020002, 0x00020009, 0x0002000E
_LIMIT_ACTIVE, _LIMIT_MEMORY, _LIMIT_NO_DIALOG, _LIMIT_KILL = 0x8, 0x100, 0x400, 0x2000
_TOKEN_QUERY, _IS_APPCONTAINER, _CAPABILITIES = 0x8, 29, 30


class SandboxError(VoiceTrustError):
    """The isolated worker could not be started, or its isolation could not be confirmed."""


def supported() -> bool:
    return sys.platform == "win32" and sys.maxsize > 2**32


if sys.platform == "win32":
    from ctypes import wintypes as w

    class _Startup(ctypes.Structure):
        _fields_ = [
            ("cb", w.DWORD),
            ("reserved", w.LPWSTR),
            ("desktop", w.LPWSTR),
            ("title", w.LPWSTR),
            *[(n, w.DWORD) for n in ("x", "y", "xs", "ys", "xc", "yc", "fill", "flags")],
            ("show", w.WORD),
            ("cb2", w.WORD),
            ("reserved2", ctypes.c_void_p),
            ("stdin", w.HANDLE),
            ("stdout", w.HANDLE),
            ("stderr", w.HANDLE),
        ]

    class _StartupEx(ctypes.Structure):
        _fields_ = [("info", _Startup), ("attributes", ctypes.c_void_p)]

    class _Process(ctypes.Structure):
        _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]

    class _Security(ctypes.Structure):
        _fields_ = [
            ("sid", ctypes.c_void_p),
            ("capabilities", ctypes.c_void_p),
            ("count", w.DWORD),
            ("reserved", w.DWORD),
        ]

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64),
            ("job_time", ctypes.c_int64),
            ("flags", w.DWORD),
            ("min_set", ctypes.c_size_t),
            ("max_set", ctypes.c_size_t),
            ("active", w.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class _Limits(ctypes.Structure):
        _fields_ = [
            ("basic", _Basic),
            ("io", ctypes.c_uint64 * 6),
            ("process_memory", ctypes.c_size_t),
            ("job_memory", ctypes.c_size_t),
            ("peak_process", ctypes.c_size_t),
            ("peak_job", ctypes.c_size_t),
        ]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _env = ctypes.WinDLL("userenv", use_last_error=True)
    _P, _H, _D, _Z = ctypes.c_void_p, w.HANDLE, w.DWORD, ctypes.c_size_t

    def _declare(lib, name, result, *args):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, args
        return f

    _create_pipe = _declare(_k32, "CreatePipe", w.BOOL, _P, _P, _P, _D)
    _set_handle = _declare(_k32, "SetHandleInformation", w.BOOL, _H, _D, _D)
    _close = _declare(_k32, "CloseHandle", w.BOOL, _H)
    _attr_init = _declare(_k32, "InitializeProcThreadAttributeList", w.BOOL, _P, _D, _D, _P)
    _attr_set = _declare(_k32, "UpdateProcThreadAttribute", w.BOOL, _P, _D, _Z, _P, _Z, _P, _P)
    _attr_free = _declare(_k32, "DeleteProcThreadAttributeList", None, _P)
    _create = _declare(
        _k32, "CreateProcessW", w.BOOL, w.LPCWSTR, _P, _P, _P, w.BOOL, _D, _P, w.LPCWSTR, _P, _P
    )
    _job_create = _declare(_k32, "CreateJobObjectW", _H, _P, w.LPCWSTR)
    _job_set = _declare(_k32, "SetInformationJobObject", w.BOOL, _H, ctypes.c_int, _P, _D)
    _job_get = _declare(_k32, "QueryInformationJobObject", w.BOOL, _H, ctypes.c_int, _P, _D, _P)
    _job_assign = _declare(_k32, "AssignProcessToJobObject", w.BOOL, _H, _H)
    _job_kill = _declare(_k32, "TerminateJobObject", w.BOOL, _H, w.UINT)
    _resume = _declare(_k32, "ResumeThread", _D, _H)
    _kill = _declare(_k32, "TerminateProcess", w.BOOL, _H, w.UINT)
    _wait = _declare(_k32, "WaitForSingleObject", _D, _H, _D)
    _exit_code = _declare(_k32, "GetExitCodeProcess", w.BOOL, _H, _P)
    _local_free = _declare(_k32, "LocalFree", _P, _P)
    _open_token = _declare(_adv, "OpenProcessToken", w.BOOL, _H, _D, _P)
    _token_info = _declare(_adv, "GetTokenInformation", w.BOOL, _H, ctypes.c_int, _P, _D, _P)
    _sid_text = _declare(_adv, "ConvertSidToStringSidW", w.BOOL, _P, _P)
    _free_sid = _declare(_adv, "FreeSid", _P, _P)
    _derive = _declare(_env, "DeriveAppContainerSidFromAppContainerName", ctypes.c_long, w.LPCWSTR, _P)
    _register = _declare(
        _env, "CreateAppContainerProfile", ctypes.c_long, w.LPCWSTR, w.LPCWSTR, w.LPCWSTR, _P, _D, _P
    )
    _unregister = _declare(_env, "DeleteAppContainerProfile", ctypes.c_long, w.LPCWSTR)


def _check(ok: object, step: str) -> None:
    if not ok:
        raise SandboxError(f"cannot isolate the triage worker ({step}, error {ctypes.get_last_error()})")


def container_sid() -> str:
    """The container's identity, derived from its name."""
    sid, text = ctypes.c_void_p(), ctypes.c_wchar_p()
    _check(_derive(CONTAINER, ctypes.byref(sid)) == 0, "container name")
    try:
        _check(_sid_text(sid, ctypes.byref(text)), "container identity")
        value = str(text.value)
        _local_free(ctypes.cast(text, ctypes.c_void_p))
        return value
    finally:
        _free_sid(sid)


def register() -> None:
    """Create the container for the current user, without any capability. Needs no administrator rights."""
    sid = ctypes.c_void_p()
    text = "voice-trust triage worker"
    result = _register(CONTAINER, text, text, None, 0, ctypes.byref(sid)) & 0xFFFFFFFF
    if sid:
        _free_sid(sid)
    if result not in (0, 0x800700B7):  # created, or already there
        raise SandboxError(f"cannot create the worker's container (error {result:#x})")


def unregister() -> None:
    _unregister(CONTAINER)


class Process:
    """A running worker. Reads are bounded in size and time; closing always ends the process."""

    def __init__(self, argv: Sequence[str], cwd: Path, env: dict[str, str], memory: int) -> None:
        if not supported():
            raise SandboxError("local triage needs 64-bit Windows, which can isolate the worker")
        self._job = self._process = None
        self._in = self._out = None
        handles: list[int] = []
        sid = ctypes.c_void_p()
        attributes = None
        info = _Process()
        try:
            _check(_derive(CONTAINER, ctypes.byref(sid)) == 0, "container name")
            child_in, parent_in = self._pipe(handles)
            parent_out, child_out = self._pipe(handles)
            null = os.open("NUL", os.O_RDWR)
            try:
                import msvcrt

                child_err = msvcrt.get_osfhandle(null)
                for h in (child_in, child_out, child_err):
                    _check(_set_handle(h, 1, 1), "handles")
                size = ctypes.c_size_t()
                _attr_init(None, 3, 0, ctypes.byref(size))
                attributes = ctypes.create_string_buffer(size.value)
                _check(_attr_init(attributes, 3, 0, ctypes.byref(size)), "attributes")
                security = _Security(sid, None, 0, 0)
                inherit = (w.HANDLE * 3)(child_in, child_out, child_err)
                no_children = w.DWORD(1)
                for key, value in (
                    (_ATTR_SECURITY, security),
                    (_ATTR_HANDLES, inherit),
                    (_ATTR_CHILDREN, no_children),
                ):
                    _check(
                        _attr_set(attributes, 0, key, ctypes.byref(value), ctypes.sizeof(value), None, None),
                        "attributes",
                    )
                startup = _StartupEx()
                startup.info.cb = ctypes.sizeof(startup)
                startup.info.flags = 0x100
                startup.info.stdin, startup.info.stdout = child_in, child_out
                startup.info.stderr = child_err
                startup.attributes = ctypes.cast(attributes, ctypes.c_void_p)
                import subprocess

                command = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
                block = ctypes.create_unicode_buffer(
                    "".join(f"{k}={v}\0" for k, v in sorted(env.items())) + "\0"
                )
                flags = _SUSPENDED | _EXTENDED | _NO_CONSOLE | _UNICODE_ENV
                _check(
                    _create(
                        argv[0],
                        command,
                        None,
                        None,
                        True,
                        flags,
                        block,
                        str(cwd),
                        ctypes.byref(startup),
                        ctypes.byref(info),
                    ),
                    "start",
                )
            finally:
                os.close(null)
            self._process = info.process
            self._confirm(info.process)
            self._job = self._limits(memory)
            _check(_job_assign(self._job, info.process), "limits")
            _check(_resume(info.thread) != 0xFFFFFFFF, "resume")
            for h in (child_in, child_out):
                handles.remove(h)
                _close(h)
            self._in = os.fdopen(msvcrt.open_osfhandle(parent_in, 0), "wb", buffering=0)
            handles.remove(parent_in)
            self._out = os.fdopen(msvcrt.open_osfhandle(parent_out, os.O_RDONLY), "rb", buffering=0)
            handles.remove(parent_out)
        except BaseException:
            if info.process:
                _kill(info.process, 1)
            self.close()
            raise
        finally:
            if info.thread:
                _close(info.thread)
            for h in handles:
                _close(h)
            if attributes is not None:
                _attr_free(attributes)
            if sid:
                _free_sid(sid)

    @staticmethod
    def _pipe(handles: list[int]) -> tuple[int, int]:
        read, write = w.HANDLE(), w.HANDLE()
        _check(_create_pipe(ctypes.byref(read), ctypes.byref(write), None, 1 << 20), "pipe")
        handles += [read.value, write.value]
        return read.value, write.value

    @staticmethod
    def _confirm(process: int) -> None:
        """Ask the kernel, before the first instruction runs, whether the process is really contained."""
        token = w.HANDLE()
        _check(_open_token(process, _TOKEN_QUERY, ctypes.byref(token)), "token")
        try:
            inside, size = w.DWORD(), w.DWORD()
            _check(_token_info(token, _IS_APPCONTAINER, ctypes.byref(inside), 4, ctypes.byref(size)), "token")
            buffer = ctypes.create_string_buffer(4096)
            _check(_token_info(token, _CAPABILITIES, buffer, 4096, ctypes.byref(size)), "token")
            if not inside.value or w.DWORD.from_buffer(buffer).value != 0:
                raise SandboxError("the triage worker is not isolated from the network")
        finally:
            _close(token)

    @staticmethod
    def _limits(memory: int) -> int:
        job = _job_create(None, None)
        _check(job, "limits")
        limits = _Limits()
        limits.basic.flags = _LIMIT_ACTIVE | _LIMIT_MEMORY | _LIMIT_NO_DIALOG | _LIMIT_KILL
        limits.basic.active = 1
        limits.process_memory = memory
        if not _job_set(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            _close(job)
            _check(False, "limits")
        return job

    def _timed(self, work, timeout: float):
        """Run blocking pipe work with a deadline. A worker that misses it is ended, which unblocks the pipe."""
        done: queue.SimpleQueue = queue.SimpleQueue()

        def run() -> None:
            try:
                done.put((True, work()))
            except (OSError, ValueError) as exc:
                done.put((False, exc))

        threading.Thread(target=run, daemon=True).start()
        try:
            ok, value = done.get(timeout=max(timeout, 0.001))
        except queue.Empty:
            self.kill()
            raise SandboxError("the triage worker ran out of time") from None
        if not ok:
            self.kill()
            raise SandboxError("the triage worker stopped unexpectedly")
        return value

    def write(self, chunks, timeout: float) -> None:
        def work() -> None:
            for chunk in chunks:
                view = memoryview(chunk)
                while view:
                    view = view[self._in.write(view) :]

        self._timed(work, timeout)

    def read(self, size: int, timeout: float) -> bytes:
        def work() -> bytes:
            out = bytearray()
            while len(out) < size:
                part = self._out.read(size - len(out))
                if not part:
                    raise OSError("closed")
                out += part
            return bytes(out)

        return self._timed(work, timeout)

    @property
    def peak_memory(self) -> int:
        limits = _Limits()
        if not self._job or not _job_get(self._job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None):
            return 0
        return limits.peak_process

    def kill(self) -> None:
        if self._job:
            _job_kill(self._job, 1)
        elif self._process:
            _kill(self._process, 1)

    def wait(self, timeout: float) -> int | None:
        """Exit code, or None if it is still running."""
        if _wait(self._process, int(timeout * 1000)) != 0:
            return None
        code = w.DWORD()
        _exit_code(self._process, ctypes.byref(code))
        return code.value

    def close(self) -> None:
        self.kill()
        if self._process:
            _wait(self._process, 5000)
        for stream in (self._in, self._out):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        for h in (self._process, self._job):
            if h:
                _close(h)
        self._in = self._out = self._process = self._job = None
