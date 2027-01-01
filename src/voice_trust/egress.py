"""In-process egress guard.

This intercepts accidental network and subprocess use through CPython audit events. It is NOT a
sandbox: native code can bypass audit hooks, and a socket that was already open stays usable.
voice-trust's own code never opens a socket; the guard matters when a third-party agent, adapter or
judge is loaded. The local triage model does not rely on it: see `triage/sandbox_win.py`.

Creating an IP socket is refused, not just connecting one. `connect` and `sendto` resolve a host name
before they raise their audit event, so waiting for that event would let the DNS query out. On Windows
asyncio connects without raising one at all.
"""

from __future__ import annotations

import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from voice_trust.errors import EgressBlocked

_BLOCKED = frozenset(
    {
        "socket.connect",
        "socket.bind",
        "socket.sendto",
        "socket.sendmsg",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.spawn",
        "os.startfile",
        "_winapi.CreateProcess",
    }
)
_LOCAL_FAMILIES = frozenset({getattr(socket, "AF_UNIX", None)} - {None})


class _Guard:
    attempts = 0


_lock = threading.RLock()
_active: set[_Guard] = set()  # every open guard, so that overlapping ones cannot switch each other off
_installed = False


def _hook(event: str, args: tuple) -> None:
    if not _active:
        return
    if event == "socket.__new__":
        if args[1] in _LOCAL_FAMILIES:
            return
    elif event not in _BLOCKED:
        return
    with _lock:
        for g in _active:
            g.attempts += 1
    raise EgressBlocked(f"blocked by the egress guard: {event}")


@contextmanager
def guard(enabled: bool = True) -> Iterator[None]:
    """Block egress in this process for the duration of the context.

    An attempt fails the command even if the calling code swallowed the exception.
    """
    global _installed
    if not enabled:
        yield
        return
    mine = _Guard()
    with _lock:
        if not _installed:
            sys.addaudithook(_hook)
            _installed = True
        _active.add(mine)
    try:
        yield
    finally:
        with _lock:
            _active.discard(mine)
    if mine.attempts:
        raise EgressBlocked("code running in this process attempted network or subprocess access")
