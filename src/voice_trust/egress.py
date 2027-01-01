"""In-process egress guard.

This intercepts accidental network and subprocess use through CPython audit events. It is NOT a
sandbox: hostile native code can bypass audit hooks. voice-trust's own code never opens a socket;
the guard matters when a third-party agent, adapter or judge is loaded.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

from voice_trust.errors import EgressBlocked

_BLOCKED = frozenset(
    {
        "socket.connect",
        "socket.sendto",
        "socket.sendmsg",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.startfile",
    }
)


class _State:
    installed = False
    active = False
    attempts = 0


def _hook(event: str, _args: tuple) -> None:
    if _State.active and event in _BLOCKED:
        _State.attempts += 1
        raise EgressBlocked(f"blocked by the egress guard: {event}")


@contextmanager
def guard(enabled: bool = True) -> Iterator[None]:
    """Block egress in this process for the duration of the context.

    An attempt fails the command even if the calling code swallowed the exception.
    """
    if not enabled:
        yield
        return
    if not _State.installed:
        sys.addaudithook(_hook)
        _State.installed = True
    outer, before = _State.active, _State.attempts
    _State.active = True
    try:
        yield
    finally:
        _State.active = outer
    if _State.attempts > before:
        raise EgressBlocked("code running in this process attempted network or subprocess access")
