"""The in-process guard: no name lookup, no side door through asyncio, no interference between guards."""

import asyncio
import contextlib
import socket
import subprocess
import sys
import threading

import pytest

from voice_trust.egress import guard
from voice_trust.errors import EgressBlocked


@pytest.fixture
def canary():
    """A loopback listener that counts who got through."""
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(0.3)
    hits = []

    def serve():
        while True:
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            hits.append(1)
            conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield server.getsockname()[1], hits
    server.close()
    thread.join(2)


def blocked(action) -> type:
    """What the guarded code itself sees. The guard must also fail the command afterwards."""
    seen: list[type] = []
    with pytest.raises(EgressBlocked), guard():
        try:
            action()
        except BaseException as exc:
            seen.append(type(exc))
    return seen[0]


def _use(family, kind, step):
    with contextlib.closing(socket.socket(family, kind)) as s:
        step(s)


TCP, UDP = socket.SOCK_STREAM, socket.SOCK_DGRAM


@pytest.mark.parametrize(
    "action",
    [
        # These resolved the name before any audit event: the query was out before the guard could object.
        lambda: _use(socket.AF_INET, TCP, lambda s: s.connect(("blocked.invalid", 80))),
        lambda: _use(socket.AF_INET, TCP, lambda s: s.connect_ex(("blocked.invalid", 80))),
        lambda: _use(socket.AF_INET, UDP, lambda s: s.sendto(b"x", ("blocked.invalid", 9))),
        lambda: _use(socket.AF_INET6, TCP, lambda s: s.connect(("::ffff:127.0.0.1", 9))),
        lambda: _use(socket.AF_INET6, TCP, lambda s: s.connect(("::1", 9))),
        lambda: _use(socket.AF_INET, TCP, lambda s: s.bind(("127.0.0.1", 0))),
        lambda: socket.gethostbyname("blocked.invalid"),
        lambda: socket.socketpair(socket.AF_INET),
    ],
)
def test_sockets_are_refused_before_any_lookup(action):
    assert blocked(action) is EgressBlocked  # not gaierror, which would mean that the resolver ran


def test_an_event_loop_made_earlier_cannot_connect(canary):
    port, hits = canary
    loop = asyncio.new_event_loop()

    async def go():
        _, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.close()

    try:
        assert blocked(lambda: loop.run_until_complete(go())) is EgressBlocked
        assert not hits
        loop.run_until_complete(go())  # the same loop does connect once the guard is gone
    finally:
        loop.close()


@pytest.mark.parametrize("name", ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy"])
def test_proxy_settings_are_no_way_out(canary, monkeypatch, name):
    import urllib.request

    port, hits = canary
    monkeypatch.setenv(name, f"http://127.0.0.1:{port}")
    blocked(lambda: urllib.request.urlopen("http://blocked.invalid/", timeout=2))
    assert not hits


def test_processes_are_refused():
    assert blocked(lambda: subprocess.run([sys.executable, "-c", ""], check=False)) is EgressBlocked


def test_overlapping_guards_do_not_switch_each_other_off():
    first, second = guard(), guard()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    with pytest.raises(EgressBlocked):
        socket.socket()
    with pytest.raises(EgressBlocked):
        second.__exit__(None, None, None)
    socket.socket().close()  # and nothing stays blocked afterwards


def test_guards_in_two_threads():
    inside, leave, results = threading.Event(), threading.Event(), []

    def other():
        with contextlib.suppress(EgressBlocked), guard():
            inside.set()
            leave.wait(5)
            try:
                socket.socket()
            except EgressBlocked:
                results.append("blocked")

    thread = threading.Thread(target=other)
    with guard():
        thread.start()
        assert inside.wait(5)
    leave.set()
    thread.join(5)
    assert results == ["blocked"]
