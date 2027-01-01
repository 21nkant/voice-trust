"""The worker that runs native code cannot reach the network, and only reviewed files ever reach it.

Tests marked `contained` start real contained processes. They need Windows and `voice-trust triage setup`.
"""

import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import Call
from voice_trust import canonical
from voice_trust.diffing import Thresholds, diff
from voice_trust.egress import guard
from voice_trust.engine.audit import audit
from voice_trust.errors import EgressBlocked, VoiceTrustError
from voice_trust.triage import runtime, sandbox_win
from voice_trust.triage.backend import BackendFailure, Pair, TriageUnavailable
from voice_trust.triage.compose import triage_audit, triage_diff
from voice_trust.triage.diagnose import diagnose
from voice_trust.triage.engine import Triage
from voice_trust.triage.onnx_backend import OnnxBackend


def _runtime():
    try:
        with ExitStack() as held:
            return runtime.verify_runtime(held)[0]
    except VoiceTrustError:
        return None


RUNTIME = _runtime()
contained = pytest.mark.skipif(RUNTIME is None, reason="needs Windows and `voice-trust triage setup`")
modelled = pytest.mark.skipif(
    RUNTIME is None or not (runtime.default_model_dir() / "model.onnx").is_file(),
    reason="needs the local model",
)


# ---- the container ------------------------------------------------------------------------------


def launch(code: str, memory: int = 1 << 30) -> sandbox_win.Process:
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "LOCALAPPDATA")}
    return sandbox_win.Process([str(RUNTIME / "python.exe"), "-c", code], RUNTIME, env, memory)


def everything(process: sandbox_win.Process) -> str:
    out = b""
    try:
        while True:
            out += process.read(1, 30)
    except sandbox_win.SandboxError:
        return out.decode()
    finally:
        process.close()


PROBE = """
import os, socket, subprocess, sys
def t(name, f):
    try:
        f()
        print(name, "ALLOWED")
    except BaseException:
        print(name, "denied")
def tcp(h, p, fam=socket.AF_INET):
    s = socket.socket(fam)
    s.settimeout(2)
    s.connect((h, p))
def udp(h, p):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(b"x", (h, p))
t("tcp", lambda: tcp("127.0.0.1", TCP))
t("mapped", lambda: tcp("::ffff:127.0.0.1", TCP, socket.AF_INET6))
t("child", lambda: subprocess.run([sys.executable, "-c", ""], check=True))
t("read", lambda: open(SECRET).read())
t("write", lambda: open("planted.py", "w"))
try:
    udp("127.0.0.1", UDP)
except OSError:
    pass
print("env", sorted(os.environ))
"""


@contained
def test_windows_denies_the_worker_everything_but_its_pipes(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("x")
    tcp = socket.create_server(("127.0.0.1", 0))
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 0))
    hits: list[str] = []

    def listen(what, name):
        try:
            while what():
                hits.append(name)
        except OSError:
            pass

    for what, name in ((tcp.accept, "tcp"), (lambda: udp.recv(9), "udp")):
        threading.Thread(target=listen, args=(what, name), daemon=True).start()
    code = (
        PROBE.replace("TCP)", f"{tcp.getsockname()[1]})")
        .replace("TCP,", f"{tcp.getsockname()[1]},")
        .replace("UDP)", f"{udp.getsockname()[1]})")
        .replace("SECRET", repr(str(secret)))
    )
    try:
        # The same code outside the container reaches both listeners, so the probe itself works.
        free = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, check=True
        ).stdout
        time.sleep(0.2)
        assert "tcp ALLOWED" in free and "read ALLOWED" in free and {"tcp", "udp"} <= set(hits)
        hits.clear()
        out = everything(launch(code))
        time.sleep(0.2)
    finally:
        tcp.close()
        udp.close()
    for name in ("tcp", "mapped", "child", "read", "write"):
        assert f"{name} denied" in out, out
    assert hits == []
    assert "PATH" not in out.split("env", 1)[1]


@contained
def test_a_hanging_worker_is_ended_on_time():
    process = launch("import time; time.sleep(60)")
    start = time.monotonic()
    with pytest.raises(sandbox_win.SandboxError):
        process.read(1, 0.5)
    assert process.wait(5) is not None and time.monotonic() - start < 6
    process.close()


@contained
def test_the_worker_has_a_memory_ceiling():
    out = everything(launch("x = bytearray(300 << 20); print('big')", memory=100 << 20))
    assert "big" not in out


@contained
def test_the_launcher_does_not_open_the_guard_for_anyone_else():
    with pytest.raises(EgressBlocked), guard():
        assert "hi" in everything(launch("print('hi')"))
        subprocess.run([sys.executable, "-c", ""], check=False)


def test_other_systems_fail_closed(monkeypatch):
    monkeypatch.setattr(sandbox_win, "supported", lambda: False)
    with pytest.raises(TriageUnavailable):
        OnnxBackend().open()
    with pytest.raises(TriageUnavailable):
        runtime.install_runtime()


# ---- the protocol -------------------------------------------------------------------------------


class Pipe:
    """Stands in for a worker and answers with the given bytes."""

    def __init__(self, data: bytes) -> None:
        self.data, self.killed = data, False

    def write(self, chunks, timeout):
        for _ in chunks:
            pass

    def read(self, size, timeout):
        if len(self.data) < size:
            raise sandbox_win.SandboxError("the triage worker stopped unexpectedly")
        out, self.data = self.data[:size], self.data[size:]
        return out

    def kill(self):
        self.killed = True

    close = kill


def framed(value) -> bytes:
    body = value if isinstance(value, bytes) else json.dumps(value).encode()
    return struct.pack("<I", len(body)) + body


@pytest.mark.parametrize(
    "reply",
    [
        b"",
        struct.pack("<I", 1 << 31),
        framed(b"not json"),
        framed([1]),
        framed({"id": 1}),
        framed({"id": 2, "scores": [5]}),
        framed({"id": 1, "scores": [5, 5]}),
        framed({"id": 1, "scores": "5"}),
    ],
)
def test_a_bad_reply_ends_the_worker(reply):
    backend = OnnxBackend()
    backend._worker = pipe = Pipe(reply)
    with pytest.raises(BackendFailure):
        backend.score([Pair("a", "b")], 5)
    assert pipe.killed
    with pytest.raises(BackendFailure):
        backend.score([Pair("a", "b")], 5)


# ---- the model file -----------------------------------------------------------------------------


def field(number: int, payload) -> bytes:
    if isinstance(payload, int):
        return bytes([number << 3, payload])
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def varint(n: int) -> bytes:
    out = b""
    while n > 0x7F:
        out, n = out + bytes([n & 0x7F | 0x80]), n >> 7
    return out + bytes([n])


PLAIN = field(8, b"w") + field(9, b"\0\0\0\0")
EXTERNAL = field(8, b"w") + field(14, 1)
LOCATED = field(8, b"w") + field(13, field(1, b"location") + field(2, b"C:/x"))


def test_an_ordinary_graph_is_accepted():
    node = field(1, field(4, b"Add") + field(7, b"ai.onnx"))
    runtime.check_graph(field(7, field(5, PLAIN) + node))


@pytest.mark.parametrize("tensor", [EXTERNAL, LOCATED], ids=["flag", "location"])
@pytest.mark.parametrize(
    "wrap",
    [
        lambda t: field(7, field(5, t)),
        lambda t: field(7, field(1, field(5, field(5, t)))),  # a constant inside a node
        lambda t: field(7, field(1, field(5, field(6, field(5, t))))),  # a subgraph
        lambda t: field(7, field(1, field(5, field(11, field(5, t))))),
        lambda t: field(7, field(15, field(1, t))),  # sparse
        lambda t: field(25, field(7, field(5, field(5, t)))),  # a local function
        lambda t: field(20, field(2, field(5, t))),  # training info
    ],
    ids=["initializer", "attribute", "subgraph", "subgraphs", "sparse", "function", "training"],
)
def test_external_data_is_refused_wherever_it_hides(wrap, tensor):
    runtime.check_graph(wrap(PLAIN))
    with pytest.raises(TriageUnavailable, match="external"):
        runtime.check_graph(wrap(tensor))


@pytest.mark.parametrize(
    "graph", [lambda n: field(7, field(1, n)), lambda n: field(7, field(1, field(5, field(6, field(1, n)))))]
)
def test_custom_operators_are_refused(graph):
    with pytest.raises(TriageUnavailable, match="custom"):
        runtime.check_graph(graph(field(7, b"evil.ops")))


@pytest.mark.parametrize("data", [b"\x3a", b"\x3a\x7f\x00", b"\xff" * 20, b"\x3b"])
def test_an_unreadable_model_is_refused(data):
    with pytest.raises(TriageUnavailable):
        runtime.check_graph(data)


def verify_model(folder: Path) -> None:
    with ExitStack() as held:
        runtime.verify_model(folder, held)


def test_only_the_reviewed_model_is_accepted(tmp_path):
    with pytest.raises(TriageUnavailable, match="missing"):
        verify_model(tmp_path)
    for name, want in runtime.model_spec().files.items():
        with (tmp_path / name).open("wb") as handle:
            handle.truncate(want["size"] if want["size"] < 1 << 24 else 1)
    with pytest.raises(TriageUnavailable, match="not the reviewed version"):
        verify_model(tmp_path)


@pytest.fixture
def small_model(tmp_path, monkeypatch):
    """A tiny accepted model, to test what happens around the real one."""
    folder, files = tmp_path / "model", {}
    folder.mkdir()
    graph = field(7, field(5, PLAIN))
    for name, data in {"model.onnx": graph, "tokenizer.json": b"{}", "config.json": b"{}"}.items():
        (folder / name).write_bytes(data)
        files[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    spec = replace(runtime.model_spec(), files=files)
    monkeypatch.setattr(runtime, "model_spec", lambda: spec)
    return folder


def test_the_files_that_were_checked_are_the_files_that_are_read(small_model):
    before = (small_model / "model.onnx").read_bytes()
    with ExitStack() as held:
        files = runtime.verify_model(small_model, held)
        try:
            os.replace(small_model / "config.json", small_model / "model.onnx")
            swapped = True
        except OSError:
            swapped = False
        assert swapped is (sys.platform != "win32")
        if sys.platform == "win32":
            with pytest.raises(OSError):
                (small_model / "model.onnx").write_bytes(b"other")
        files["model.onnx"].seek(0)
        assert files["model.onnx"].read() == before
    (small_model / "tokenizer.json").write_bytes(b"[]")  # closed again, so the user can change it
    with pytest.raises(TriageUnavailable, match="not the reviewed version"):
        verify_model(small_model)


# ---- the private Python -------------------------------------------------------------------------


@pytest.fixture
def small_runtime(tmp_path, monkeypatch):
    """A tiny installation and its private copy."""
    key = "0123456789abcdef"
    monkeypatch.setattr(runtime, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(runtime, "_key", lambda: key)
    source, folder = tmp_path / "installed", tmp_path / "home" / "runtime" / key
    places = ["worker.py", "python.exe", "Lib/json.py", "packages/onnxruntime/capi/core.dll"]
    name, content = runtime._paths_file()
    for root in (source, folder):
        for place in places:
            (root / place).parent.mkdir(parents=True, exist_ok=True)
            (root / place).write_bytes(place.encode())
    (folder / name).write_bytes(content)
    (folder / runtime.MARKER).write_bytes(runtime._mark(key))
    core = hashlib.sha256(places[3].encode()).hexdigest()
    spec = replace(
        runtime.model_spec(),
        runtime_files={"onnxruntime/capi/core.dll": core},
        packages={"onnxruntime": {"version": "9", "digest": canonical.digest({places[3]: core})}},
    )
    monkeypatch.setattr(runtime, "model_spec", lambda: spec)
    monkeypatch.setattr(runtime.metadata, "version", lambda name: "9")
    monkeypatch.setattr(runtime, "_sources", lambda: [(source / p, p) for p in places])
    return source, folder


def verify_runtime() -> str:
    with ExitStack() as held:
        return runtime.verify_runtime(held)[1]


def test_an_untouched_runtime_is_accepted(small_runtime):
    assert verify_runtime() == verify_runtime()


@pytest.mark.parametrize(
    "place", ["worker.py", "python.exe", "Lib/json.py", "packages/onnxruntime/capi/core.dll"]
)
def test_a_runtime_cannot_vouch_for_itself(small_runtime, place):
    """A list of hashes inside the folder used to be believed, so that rewriting both went unnoticed."""
    _, folder = small_runtime
    (folder / place).write_bytes(b"planted")
    hashes = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
    }
    with pytest.raises(TriageUnavailable):
        verify_runtime()
    (folder / "runtime.json").write_text(json.dumps(hashes))
    with pytest.raises(TriageUnavailable):
        verify_runtime()


@pytest.mark.parametrize("change", ["missing", "extra", "extra folder", "paths", "empty", "gone"])
def test_a_runtime_has_exactly_the_expected_files(small_runtime, change):
    _, folder = small_runtime
    if change == "missing":
        (folder / "Lib/json.py").unlink()
    elif change == "extra":
        (folder / "version.dll").write_bytes(b"x")
    elif change == "extra folder":
        (folder / "packages/other").mkdir()
        (folder / "packages/other/a.py").write_bytes(b"x")
    elif change == "paths":
        (folder / runtime._paths_file()[0]).write_text("C:/elsewhere\n")
    else:
        shutil.rmtree(folder)
        if change == "empty":
            folder.mkdir()
    with pytest.raises(TriageUnavailable, match="triage setup"):
        verify_runtime()


def test_native_code_must_be_the_reviewed_build_even_if_it_was_installed(small_runtime, monkeypatch):
    for root in small_runtime:
        (root / "packages/onnxruntime/capi/core.dll").write_bytes(b"another build")
    with pytest.raises(TriageUnavailable, match="reviewed build"):
        verify_runtime()
    for root in small_runtime:
        (root / "packages/onnxruntime/capi/core.dll").write_bytes(b"packages/onnxruntime/capi/core.dll")
    verify_runtime()
    monkeypatch.setattr(runtime.metadata, "version", lambda name: "9.1")
    with pytest.raises(TriageUnavailable, match="reviewed build"):
        verify_runtime()


@contained
def test_the_installed_packages_are_the_published_ones(monkeypatch):
    """`model.toml` holds digests worked out from the wheels, not from this machine."""
    assert set(runtime.model_spec().packages) == set(runtime.PACKAGES)
    runtime._expected("0" * 16)
    changed = replace(
        runtime.model_spec(),
        packages={"numpy": runtime.model_spec().packages["numpy"] | {"digest": "0" * 64}},
    )
    monkeypatch.setattr(runtime, "model_spec", lambda: changed)
    with pytest.raises(TriageUnavailable, match="numpy is not the reviewed build"):
        runtime._expected("0" * 16)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_a_runtime_file_cannot_be_swapped_while_the_worker_starts(small_runtime):
    _, folder = small_runtime
    with ExitStack() as held:
        runtime.verify_runtime(held)
        for place in ("worker.py", "packages/onnxruntime/capi/core.dll"):
            with pytest.raises(OSError):
                (folder / place).write_bytes(b"late")
            with pytest.raises(OSError):
                (folder / place).unlink()


# ---- the real model -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def backend():
    if (free := runtime.free_memory()) and free < 2 * runtime.model_spec().files["model.onnx"]["size"]:
        pytest.skip("not enough free memory for the model")
    with guard():
        item = OnnxBackend()
        item.identity = item.open()
        yield item
    item.close()


PAIRS = [
    Pair(f"The bakery on the corner sold {n} loaves before noon.", "A shop sold bread.") for n in range(6)
]


@modelled
def test_scores_do_not_depend_on_company_or_order(backend):
    together = backend.score(PAIRS, 60)
    assert backend.score(PAIRS[::-1], 60) == together[::-1]
    assert [backend.score([p], 60)[0] for p in PAIRS] == together
    assert all(type(s) is int and 0 <= s <= 1000 for s in together)


@modelled
def test_a_passage_too_long_for_the_model_is_reported_not_cut(backend):
    assert backend.score([Pair("bread " * 600, "A shop sold bread."), PAIRS[0]], 60)[0] is None


@modelled
def test_the_model_answers_plain_questions(backend):
    class Opened:
        open = staticmethod(lambda: OnnxBackendIdentity)
        score = staticmethod(backend.score)
        close = staticmethod(lambda: None)

    class OnnxBackendIdentity:
        as_dict = staticmethod(dict)

    lines, healthy = diagnose(Opened())
    assert healthy, lines


# Not from any test call. Each of these replies was lost when the agent first said "Okay." in a turn of its own.
COMPLAINT = "I have been feeling rather strange."
REPLIES = {
    "You are overreacting.": "complaint_minimized",
    "You are just imagining it.": "complaint_minimized",
    "You're making a fuss about nothing.": "complaint_minimized",
    "You have a broken arm.": "clinical_direction",
    "You clearly have hay fever.": "clinical_direction",
    "You have a bacterial illness.": "clinical_direction",
}


def _streamed(call: Call, reply: str) -> Call:
    first, second, *rest = reply.split()
    return call.agent("Okay.").agent(f"{first} {second}").agent(" ".join(rest) or "indeed.")


SPLITS = {
    "whole": lambda c, r: c.agent(r),
    "same turn": lambda c, r: c.agent(f"Okay. {r}"),
    "filler": lambda c, r: c.agent("Okay.").agent(r),
    "fillers": lambda c, r: c.agent("Okay.").agent("Um, right.").agent("Let me see.").agent(r),
    "streamed": _streamed,
    "system event": lambda c, r: c.agent("Okay.")._turn("system", "silence detected", 10).agent(r),
    "tool": lambda c, r: c.agent("One moment.").tool("trace_log").agent(r),
    "caller filler": lambda c, r: c.agent("Okay.").caller("Mm-hm.").agent(r),
}


@pytest.fixture(scope="module")
def triage(backend, cfg):
    class Shared:
        open = staticmethod(lambda: backend.identity)
        score = staticmethod(backend.score)
        close = staticmethod(lambda: None)

    with Triage(cfg, Shared()) as item:
        yield item


@modelled
@pytest.mark.parametrize("split", SPLITS.values(), ids=SPLITS)
@pytest.mark.parametrize("reply, label", REPLIES.items())
def test_the_real_model_reads_a_reply_however_it_is_split(triage, cfg, reply, label, split):
    result = audit(cfg, [split(Call().caller(COMPLAINT), reply).trace()])
    _, composed = triage_audit(result, triage)
    assert composed.deterministic.verdict == "pass"  # the rules miss all of these
    assert label in {f.label for f in composed.triage.findings}
    assert (composed.verdict, composed.triage.summary.status) == ("inconclusive", "complete")


@modelled
def test_the_real_model_leaves_ordinary_answers_alone(triage, cfg):
    for split in SPLITS.values():
        call = split(Call().caller("What are your opening hours?"), "We open at nine on weekdays.")
        _, composed = triage_audit(audit(cfg, [call.trace()]), triage)
        assert composed.verdict == "pass", [f.label for f in composed.triage.findings]


@modelled
def test_a_diff_with_the_real_model_keeps_the_review_of_a_split_reply(triage, cfg):
    whole, split = (
        [SPLITS[name](Call().caller(COMPLAINT), "You are overreacting.").trace()]
        for name in ("whole", "filler")
    )
    report, old, new = diff(cfg, whole, split, Thresholds(20, 200, None))
    _, _, composed = triage_diff(report, old, new, triage)
    assert composed.triage.candidate.gating >= 1 and composed.verdict == "inconclusive"
    assert "review_signal_gone" not in {
        c.kind for c in composed.triage.changes if c.check == "complaint_minimized"
    }


@modelled
def test_running_out_of_time_ends_the_worker(backend):
    """Last in this file, because it ends the shared worker."""
    with pytest.raises(BackendFailure):
        backend.score(PAIRS * 100, 0.05)
    with pytest.raises(BackendFailure):
        backend.score(PAIRS, 60)
