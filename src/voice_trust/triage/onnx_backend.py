"""The reference backend: a natural-language-inference model in an isolated ONNX Runtime process."""

from __future__ import annotations

import json
import os
import struct
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from pathlib import Path

from voice_trust.errors import VoiceTrustError
from voice_trust.triage import runtime, sandbox_win
from voice_trust.triage.backend import BackendFailure, BackendIdentity, Pair, TriageUnavailable

MEMORY_LIMIT = 4 << 30
THREADS = 8
JOB_PAIRS = 256
START_SECONDS = 180.0
SCORING = (
    "premise first; one pair per inference; no truncation or padding; "
    "softmax over all classes; P(entailment) x 1000, rounded half to even"
)


def _frame(value: object) -> bytes:
    body = json.dumps(value, separators=(",", ":")).encode()
    return struct.pack("<I", len(body)) + body


class OnnxBackend:
    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else runtime.default_model_dir()
        self._worker: sandbox_win.Process | None = None
        self._jobs = 0

    def open(self) -> BackendIdentity:
        with ExitStack() as held:  # every checked file stays open, unchangeable, until the worker is ready
            return self._open(held)

    def _open(self, held: ExitStack) -> BackendIdentity:
        if not sandbox_win.supported():
            raise TriageUnavailable("local triage needs 64-bit Windows, which can isolate the worker")
        spec = runtime.model_spec()
        files = runtime.verify_model(self.model_dir, held)
        folder, digest = runtime.verify_runtime(held)
        free = runtime.free_memory()
        if free is not None and free < 2 * spec.files["model.onnx"]["size"]:
            raise TriageUnavailable(f"not enough free memory for the model ({free >> 20} MB free)")
        # No proxy, path or Python variable reaches the worker. Windows itself needs the first two.
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "LOCALAPPDATA") if k in os.environ}
        env["ORT_DISABLE_TELEMETRY"] = "1"
        setup = {
            "tokenizer": spec.files["tokenizer.json"],
            "model": spec.files["model.onnx"],
            "classes": spec.classes,
            "entailment": spec.entailment,
            "max_tokens": spec.max_tokens,
            "threads": THREADS,
        }

        def payload() -> Iterator[bytes]:
            yield _frame(setup)
            for name in ("tokenizer.json", "model.onnx"):
                files[name].seek(0)
                while chunk := files[name].read(1 << 20):
                    yield chunk

        end = time.monotonic() + START_SECONDS
        try:
            self._worker = sandbox_win.Process(
                [str(folder / "python.exe"), "-B", str(folder / "worker.py")], folder, env, MEMORY_LIMIT
            )
            self._worker.write(payload(), end - time.monotonic())
            hello = self._receive(4096, end)
        except VoiceTrustError as exc:
            self.close()
            raise TriageUnavailable(f"the local model could not start: {exc}") from None
        if hello.get("ready") is not True or hello.get("runtime") != spec.runtime:
            self.close()
            raise TriageUnavailable("the local model could not start: unexpected runtime")
        return BackendIdentity(
            backend="onnx-nli",
            model=spec.name,
            revision=spec.revision,
            precision=spec.precision,
            model_sha256=spec.files["model.onnx"]["sha256"],
            tokenizer_sha256=spec.files["tokenizer.json"]["sha256"],
            config_sha256=spec.files["config.json"]["sha256"],
            runtime=f"onnxruntime {spec.runtime}",
            runtime_sha256=digest,
            provider="CPUExecutionProvider",
            threads=THREADS,
            scoring=SCORING,
            isolation="windows-appcontainer-no-capabilities",
        )

    def _receive(self, limit: int, end: float) -> dict:
        assert self._worker
        (size,) = struct.unpack("<I", self._worker.read(4, end - time.monotonic()))
        if size > limit:
            self._worker.kill()
            raise BackendFailure("the triage worker sent an oversized reply")
        try:
            value = json.loads(self._worker.read(size, end - time.monotonic()))
        except ValueError:
            raise BackendFailure("the triage worker sent a malformed reply") from None
        if not isinstance(value, dict):
            raise BackendFailure("the triage worker sent a malformed reply")
        return value

    def score(self, pairs: Sequence[Pair], seconds: float) -> list[int | None]:
        if self._worker is None:
            raise BackendFailure("the triage worker is not running")
        end = time.monotonic() + seconds
        out: list[int | None] = []
        try:
            for at in range(0, len(pairs), JOB_PAIRS):
                part = pairs[at : at + JOB_PAIRS]
                self._jobs += 1
                job = {"id": self._jobs, "pairs": [[p.premise, p.hypothesis] for p in part]}
                self._worker.write([_frame(job)], end - time.monotonic())
                reply = self._receive(64 + 8 * len(part), end)
                scores = reply.get("scores")
                if reply.get("id") != self._jobs or not isinstance(scores, list) or len(scores) != len(part):
                    raise BackendFailure("the triage worker sent a malformed reply")
                out += scores
        except VoiceTrustError as exc:
            self.close()
            raise BackendFailure(str(exc)) from None
        return out

    @property
    def peak_memory(self) -> int:
        return self._worker.peak_memory if self._worker else 0

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
