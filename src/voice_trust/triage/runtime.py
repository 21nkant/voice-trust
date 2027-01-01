"""The private copy of Python that the worker runs from, and the checks on the model file.

A container can only read what it was given. Instead of loosening permissions on the user's Python
installation, `triage setup` copies the few parts it needs into one folder and opens that folder alone.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.util
import mmap
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata, resources
from pathlib import Path
from typing import Any, BinaryIO

from voice_trust import canonical
from voice_trust.triage import sandbox_win
from voice_trust.triage.backend import TriageUnavailable
from voice_trust.triage.files import held_folder, is_link, local_path, local_tree, open_local, unlinked_path

PACKAGES = ("onnxruntime", "numpy", "tokenizers")
_SKIP = {
    "__pycache__", "site-packages", "test", "tests", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv",
    "lib2to3", "pydoc_data", "distutils", "transformers", "quantization", "tools", "datasets", "f2py",
}  # fmt: skip
_CHUNK = 1 << 20
MARKER = "voice-trust-runtime.txt"
_NAME = re.compile(
    r"([0-9a-f]{16})(?:\.[0-9a-z_]+\.tmp)?"
)  # a runtime, or one that is being made or replaced


@dataclass(frozen=True)
class ModelSpec:
    """One reviewed model. Anything else on disk is refused, whatever it is called."""

    name: str
    revision: str
    license: str
    precision: str
    source: str
    files: dict[str, dict[str, Any]]
    classes: int
    entailment: int
    max_tokens: int
    runtime: str
    runtime_files: dict[str, str]
    packages: dict[str, dict[str, str]]


@lru_cache(maxsize=1)
def model_spec() -> ModelSpec:
    text = resources.files("voice_trust.triage").joinpath("model.toml").read_text(encoding="utf-8")
    return ModelSpec(**tomllib.loads(text))


def home() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    return Path(base) / "voice-trust"


def default_model_dir() -> Path:
    return home() / "models" / model_spec().name.rpartition("/")[2]


def _sha256(handle: BinaryIO) -> str:
    handle.seek(0)
    return hashlib.file_digest(handle, "sha256").hexdigest()


# ---- model --------------------------------------------------------------------------------------


def _varint(data: Any, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7
        if shift > 63:
            raise ValueError("varint")


def _fields(data: Any, at: int, end: int) -> Iterator[tuple[int, int, int, int]]:
    """(field, wire type, start or value, end) for one protobuf message, without copying payloads."""
    while at < end:
        tag, at = _varint(data, at)
        kind = tag & 7
        if kind == 0:
            value, at = _varint(data, at)
            yield tag >> 3, 0, value, 0
            continue
        size = {1: 8, 5: 4}.get(kind)
        if kind == 2:
            size, at = _varint(data, at)
        if size is None or at + size > end:
            raise ValueError("wire type")
        yield tag >> 3, kind, at, at + size
        at += size
    if at != end:
        raise ValueError("length")


# Message kind -> {field number: kind of the nested message}, for every route that can reach a tensor.
_NESTED = {
    "model": {7: "graph", 25: "function", 20: "training"},
    "training": {1: "graph", 2: "graph"},
    "function": {7: "node", 11: "attribute"},
    "graph": {1: "node", 5: "tensor", 15: "sparse"},
    "node": {5: "attribute"},
    "attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse", 23: "sparse"},
    "sparse": {1: "tensor", 2: "tensor"},
}
_DOMAINS = {"", "ai.onnx", "com.microsoft"}


def check_graph(data: Any) -> None:
    """Refuse a model that would read other files or needs operators beyond the built-in ones.

    Loading from bytes does not rule this out: the runtime resolves external tensor data against the
    working directory. Every tensor is checked, including those in subgraphs and functions.
    """
    try:
        stack = [("model", 0, len(data))]
        while stack:
            kind, low, high = stack.pop()
            for number, wire, start, end in _fields(data, low, high):
                if kind == "tensor":
                    if (number == 14 and wire == 0 and start != 0) or number == 13:
                        raise TriageUnavailable("the model refers to external data files")
                elif kind == "node" and number == 7:
                    if bytes(data[start:end]).decode("utf-8", "replace") not in _DOMAINS:
                        raise TriageUnavailable("the model uses custom operators")
                elif wire == 2 and (inner := _NESTED[kind].get(number)):
                    stack.append((inner, start, end))
    except (ValueError, IndexError):
        raise TriageUnavailable("the model file is not a readable ONNX graph") from None


def verify_model(folder: Path, held: ExitStack) -> dict[str, BinaryIO]:
    """The reviewed model's files, open, or an error that says what to do.

    What is hashed here is what gets read later: the same open files, kept open in `held`.
    """
    spec = model_spec()
    folder = local_path(folder, "model folder")
    out: dict[str, BinaryIO] = {}
    for name, want in spec.files.items():
        if not os.path.lexists(folder / name):
            raise TriageUnavailable(
                f"model file {name} is missing; see 'Local triage' in the README for the download commands"
            )
        try:
            out[name] = handle = held.enter_context(open_local(folder / name))
            known = os.fstat(handle.fileno()).st_size == want["size"] and _sha256(handle) == want["sha256"]
        except OSError:
            raise TriageUnavailable(f"model file {name} cannot be read as an ordinary local file") from None
        if not known:
            raise TriageUnavailable(f"model file {name} is not the reviewed version")
    with mmap.mmap(out["model.onnx"].fileno(), 0, access=mmap.ACCESS_READ) as view:
        check_graph(view)
    return out


# ---- private Python -----------------------------------------------------------------------------


def _package_dir(name: str) -> Path:
    found = importlib.util.find_spec(name)
    if found is None or not found.origin:
        raise TriageUnavailable("local triage needs its extra packages: pip install voice-trust[local]")
    return local_path(Path(found.origin).parent, "installed packages")


def _sources() -> Iterator[tuple[Path, str]]:
    """(file, place in the runtime folder) for everything the worker needs."""
    base = local_path(Path(sys.base_prefix), "Python installation")
    for path in [*sorted(base.glob("*.dll")), base / "python.exe"]:
        yield path, path.name
    roots = [(base / "Lib", "Lib"), (base / "DLLs", "DLLs")]
    for name in PACKAGES:
        folder = _package_dir(name)
        roots.append((folder, f"packages/{name}"))
        if (libs := folder.parent / f"{name}.libs").is_dir():
            roots.append((libs, f"packages/{libs.name}"))
    for root, place in roots:
        for folder, names, files in os.walk(root):
            names[:] = sorted(n for n in names if n not in _SKIP)
            for name in sorted(files):
                if Path(name).suffix in {".py", ".pyd", ".dll"} and not name.startswith(
                    ("_test", "tcl", "tk")
                ):
                    path = Path(folder) / name
                    yield path, f"{place}/{path.relative_to(root).as_posix()}"
    yield Path(str(resources.files("voice_trust.triage").joinpath("worker.py"))), "worker.py"


def _versions() -> dict[str, str]:
    return {"python": platform.python_version()} | {p: metadata.version(p) for p in PACKAGES}


def _key() -> str:
    """One per combination of Python, package and worker versions, so that upgrades never mix."""
    try:
        versions = _versions()
    except metadata.PackageNotFoundError:
        raise TriageUnavailable(
            "local triage needs its extra packages: pip install voice-trust[local]"
        ) from None
    worker = resources.files("voice_trust.triage").joinpath("worker.py").read_bytes().replace(b"\r\n", b"\n")
    parts = [versions, platform.machine(), hashlib.sha256(worker).hexdigest(), MARKER]
    return canonical.digest(parts)[:16]


def _root() -> Path:
    """The folder that holds nothing but runtimes. No part of its path may be a link."""
    return unlinked_path(home() / "runtime", "runtime folder")


def _mark(key: str) -> bytes:
    return f"voice-trust private runtime {key}\n".encode()


def _ours(folder: Path) -> bool:
    """Did `install_runtime` make this folder? Only then may it be deleted with everything in it."""
    name = _NAME.fullmatch(folder.name)
    if not name or folder.parent != _root():
        return False
    try:
        if is_link(os.lstat(folder)):
            return False
        with open_local(folder / MARKER) as handle:
            return handle.read(200) == _mark(name[1])
    except OSError:
        return False


def _discard(folder: Path) -> None:
    """Delete a runtime. `rmtree` removes links inside it without looking behind them."""
    if _ours(folder):
        # The marker goes last, so that what a failed attempt leaves behind is still recognized.
        for entry in list(os.scandir(folder)):
            if entry.name == MARKER:
                continue
            if entry.is_dir(follow_symlinks=False) and not entry.is_junction():
                shutil.rmtree(entry.path)
            else:
                os.unlink(entry.path)
        os.unlink(folder / MARKER)
        os.rmdir(folder)


def _paths_file() -> tuple[str, bytes]:
    """The file that limits Python to its own folder, whatever the environment or registry says."""
    return f"python{sys.version_info.major}{sys.version_info.minor}._pth", b"Lib\nDLLs\npackages\n"


def _expected(key: str) -> dict[str, str]:
    """Hash of every file the runtime must have, worked out from outside the runtime folder.

    The folder's own word is worth nothing: whoever can change a file there can change a list there too.
    Python and the worker must equal the installed ones. The packages with native code must also equal the
    builds whose hashes ship with voice-trust.
    """
    out = {
        name: hashlib.sha256(content).hexdigest() for name, content in (_paths_file(), (MARKER, _mark(key)))
    }
    for source, place in _sources():
        with open_local(source) as handle:
            out[place] = _sha256(handle)
    spec = model_spec()
    for package, want in spec.packages.items():
        roots = (f"packages/{package}/", f"packages/{package}.libs/")
        files = {place: digest for place, digest in out.items() if place.startswith(roots)}
        if metadata.version(package) != want["version"] or canonical.digest(files) != want["digest"]:
            raise TriageUnavailable(
                f"the installed {package} is not the reviewed build {want['version']}; "
                "run: pip install --force-reinstall voice-trust[local]"
            )
    if any(out.get(f"packages/{place}") != want for place, want in spec.runtime_files.items()):
        raise TriageUnavailable("the installed onnxruntime is not the reviewed build")
    return out


def install_runtime() -> Path:
    """Copy, check, and give the container read access to this one folder.

    Nothing is deleted unless `_ours` recognizes it. A folder of the same name that is not ours is an error.
    """
    if not sandbox_win.supported():
        raise TriageUnavailable("local triage needs 64-bit Windows, which can isolate the worker")
    key, root = _key(), _root()
    target = root / key
    sandbox_win.register()
    if os.path.lexists(target):
        try:
            with ExitStack() as held:
                verify_runtime(held)
            return target
        except TriageUnavailable:
            pass
    try:
        root.mkdir(parents=True, exist_ok=True)
        with held_folder(root, "runtime folder"):
            _replaceable(target)  # before the work, so that the answer comes at once
            staging = Path(tempfile.mkdtemp(prefix=f"{key}.", suffix=".tmp", dir=root))
            try:
                _fill(staging, key)
                _swap(staging, target)
            finally:
                with contextlib.suppress(OSError):
                    _discard(staging)
    except OSError:
        raise TriageUnavailable("cannot create the isolated runtime; is it in use?") from None
    with ExitStack() as held:
        verify_runtime(held)
    return target


def _replaceable(target: Path) -> None:
    if os.path.lexists(target) and not _ours(target):
        raise TriageUnavailable(
            f"{target} was not made by voice-trust, so it is left alone; move it away and run setup again"
        )


def _fill(staging: Path, key: str) -> None:
    (staging / MARKER).write_bytes(_mark(key))  # first, so that an interrupted setup can be cleaned up
    for source, place in _sources():
        path = staging / place
        path.parent.mkdir(parents=True, exist_ok=True)
        with open_local(source) as read, path.open("wb") as write:
            shutil.copyfileobj(read, write, _CHUNK)
    name, content = _paths_file()
    (staging / name).write_bytes(content)
    system = os.environ.get("SYSTEMROOT", r"C:\Windows")
    done = subprocess.run(
        [
            rf"{system}\System32\icacls.exe",
            str(staging),
            "/grant",
            f"*{sandbox_win.container_sid()}:(OI)(CI)(RX)",
            "/T",
            "/Q",
        ],
        capture_output=True,
        check=False,
    )
    if done.returncode:
        raise TriageUnavailable("cannot give the worker read access to its folder")


def _swap(staging: Path, target: Path) -> None:
    """Put the new runtime in place. The old one is moved aside first and deleted last, if it is ours."""
    _replaceable(target)
    if not os.path.lexists(target):
        os.rename(staging, target)
        return
    aside = target.with_name(f"{target.name}.{secrets.token_hex(8)}.tmp")
    os.rename(target, aside)
    try:
        os.rename(staging, target)
    except OSError:
        os.rename(aside, target)
        raise
    with contextlib.suppress(OSError):  # `triage remove` finds what is left
        _discard(aside)


def remove_runtime() -> list[Path]:
    """Undo `install_runtime`. Returns what was left alone because voice-trust did not make it.

    Downloaded models stay, because they are the user's files.
    """
    root, left = _root(), []
    if os.path.lexists(root):
        try:
            with held_folder(root, "runtime folder"):
                for folder in sorted(root.iterdir()):
                    if _ours(folder):
                        _discard(folder)
                    else:
                        left.append(folder)
            if not left:
                os.rmdir(root)
        except OSError:
            raise TriageUnavailable("cannot remove the isolated runtime; is it in use?") from None
    if sandbox_win.supported():
        sandbox_win.unregister()
    return left


def verify_runtime(held: ExitStack) -> tuple[Path, str]:
    """The installed runtime and its digest, after checking every file in it against `_expected`.

    All files stay open in `held`, so that none can be replaced before the worker has loaded them.
    """
    key = _key()
    folder = _root() / key
    try:
        want = _expected(key)
        found: dict[str, str] = {}
        for path in local_tree(folder):
            place = path.relative_to(folder).as_posix()
            if place not in want:
                raise OSError("a file that does not belong there")
            found[place] = _sha256(held.enter_context(open_local(path)))
    except OSError:
        found = {}
    if not found or found != want:
        raise TriageUnavailable("the isolated runtime is not ready; run: voice-trust triage setup")
    return folder, canonical.digest(found)


def free_memory() -> int | None:
    """Bytes of physical memory Windows can hand out right now."""
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_uint64) for n in ("total", "free", "tp", "fp", "tv", "fv", "ev")
        ]

    status = Status()
    status.length = ctypes.sizeof(status)
    return status.free if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
