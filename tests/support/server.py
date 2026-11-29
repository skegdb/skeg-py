"""A skeg server for the live tests, started from a manifest that names one
binary by path and SHA-256.

Each server gets its own private root (data directory, listen file, output),
binds 127.0.0.1:0 and reports the port through `SKEG_LISTEN_FILE`. It is
ready only once it has answered the protocol, after the login when one is
asked for. A single monotonic deadline covers the whole start. The server
runs in its own process group, and that group is killed and reaped on every
exit path: a failed start, an exception in the test body, or a normal stop.

`stop()` ends the process and keeps the root, so `restart()` can start the
same binary with the same flags on the same data directory. The root is
removed by `close()`, which leaving the context calls, after the server's
output and a record of each launch and stop are copied to the evidence
directory (`support.evidence`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType

from support.evidence import keep_server, now

PROTOCOLS = ("resp3", "native")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ServerError(Exception):
    """The server could not be identified, started or made ready."""


@dataclass(frozen=True)
class Manifest:
    """Schema 1 of the shared server manifest (client-08 program)."""

    doc: dict
    binary: Path = field(init=False)

    def __post_init__(self) -> None:
        d = self.doc
        bad = []
        if d.get("schema") != 1:
            bad.append("schema must be 1")
        if not isinstance(d.get("source_commit"), str) or not _HEX40.fullmatch(
            d["source_commit"]
        ):
            bad.append("source_commit must be 40 lowercase hex digits")
        if not isinstance(d.get("binary_sha256"), str) or not _HEX64.fullmatch(
            d["binary_sha256"]
        ):
            bad.append("binary_sha256 must be 64 lowercase hex digits")
        if not isinstance(d.get("source_dirty"), bool):
            bad.append("source_dirty must be a boolean")
        path = d.get("binary_path")
        if not isinstance(path, str) or not os.path.isabs(path):
            bad.append("binary_path must be absolute")
        if bad:
            raise ServerError("manifest: " + "; ".join(bad))
        object.__setattr__(self, "binary", Path(path))

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        try:
            doc = json.loads(text)
        except ValueError as e:
            raise ServerError(f"manifest: not JSON: {e}") from e
        if not isinstance(doc, dict):
            raise ServerError("manifest: not an object")
        return cls(doc)

    @classmethod
    def load(cls, path: Path) -> Manifest:
        return cls.from_json(path.read_text())

    def verify(self) -> None:
        """The binary on disk is the one the manifest names."""
        try:
            data = self.binary.read_bytes()
        except FileNotFoundError:
            raise ServerError(f"{self.binary}: binary absent") from None
        got = hashlib.sha256(data).hexdigest()
        if got != self.doc["binary_sha256"]:
            raise ServerError(
                f"{self.binary}: sha256 {got}, manifest says {self.doc['binary_sha256']}"
            )


@dataclass(frozen=True)
class _Launch:
    manifest: Manifest
    protocol: str
    login: tuple[str, str] | None
    args: list[str]
    env: dict[str, str]


class Server:
    """A started server. Use as a context manager; `stop()` and `close()`
    are idempotent."""

    def __init__(
        self, launch: _Launch, proc: subprocess.Popen, root: Path, host: str, port: int
    ) -> None:
        self._launch = launch
        self.proc = proc
        self.pgid = proc.pid
        self.root = root
        self.data_dir = root / "data"
        self._out = root / "output"
        self.host = host
        self.port = port
        self.last_stop: tuple[str, int | None] | None = None
        self.launches: list[dict[str, object]] = [_launch_record(launch, proc, port)]

    def output(self) -> bytes:
        """Everything the server wrote to stdout and stderr so far."""
        return self._out.read_bytes()

    def stop(self) -> tuple[str, int | None]:
        """End the process group; the data directory stays. Returns how the
        server ended ("term", "kill" or "gone", see `_reap`) and its exit
        code, and keeps them in `last_stop`."""
        how = _reap(self.proc)
        self.last_stop = (how, self.proc.returncode)
        self.launches[-1].setdefault(
            "stop", {"how": how, "rc": self.proc.returncode, "at": now()}
        )
        return self.last_stop

    def restart(self, *, deadline: float = 30.0) -> None:
        """Stop, then start the same binary and flags on the same data
        directory, and wait until it answers. The port may change."""
        self.stop()
        proc, self.host, self.port = _launch(
            self._launch, self.root, time.monotonic() + deadline
        )
        self.proc, self.pgid = proc, proc.pid
        self.launches.append(_launch_record(self._launch, proc, self.port))

    def close(self) -> None:
        """Stop, keep the output and the launch record, then remove the root
        and everything in it."""
        try:
            self.stop()
        finally:
            keep_server(self.root, {"launches": self.launches})
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> Server:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def start(
    manifest: Manifest,
    protocol: str,
    *,
    deadline: float = 30.0,
    login: tuple[str, str] | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> Server:
    """Start the manifest's binary under `protocol` and wait until it answers.

    `login` is sent as HELLO 3 AUTH before the readiness PING; `args` are
    extra server flags (an auth store, `--tenant-strict`, ...). `env` sets
    server variables chosen by the test (`SKEG_SHARDS`), never inherited.
    """
    if protocol not in PROTOCOLS:
        raise ServerError(f"protocol {protocol!r}: one of {PROTOCOLS}")
    launch = _Launch(manifest, protocol, login, list(args or []), dict(env or {}))
    until = time.monotonic() + deadline
    root = Path(tempfile.mkdtemp(prefix="skeg-py-live-"))  # 0700
    (root / "data").mkdir()
    try:
        proc, host, port = _launch(launch, root, until)
    except BaseException as e:
        keep_server(
            root,
            {"launch_failed": repr(e), "binary": str(manifest.binary), "at": now()},
        )
        shutil.rmtree(root, ignore_errors=True)
        raise
    return Server(launch, proc, root, host, port)


def _launch_record(
    launch: _Launch, proc: subprocess.Popen, port: int
) -> dict[str, object]:
    return {
        "cmd": proc.args,
        "env": launch.env,
        "pid": proc.pid,
        "port": port,
        "ready": now(),
    }


def _launch(
    launch: _Launch, root: Path, until: float
) -> tuple[subprocess.Popen, str, int]:
    """One process on `root`'s data directory, ready; reaped if it is not.
    The binary is verified again at each launch."""
    launch.manifest.verify()
    listen = root / "listen"
    listen.unlink(missing_ok=True)
    out = root / "output"
    env = {k: v for k, v in os.environ.items() if not k.startswith("SKEG_")}
    env.update(launch.env)
    env["SKEG_LISTEN_FILE"] = str(listen)
    cmd = [
        str(launch.manifest.binary),
        "--data-dir",
        str(root / "data"),
        "--addr",
        "127.0.0.1:0",
        "--protocol",
        launch.protocol,
        *launch.args,
    ]
    proc = None
    try:
        # Appended: a restart keeps the earlier process's output. A file never
        # fills up the way a pipe does.
        with open(out, "ab") as sink:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        host, port = _wait_listen(proc, listen, out, until)
        _wait_ready(launch.protocol, host, port, launch.login, until)
    except BaseException:
        if proc is not None:
            _reap(proc)
        raise
    return proc, host, port


def _tail(out: Path) -> str:
    try:
        return out.read_bytes()[-4000:].decode("utf-8", "replace")
    except OSError:
        return ""


def _wait_listen(
    proc: subprocess.Popen, listen: Path, out: Path, until: float
) -> tuple[str, int]:
    while True:
        code = proc.poll()
        if code is not None:
            raise ServerError(
                f"server exited with {code} before listening:\n{_tail(out)}"
            )
        try:
            text = listen.read_text()
        except FileNotFoundError:
            text = ""
        if text.endswith("\n"):
            host, port = text.split()
            return host, int(port)
        if time.monotonic() >= until:
            raise ServerError(
                f"server not ready: no listen file by the deadline:\n{_tail(out)}"
            )
        time.sleep(0.02)


def _wait_ready(
    protocol: str, host: str, port: int, login: tuple[str, str] | None, until: float
) -> None:
    left = until - time.monotonic()
    if left <= 0:
        raise ServerError("server not ready: deadline passed before the protocol check")
    try:
        if protocol == "resp3":
            from skeg.resp import RespClient

            with RespClient.connect(host, port, timeout=left) as c:
                c._timeout = max(until - time.monotonic(), 0.001)  # one deadline
                c.hello(3, auth=login)
                c._timeout = max(until - time.monotonic(), 0.001)
                if c.ping() != b"PONG":
                    raise ServerError("server not ready: PING did not answer PONG")
        else:
            from skeg.binary import BinaryClient

            with BinaryClient.connect(host, port, timeout=left) as c:
                c.ping()
    except ServerError:
        raise
    except Exception as e:
        raise ServerError(f"server not ready: {type(e).__name__}: {e}") from e


def _reap(proc: subprocess.Popen) -> str:
    """SIGTERM to the group, SIGKILL after 5 s, then reap. Says how the
    leader ended: "term" (on its own after the SIGTERM), "kill" (the SIGKILL
    fallback), or "gone" (already reaped, or the group was gone)."""
    how = "gone"
    for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        how = "term" if sig == signal.SIGTERM else "kill"
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
        # The leader is gone; anything left in its group is killed too.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        break
    if proc.poll() is None:
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            raise ServerError(f"server pid {proc.pid} survived SIGKILL") from None
    _wait_group_gone(proc.pid, 5.0)
    return how


def _wait_group_gone(pgid: int, wait: float) -> None:
    """A SIGKILL is delivered asynchronously, and a member whose leader died
    is reaped by init, not by us: the group can outlive the leader's reap by
    a moment. Wait until no member is left."""
    until = time.monotonic() + wait
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        if time.monotonic() > until:
            raise ServerError(f"process group {pgid} survived SIGKILL")
        time.sleep(0.02)
