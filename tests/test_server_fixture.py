"""The live-server fixture: identity from a manifest, readiness by protocol,
one deadline, and the process group reaped on every path."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from support.server import Manifest, ServerError, start

FAKE = r'''#!{python}
"""Stands in for skeg: binds --addr, records SKEG_LISTEN_FILE, answers
HELLO and PING over RESP. BEHAVIOUR picks a failure."""
import os, signal, socket, sys, time
# SIGUSR1: ignore SIGTERM from then on, as a server stuck in its shutdown.
signal.signal(signal.SIGUSR1, lambda *a: signal.signal(signal.SIGTERM, signal.SIG_IGN))
behaviour = os.environ["FAKE_BEHAVIOUR"]
args = sys.argv[1:]
open(os.path.join(os.environ["FAKE_LOG_DIR"], "argv"), "w").write("\0".join(args))
open(os.path.join(os.environ["FAKE_LOG_DIR"], "env"), "w").write(
    "\n".join(k for k in os.environ if k.startswith("SKEG_")))
open(os.path.join(os.environ["FAKE_LOG_DIR"], "pid"), "w").write(str(os.getpid()))
if behaviour == "die":
    sys.exit(3)
if behaviour == "mute":
    time.sleep(3600)
if behaviour == "flood":
    chunk = b"x" * 65536
    for _ in range(64):  # 4 MiB, far past a pipe's buffer
        sys.stdout.buffer.write(chunk)
    sys.stdout.flush()
host, port = args[args.index("--addr") + 1].rsplit(":", 1)
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((host, int(port)))
s.listen()
with open(os.environ["SKEG_LISTEN_FILE"], "w") as f:
    f.write(f"{{host}} {{s.getsockname()[1]}}\n")
if behaviour == "child":
    os.system("sleep 3600 &")  # a grandchild in the same group
while True:
    c, _ = s.accept()
    buf = b""
    while True:
        data = c.recv(4096)
        if not data:
            break
        buf += data
        while buf.startswith(b"*"):
            n = int(buf[1:buf.index(b"\r\n")])
            parts, rest = [], buf[buf.index(b"\r\n") + 2:]
            ok = True
            for _ in range(n):
                if b"\r\n" not in rest:
                    ok = False
                    break
                ln = int(rest[1:rest.index(b"\r\n")])
                start = rest.index(b"\r\n") + 2
                if len(rest) < start + ln + 2:
                    ok = False
                    break
                parts.append(rest[start:start + ln])
                rest = rest[start + ln + 2:]
            if not ok:
                break
            buf = rest
            cmd = parts[0].upper()
            if cmd == b"HELLO":
                if behaviour == "badauth" or (b"AUTH" in parts and parts[-1] != b"pw"):
                    c.sendall(b"-WRONGPASS invalid username-password pair\r\n")
                else:
                    c.sendall(b"%1\r\n+server\r\n+skeg\r\n")
            elif cmd == b"PING":
                c.sendall(b"+PONG\r\n")
            else:
                c.sendall(b"-ERR unknown\r\n")
'''


@pytest.fixture(scope="session")
def fake_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One fake for the session, run once up front: the first exec of a new
    file can be slow (macOS assesses it), and only the deadline test may
    depend on timing."""
    d = tmp_path_factory.mktemp("fake")
    path = d / "fake-skeg"
    path.write_text(FAKE.format(python=sys.executable))
    path.chmod(0o700)
    subprocess.run(
        [str(path)],
        env={**os.environ, "FAKE_BEHAVIOUR": "die", "FAKE_LOG_DIR": str(d)},
        check=False,
    )
    return path


@pytest.fixture
def fake(fake_bin: Path, monkeypatch: pytest.MonkeyPatch):
    def pick(behaviour: str = "ok") -> Path:
        monkeypatch.setenv("FAKE_BEHAVIOUR", behaviour)
        return fake_bin

    return pick


def _manifest(binary: Path, **over: object) -> Manifest:
    doc = {
        "schema": 1,
        "source_commit": "0" * 40,
        "binary_path": str(binary),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "source_dirty": False,
        "features": [],
        "platform": "test",
    }
    doc.update(over)
    return Manifest.from_json(json.dumps(doc))


@pytest.fixture
def logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "logs"
    d.mkdir()
    monkeypatch.setenv("FAKE_LOG_DIR", str(d))
    return d


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_ready_server_answers_on_the_port_it_recorded(
    fake, tmp_path: Path, logs: Path
) -> None:
    with start(_manifest(fake()), "resp3", deadline=60) as srv:
        with socket.create_connection((srv.host, srv.port), timeout=5) as s:
            s.sendall(b"*1\r\n$4\r\nPING\r\n")
            assert s.recv(64) == b"+PONG\r\n"
        argv = (logs / "argv").read_text().split("\0")
        assert argv[argv.index("--protocol") + 1] == "resp3"
        assert argv[argv.index("--addr") + 1] == "127.0.0.1:0"
        assert stat.S_IMODE(srv.root.stat().st_mode) == 0o700
        root = srv.root
    assert not root.exists()


def test_the_operators_skeg_environment_does_not_reach_the_server(
    fake, tmp_path: Path, logs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_TENANT_AUTH", "/elsewhere/auth.kdb")
    monkeypatch.setenv("SKEG_ADDR", "0.0.0.0:6379")
    with start(_manifest(fake()), "resp3", deadline=60):
        assert (logs / "env").read_text().split() == ["SKEG_LISTEN_FILE"]


def test_variables_the_test_chooses_do_reach_the_server(
    fake, tmp_path: Path, logs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_SHARDS", "64")
    with start(_manifest(fake()), "resp3", deadline=60, env={"SKEG_SHARDS": "4"}):
        assert sorted((logs / "env").read_text().split()) == [
            "SKEG_LISTEN_FILE",
            "SKEG_SHARDS",
        ]
    with start(_manifest(fake()), "resp3", deadline=60):
        assert (logs / "env").read_text().split() == ["SKEG_LISTEN_FILE"]


def test_a_missing_binary_is_refused(fake, tmp_path: Path) -> None:
    m = _manifest(fake())
    m = Manifest.from_json(
        json.dumps({**m.doc, "binary_path": str(tmp_path / "absent")})
    )
    with pytest.raises(ServerError, match="absent"):
        start(m, "resp3", deadline=60)


def test_a_binary_other_than_the_manifests_is_refused(
    fake, tmp_path: Path, logs: Path
) -> None:
    m = _manifest(fake(), binary_sha256="f" * 64)
    with pytest.raises(ServerError, match="sha256"):
        start(m, "resp3", deadline=60)
    assert not (logs / "pid").exists(), "never started"


@pytest.mark.parametrize(
    "bad",
    [
        {"schema": 2},
        {"source_commit": "abc"},
        {"binary_sha256": "F" * 64},
        {"source_dirty": "no"},
        {"binary_path": "relative/skeg"},
    ],
)
def test_a_manifest_that_does_not_name_one_identity_is_refused(
    fake, tmp_path: Path, bad: dict
) -> None:
    doc = {**_manifest(fake()).doc, **bad}
    with pytest.raises(ServerError, match="manifest"):
        Manifest.from_json(json.dumps(doc))


def test_a_server_that_dies_is_reported_with_its_output(
    fake, tmp_path: Path, logs: Path
) -> None:
    t0 = time.monotonic()
    with pytest.raises(ServerError, match="exited with 3"):
        start(_manifest(fake("die")), "resp3", deadline=60)
    assert time.monotonic() - t0 < 5, "a dead child is noticed, not waited out"


def test_a_mute_server_fails_at_the_deadline_and_is_reaped(
    fake, tmp_path: Path, logs: Path
) -> None:
    t0 = time.monotonic()
    with pytest.raises(ServerError, match="not ready"):
        start(_manifest(fake("mute")), "resp3", deadline=5)
    assert time.monotonic() - t0 < 15
    assert not _alive(int((logs / "pid").read_text()))


def test_output_past_a_pipe_buffer_does_not_block_readiness(
    fake, tmp_path: Path, logs: Path
) -> None:
    with start(_manifest(fake("flood")), "resp3", deadline=60) as srv:
        assert srv.output().count(b"x") == 64 * 65536


def test_a_refused_login_is_not_readiness(fake, tmp_path: Path, logs: Path) -> None:
    with pytest.raises(ServerError, match="WRONGPASS"):
        start(_manifest(fake()), "resp3", deadline=60, login=("root", "nope"))
    assert not _alive(int((logs / "pid").read_text()))


def test_a_login_is_made_before_readiness_is_declared(
    fake, tmp_path: Path, logs: Path
) -> None:
    with start(_manifest(fake()), "resp3", deadline=60, login=("root", "pw")):
        pass


def test_the_whole_group_is_reaped_after_a_failed_assertion(
    fake, tmp_path: Path, logs: Path
) -> None:
    with pytest.raises(AssertionError):
        with start(_manifest(fake("child")), "resp3", deadline=60) as srv:
            pgid = srv.pgid
            assert False, "the test body fails"
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    assert not _alive(int((logs / "pid").read_text()))


def test_each_server_gets_its_own_root(fake, tmp_path: Path, logs: Path) -> None:
    m = _manifest(fake())
    with start(m, "resp3", deadline=60) as a, start(m, "resp3", deadline=60) as b:
        assert a.root != b.root and a.port != b.port


def test_an_unknown_protocol_is_refused(fake, tmp_path: Path) -> None:
    with pytest.raises(ServerError, match="protocol"):
        start(_manifest(fake()), "resp2", deadline=60)


def test_a_binary_that_cannot_run_leaves_no_root(tmp_path: Path) -> None:
    import tempfile

    binary = tmp_path / "skeg"
    binary.write_bytes(b"not a program")
    binary.chmod(0o600)
    before = set(Path(tempfile.gettempdir()).glob("skeg-py-live-*"))
    with pytest.raises(PermissionError):
        start(_manifest(binary), "resp3", deadline=2.0)
    assert set(Path(tempfile.gettempdir()).glob("skeg-py-live-*")) == before


def test_stop_keeps_the_data_and_restart_reopens_it(
    fake, tmp_path: Path, logs: Path
) -> None:
    with start(_manifest(fake()), "resp3", deadline=60) as srv:
        root, data = srv.root, srv.data_dir
        (data / "kept").write_text("x")
        first = int((logs / "pid").read_text())
        assert srv.stop()[0] == "term", "the fake ends on SIGTERM"
        assert srv.stop()[0] == "gone", "idempotent, and says so"
        assert (data / "kept").read_text() == "x", "stop deletes nothing"
        srv.restart(deadline=60)
        second = int((logs / "pid").read_text())
        assert second != first
        argv = (logs / "argv").read_text().split("\0")
        assert argv[argv.index("--data-dir") + 1] == str(data)
        with socket.create_connection((srv.host, srv.port), timeout=5) as s:
            s.sendall(b"*1\r\n$4\r\nPING\r\n")
            assert s.recv(64) == b"+PONG\r\n"
        assert (data / "kept").read_text() == "x"
    assert not root.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(second, 0)


def test_a_server_that_ignores_sigterm_is_reported_as_killed(
    fake, tmp_path: Path, logs: Path
) -> None:
    with start(_manifest(fake()), "resp3", deadline=60) as srv:
        # The fake ignores SIGTERM from now on: only the fallback ends it.
        srv.proc.send_signal(signal.SIGUSR1)
        time.sleep(0.2)
        assert srv.stop()[0] == "kill"
