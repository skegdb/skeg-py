"""The live harness's evidence: a request without a reply is diagnosed
before the server stops, keeps its original error, and blocks the cases
after it; a server's output outlives its root."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import threading

import pytest

from skeg.errors import OutcomeUnknown
from skeg.resp import RespClient
from support import evidence


@pytest.fixture
def ev(tmp_path, monkeypatch):
    monkeypatch.setenv("SKEG_TEST_EVIDENCE_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(evidence, "_dir", None)
    monkeypatch.setattr(evidence, "SAMPLE_SECONDS", 1)
    monkeypatch.setattr(evidence, "PROBE_TIMEOUT", 0.5)
    return tmp_path / "ev"


@pytest.fixture
def silent():
    """A listener that accepts and never answers, and a live process standing
    in for the server."""
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen()
    held: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        ls.settimeout(0.1)
        while not stop.is_set():
            try:
                held.append(ls.accept()[0])
            except OSError:
                pass

    threading.Thread(target=accept, daemon=True).start()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield {"proc": proc, "host": "127.0.0.1", "port": ls.getsockname()[1]}
    stop.set()
    proc.kill()
    proc.wait()
    for s in held:
        s.close()
    ls.close()


def _rows(ev, stream):
    return [
        json.loads(line)
        for line in (ev / f"{stream}-cases.jsonl").read_text().splitlines()
    ]


def test_no_reply_is_diagnosed_kept_and_blocks_the_rest(ev, silent):
    with pytest.raises(OutcomeUnknown):
        with evidence.watch("t1", "stalls", ["PING"], silent):
            with RespClient.connect(silent["host"], silent["port"], timeout=0.5) as c:
                c.ping()
    with pytest.raises(pytest.fail.Exception, match="blocked, not run: stalls"):
        with evidence.watch("t1", "after", ["PING"], silent):
            raise AssertionError("a blocked case must not run")
    stall, after = _rows(ev, "t1")
    assert stall["outcome"].startswith("no_reply: OutcomeUnknown")
    assert after["outcome"] == "blocked" and after["blocked_by"]["case"] == "stalls"
    diag = json.loads((ev / stall["evidence"].split("/")[-1] / "diag.json").read_text())
    assert diag["pid"] == silent["proc"].pid and diag["cmd"] == ["PING"]
    if shutil.which("sample"):
        assert diag["sample"]["rc"] == 0, diag["sample"]
        assert (ev / stall["evidence"].split("/")[-1] / "sample.txt").stat().st_size > 0
    else:
        assert "error" in diag["sample"]
    assert "error" in diag["probe"][-1], diag["probe"]


def test_a_failed_diagnosis_keeps_the_original_error(ev, silent, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("diagnosis broke")

    monkeypatch.setattr(evidence, "diagnose", broken)
    with pytest.raises(OutcomeUnknown, match="no complete reply"):
        with evidence.watch("t2", "stalls", None, silent):
            raise OutcomeUnknown("PING: no complete reply within 0.5s")
    (row,) = _rows(ev, "t2")
    assert row["evidence"].startswith("diagnosis failed: RuntimeError")


def test_a_diagnosis_of_a_gone_process_does_not_raise(ev):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    d = evidence.diagnose(p.pid, "127.0.0.1", 9, case="gone", cmd=None)
    diag = json.loads((d / "diag.json").read_text())
    assert diag["sample"].get("rc", 1) != 0 or "error" in diag["sample"]
    assert "error" in diag["probe"][-1]


def test_other_failures_are_recorded_and_block_nothing(ev, silent):
    with pytest.raises(AssertionError):
        with evidence.watch("t3", "wrong", None, silent):
            raise AssertionError("mismatch")
    with evidence.watch("t3", "next", None, silent) as row:
        row["outcome"] = "passed: by hand"
    wrong, nxt = _rows(ev, "t3")
    assert (
        wrong["outcome"].startswith("failed: AssertionError")
        and nxt["outcome"] == "passed: by hand"
    )


def test_server_output_outlives_its_root(ev, tmp_path):
    root = tmp_path / "skeg-py-live-x"
    root.mkdir()
    (root / "output").write_bytes(b"listening\n")
    dest = evidence.keep_server(root, {"launches": [{"pid": 1}]})
    shutil.rmtree(root)
    assert (dest / "output").read_bytes() == b"listening\n"
    assert json.loads((dest / "server.json").read_text())["launches"][0]["pid"] == 1
