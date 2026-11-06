"""What a live run keeps: each server's output and how it ran, each case's
command, timing and outcome, and what a server was doing when a request got
no reply.

`SKEG_TEST_EVIDENCE_DIR` names the directory. Without it one is made under
the system temp, once per session; the failures that use it name it.

A request without a complete reply leaves the server's state unknown: the
command may have been applied. `watch` records the case as failed, samples
the server before anything stops it, probes it read-only on a new
connection, and blocks every later case of the same stream on that server:
their preconditions are no longer known. Nothing is resent.
"""

from __future__ import annotations

import datetime
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from skeg.errors import NotConnected, ProtocolError

# No complete reply: the outcome is unknown and the session cannot go on.
NO_REPLY = (ProtocolError, NotConnected, OSError)

# How long `sample` watches the threads, and the probe's per-request timeout.
SAMPLE_SECONDS = 3
PROBE_TIMEOUT = 5.0

_dir: Path | None = None
_seq = itertools.count()
# (stream, server pid) -> the case after which that stream is blocked.
_blocked: dict[tuple[str, int], dict[str, object]] = {}


def evidence_dir() -> Path:
    global _dir
    if _dir is None:
        named = os.environ.get("SKEG_TEST_EVIDENCE_DIR")
        _dir = (
            Path(named) if named else Path(tempfile.mkdtemp(prefix="skeg-py-evidence-"))
        )
        _dir.mkdir(parents=True, exist_ok=True)
    return _dir


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="milliseconds"
    )


def _append(name: str, row: dict[str, object]) -> None:
    with open(evidence_dir() / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def keep_server(root: Path, record: dict[str, object]) -> Path:
    """Copy the server's output out of `root` before it is removed, beside a
    record of how it was launched and stopped."""
    dest = evidence_dir() / "servers" / root.name
    dest.mkdir(parents=True, exist_ok=True)
    out = root / "output"
    if out.exists():
        shutil.copyfile(out, dest / "output")
    (dest / "server.json").write_text(json.dumps(record, indent=1, default=str))
    return dest


def _run(cmd: list[str], timeout: float) -> dict[str, object]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as e:  # recorded; a diagnosis never raises
        return {"cmd": cmd, "error": repr(e)}
    return {
        "cmd": cmd,
        "rc": p.returncode,
        "stdout": p.stdout[-20000:],
        "stderr": p.stderr[-4000:],
    }


def diagnose(
    pid: int,
    host: str,
    port: int,
    *,
    case: str,
    cmd: object,
    sample_seconds: int | None = None,
    probe_timeout: float | None = None,
) -> Path:
    """What the server was doing: `sample` of its threads, `ps` of the
    process and its threads, then PING and SKEG.VINDEX.LIST on a new
    connection. Each step's failure is recorded, never raised."""
    from skeg.resp import RespClient

    sample_seconds = SAMPLE_SECONDS if sample_seconds is None else sample_seconds
    probe_timeout = PROBE_TIMEOUT if probe_timeout is None else probe_timeout
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", case)[:80]
    d = evidence_dir() / f"stall-{next(_seq):03d}-{slug}"
    d.mkdir(parents=True)
    out: dict[str, object] = {"case": case, "cmd": cmd, "pid": pid, "at": now()}
    out["sample"] = _run(
        ["sample", str(pid), str(sample_seconds), "-file", str(d / "sample.txt")],
        timeout=sample_seconds + 60,
    )
    out["ps"] = _run(
        ["ps", "-o", "pid,ppid,stat,etime,time,rss,vsz,%cpu,wchan", "-p", str(pid)], 10
    )
    out["ps_threads"] = _run(["ps", "-M", "-p", str(pid)], 10)
    probe: list[dict[str, object]] = []
    t = time.monotonic()
    try:
        with RespClient.connect(host, port, timeout=probe_timeout) as c:
            probe.append({"step": "connect", "seconds": round(time.monotonic() - t, 4)})
            for step, call in (
                ("hello", lambda: c.hello(3)),
                ("ping", c.ping),
                ("vindex_list", c.vindex_list),
            ):
                t = time.monotonic()
                got = call()
                probe.append(
                    {
                        "step": step,
                        "seconds": round(time.monotonic() - t, 4),
                        "reply": repr(got)[:4000],
                    }
                )
    except Exception as e:  # recorded; a diagnosis never raises
        probe.append({"error": repr(e), "seconds": round(time.monotonic() - t, 4)})
    out["probe"] = probe
    out["done"] = now()
    (d / "diag.json").write_text(json.dumps(out, indent=1, default=str))
    return d


def _where(server: object) -> tuple[int, str, int]:
    """Pid, host and port now: a fixture's dict, or a `Server`, which a
    restart moves to a new process and port."""
    if isinstance(server, dict):
        return server["proc"].pid, str(server["host"]), int(server["port"])
    return server.proc.pid, server.host, server.port  # type: ignore[attr-defined]


@contextmanager
def watch(
    stream: str, case: str, cmd: object, server: object
) -> Iterator[dict[str, object]]:
    """Run one case under the record. `server` is a fixture's dict (`proc`,
    `host`, `port`) or a `Server`. The yielded row takes `outcome` from the
    case when it decides one."""
    pid = _where(server)[0]
    row: dict[str, object] = {
        "stream": stream,
        "case": case,
        "cmd": cmd,
        "server_pid": pid,
        "started": now(),
    }
    t = time.monotonic()
    try:
        held = _blocked.get((stream, pid))
        if held is not None:
            row["outcome"] = "blocked"
            row["blocked_by"] = held
            pytest.fail(
                f"blocked, not run: {held['case']} got no reply, so the server's state "
                f"and this case's preconditions are unknown (evidence {held['evidence']})"
            )
        yield row
        row.setdefault("outcome", "passed")
    except NO_REPLY as e:
        row["outcome"] = f"no_reply: {type(e).__name__}: {e}"
        held = {"case": case, "evidence": None}
        _blocked[(stream, pid)] = held
        try:
            now_pid, host, port = _where(server)
            held["evidence"] = str(diagnose(now_pid, host, port, case=case, cmd=cmd))
        except Exception as diag:  # the diagnosis never replaces the error
            held["evidence"] = f"diagnosis failed: {diag!r}"
        row["evidence"] = held["evidence"]
        raise
    except BaseException as e:
        row.setdefault("outcome", f"failed: {type(e).__name__}: {e}"[:2000])
        raise
    finally:
        row["seconds"] = round(time.monotonic() - t, 4)
        _append(f"{stream}-cases.jsonl", row)
