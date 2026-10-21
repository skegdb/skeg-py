"""Pipelines in bounded windows: order and per-position outcomes kept, no new
command admitted after a terminal error, and the same answers whatever the
window size."""

from __future__ import annotations

import socket
import struct
import threading

import pytest

from skeg.errors import OutcomeUnknown, ServerError
from skeg.resp import RespClient


def vec(*xs: float) -> bytes:
    return struct.pack(f"<{len(xs)}f", *xs)


def _count_commands(data: bytes) -> int:
    n = 0
    while data:
        head, data = data[1:].split(b"\r\n", 1)
        for _ in range(int(head)):
            ln, data = data[1:].split(b"\r\n", 1)
            data = data[int(ln) + 2 :]
        n += 1
    return n


class WindowPeer:
    """Reads whole commands; answers only once a window has arrived and no
    further byte follows, recording how many commands each window held."""

    def __init__(self, reply_for, quiet: float = 0.15) -> None:
        self.ours, self.theirs = socket.socketpair()
        self.windows: list[int] = []
        self._reply_for = reply_for
        self._quiet = quiet
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        i = 0
        while True:
            self.theirs.settimeout(None)
            data = self.theirs.recv(1 << 20)
            if not data:
                return
            self.theirs.settimeout(self._quiet)
            while True:
                try:
                    more = self.theirs.recv(1 << 20)
                except TimeoutError:
                    break
                if not more:
                    break
                data += more
            n = _count_commands(data)
            self.windows.append(n)
            out = b""
            for _ in range(n):
                out += self._reply_for(i)
                i += 1
            self.theirs.sendall(out)


def test_outcomes_keep_their_position_and_the_connection_its_place() -> None:
    ours, theirs = socket.socketpair()
    theirs.sendall(b"+OK\r\n-ERR second\r\n:3\r\n+PONG\r\n")
    c = RespClient(ours, timeout=2)
    out = c.pipeline([[b"SET", b"a", b"1"], [b"INCR", b"b"], [b"INCR", b"c"]])
    assert out[0] == b"OK"
    assert isinstance(out[1], ServerError) and out[1].message == "ERR second"
    assert out[2] == 3
    assert c.ping() == b"PONG"


def test_no_window_holds_more_than_its_command_bound() -> None:
    peer = WindowPeer(lambda i: b":%d\r\n" % i)
    c = RespClient(peer.ours, timeout=5)
    out = c.pipeline(([b"INCR", b"k%d" % i] for i in range(7)), max_commands=3)
    assert out == list(range(7))
    assert peer.windows == [3, 3, 1]


def test_no_window_holds_more_than_its_byte_bound_but_always_one() -> None:
    peer = WindowPeer(lambda i: b"+OK\r\n")
    c = RespClient(peer.ours, timeout=5)
    big = b"x" * 1000
    out = c.pipeline(([b"SET", b"k", big] for _ in range(4)), max_bytes=1500)
    assert out == [b"OK"] * 4
    assert peer.windows == [1, 1, 1, 1]


def test_a_terminal_error_stops_admission_and_reports_what_completed() -> None:
    ours, theirs = socket.socketpair()
    theirs.sendall(b"+OK\r\n+OK\r\n:1x\r\n")
    c = RespClient(ours, timeout=2)
    with pytest.raises(OutcomeUnknown) as e:
        c.pipeline(([b"SET", b"k", b"%d" % i] for i in range(10)), max_commands=4)
    assert e.value.completed == [b"OK", b"OK"]
    assert e.value.unknown_from == 2
    theirs.setblocking(False)
    sent = b""
    try:
        while chunk := theirs.recv(1 << 16):
            sent += chunk
    except BlockingIOError:
        pass
    assert _count_commands(sent) == 4, "the second window was never sent"
    with pytest.raises(Exception):
        c.ping()


def test_an_empty_pipeline_sends_nothing() -> None:
    ours, theirs = socket.socketpair()
    c = RespClient(ours, timeout=1)
    assert c.pipeline([]) == []
    theirs.setblocking(False)
    with pytest.raises(BlockingIOError):
        theirs.recv(1)


@pytest.mark.parametrize("bad", [0, -1, True])
def test_the_bounds_must_be_positive_ints(bad: object) -> None:
    ours, _ = socket.socketpair()
    c = RespClient(ours, timeout=1)
    with pytest.raises((TypeError, ValueError)):
        c.pipeline([[b"PING"]], max_commands=bad)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        c.pipeline([[b"PING"]], max_bytes=bad)  # type: ignore[arg-type]


GET_REPLIES = [
    b"$16\r\n" + vec(1, 0, 0, 0) + b"\r\n",
    b"_\r\n",
    b"-ERR vindex 'd' not found\r\n",
    b"$16\r\n" + vec(0, 1, 0, 0) + b"\r\n",
]


@pytest.mark.parametrize("window", [1, 2, 64])
def test_get_many_answers_the_same_at_any_window(window: int) -> None:
    peer = WindowPeer(lambda i: GET_REPLIES[i])
    c = RespClient(peer.ours, timeout=5)
    out = c.get_many("d", [1, 2, 3, 4], window=window)
    assert out[0] == vec(1, 0, 0, 0)
    assert out[1] is None
    assert isinstance(out[2], ServerError) and "not found" in out[2].message
    assert out[3] == vec(0, 1, 0, 0)
    assert max(peer.windows) <= window


SEARCH_REPLIES = [
    b"*4\r\n$1\r\n7\r\n,0.5\r\n$1\r\n8\r\n,0.25\r\n",
    b"-ERR vector dim mismatch\r\n",
    b"*0\r\n",
]


@pytest.mark.parametrize("window", [1, 3])
def test_search_many_answers_the_same_at_any_window(window: int) -> None:
    peer = WindowPeer(lambda i: SEARCH_REPLIES[i])
    c = RespClient(peer.ours, timeout=5)
    out = c.search_many("d", [vec(1, 0), vec(1), vec(0, 1)], k=2, window=window)
    assert [(h.id, h.score) for h in out[0]] == [(7, 0.5), (8, 0.25)]
    assert isinstance(out[1], ServerError)
    assert out[2] == []


def test_get_many_validates_every_id_before_sending() -> None:
    ours, theirs = socket.socketpair()
    c = RespClient(ours, timeout=1)
    with pytest.raises((TypeError, ValueError)):
        c.get_many("d", [1, True, 3])
    theirs.setblocking(False)
    with pytest.raises(BlockingIOError):
        theirs.recv(1)


# ── live ─────────────────────────────────────────────────────────────


def test_live_many_agrees_with_one_at_a_time(resp_server: dict) -> None:
    c = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    c.hello(3)
    name = "py08_many"
    try:
        c.vindex_drop(name)
    except ServerError:
        pass
    c.vindex_create(name, 4, backend="flat", kind="f32", persistence="ephemeral")
    rows = [(i, vec(float(i), 1, 0, 0), None) for i in range(1, 6)]
    assert all(r.ok for r in c.vmset(name, rows))
    ids = [1, 2, 99, 5]
    one = [c.vget(name, i) for i in ids]
    for window in (1, 2, 64):
        assert c.get_many(name, ids, window=window) == one
    queries = [vec(1, 1, 0, 0), vec(5, 1, 0, 0)]
    single = [[(h.id, h.score) for h in c.vsearch(name, q, k=3)] for q in queries]
    for window in (1, 2):
        many = c.search_many(name, queries, k=3, window=window)
        assert [[(h.id, h.score) for h in hits] for hits in many] == single
    c.vindex_drop(name)
    c.close()


def test_a_search_reply_that_is_not_whole_hits_is_a_protocol_error() -> None:
    from skeg.errors import ProtocolError

    ours, theirs = socket.socketpair()
    theirs.sendall(b"*3\r\n$1\r\n7\r\n,0.5\r\n$1\r\n8\r\n")
    c = RespClient(ours, timeout=2)
    with pytest.raises(ProtocolError, match="multiple of 2"):
        c.vsearch("d", vec(1, 0), k=2)
