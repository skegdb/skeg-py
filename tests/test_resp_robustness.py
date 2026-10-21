"""The connection never stays open out of step with its replies."""

from __future__ import annotations

import socket

import pytest

from skeg._resp_codec import Decoder, Limits, Push
from skeg.errors import NotConnected, OutcomeUnknown, PipelineStopped, ProtocolError
from skeg.resp import RespClient
from test_vector_api_08 import Peer


class InterruptOnRecv:
    """A socket whose first recv is interrupted, as Ctrl-C would."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._interrupted = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._sock, name)

    def recv(self, n: int) -> bytes:
        if not self._interrupted:
            self._interrupted = True
            raise KeyboardInterrupt
        return self._sock.recv(n)


def interrupted() -> tuple[RespClient, socket.socket]:
    ours, theirs = socket.socketpair()
    theirs.sendall(b":41\r\n+hello\r\n")
    return RespClient(InterruptOnRecv(ours), timeout=2.0), theirs  # type: ignore[arg-type]


# ── any exception mid-reply closes ───────────────────────────────────


def test_an_interrupt_mid_reply_closes() -> None:
    c, _peer = interrupted()
    with pytest.raises(KeyboardInterrupt):
        c.incr(b"n")
    with pytest.raises(NotConnected):
        c.get(b"greeting")


def test_an_interrupt_mid_pipeline_closes() -> None:
    c, _peer = interrupted()
    with pytest.raises(KeyboardInterrupt):
        c.pipeline([[b"INCR", b"n"]])
    with pytest.raises(NotConnected):
        c.ping()


# ── malformed replies are outcome unknown ────────────────────────────


@pytest.mark.parametrize(
    "reply",
    [
        b"?garbage\r\n",
        b":" + b"9" * 5000 + b"\r\n",
        b"$" + b"9" * 5000 + b"\r\n",
        b"*" + b"1" * 30 + b"\r\n",
        b"$-01\r\n",
    ],
)
def test_a_malformed_reply_is_outcome_unknown_and_closes(reply: bytes) -> None:
    p = Peer(reply)
    with pytest.raises(OutcomeUnknown):
        p.client.set(b"k", b"v")
    with pytest.raises(NotConnected):
        p.client.ping()


def test_big_numbers_still_decode() -> None:
    d = Decoder()
    d.feed(b"(" + b"9" * 400 + b"\r\n:18446744073709551615\r\n")
    assert d.decode_one() == int("9" * 400)
    assert d.decode_one() == 2**64 - 1


def test_map_values_count_against_max_elements() -> None:
    d = Decoder(Limits(max_elements=3))
    d.feed(b"%2\r\n")
    with pytest.raises(ProtocolError, match="limit"):
        d.decode_one()


# ── pipeline stopped by the caller's input ───────────────────────────


def test_a_bad_command_in_a_later_window_keeps_the_done_outcomes() -> None:
    p = Peer(b"+OK\r\n+OK\r\n+PONG\r\n")

    def cmds():  # type: ignore[no-untyped-def]
        yield [b"SET", b"a", b"1"]
        yield [b"SET", b"b", b"2"]
        yield [b"SET", b"c", 3]

    with pytest.raises(PipelineStopped) as e:
        p.client.pipeline(cmds(), max_commands=2)
    assert e.value.completed == [b"OK", b"OK"]
    assert e.value.stopped_at == 2
    assert isinstance(e.value.__cause__, TypeError)
    assert p.client.ping() == b"PONG"  # nothing pending: still in step


def test_a_failing_iterable_is_stopped_too() -> None:
    p = Peer(b"+OK\r\n")

    def cmds():  # type: ignore[no-untyped-def]
        yield [b"SET", b"a", b"1"]
        raise RuntimeError("source gone")

    with pytest.raises(PipelineStopped) as e:
        p.client.pipeline(cmds(), max_commands=1)
    assert (e.value.completed, e.value.stopped_at) == ([b"OK"], 1)


# ── push frames ──────────────────────────────────────────────────────


def test_a_push_before_the_reply_is_not_the_reply() -> None:
    p = Peer(b">2\r\n+invalidate\r\n*1\r\n+k\r\n$1\r\nv\r\n$1\r\nw\r\n")
    assert p.client.get(b"k") == b"v"
    assert p.client.get(b"k2") == b"w"


def test_a_push_decodes_as_a_push() -> None:
    d = Decoder()
    d.feed(b">1\r\n+x\r\n")
    assert d.decode_one() == Push([b"x"])


# ── ids checked before sending ───────────────────────────────────────


@pytest.mark.parametrize("bad", [-1, True, 2**64, 1.0])
def test_vset_and_vdel_check_ids(bad: object) -> None:
    p = Peer()
    with pytest.raises((TypeError, ValueError)):
        p.client.vset("ix", bad, [1.0])  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        p.client.vdel("ix", bad)  # type: ignore[arg-type]
    assert p.sent() == []
