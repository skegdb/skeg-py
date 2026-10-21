"""One deadline per reply, covering every recv; a connection whose next
frame can no longer be attributed is closed, and a reply lost after the
request went out is an unknown outcome, never retried."""

from __future__ import annotations

import socket
import threading
import time

import pytest

from skeg.errors import NotConnected, OutcomeUnknown, ProtocolError, ServerError
from skeg.resp import RespClient


def _pair(timeout: float = 1.0) -> tuple[RespClient, socket.socket]:
    ours, theirs = socket.socketpair()
    return RespClient(ours, timeout=timeout), theirs


def test_a_byte_per_interval_does_not_renew_the_deadline() -> None:
    client, peer = _pair(timeout=1.0)
    stop = threading.Event()

    def drip() -> None:
        for b in b"$100\r\n" + b"x" * 100:
            if stop.wait(0.1):
                return
            try:
                peer.sendall(bytes([b]))
            except OSError:
                return

    t = threading.Thread(target=drip)
    t.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(OutcomeUnknown):
            client.get(b"k")
    finally:
        stop.set()
        t.join()
        peer.close()
    assert time.monotonic() - t0 < 2.5
    with pytest.raises(NotConnected):
        client.ping()


def test_silence_just_before_the_deadline_does_not_extend_it() -> None:
    client, peer = _pair(timeout=1.0)

    def trickle() -> None:
        for b in b"$100\r\nxx":  # 8 bytes over about 0.8 s, then silence
            time.sleep(0.1)
            peer.sendall(bytes([b]))

    t = threading.Thread(target=trickle)
    t.start()
    t0 = time.monotonic()
    with pytest.raises(OutcomeUnknown):
        client.get(b"k")
    elapsed = time.monotonic() - t0
    t.join()
    peer.close()
    assert elapsed < 1.5, (
        f"{elapsed:.2f}s: a recv after the last byte waited a whole timeout"
    )


def test_a_reply_that_never_comes_is_an_unknown_outcome_and_closes() -> None:
    client, peer = _pair(timeout=0.3)
    with pytest.raises(OutcomeUnknown, match="SET"):
        client.set(b"k", b"v")
    assert peer.recv(64).startswith(b"*3\r\n$3\r\nSET")
    with pytest.raises(NotConnected):
        client.set(b"k", b"v")
    peer.close()


def test_eof_in_the_middle_of_a_frame_closes_the_connection() -> None:
    client, peer = _pair()
    peer.sendall(b"*2\r\n+a\r\n")
    peer.shutdown(socket.SHUT_WR)
    with pytest.raises(OutcomeUnknown, match="closed"):
        client.ping()
    with pytest.raises(NotConnected):
        client.ping()
    peer.close()


def test_a_malformed_reply_closes_the_connection() -> None:
    client, peer = _pair()
    peer.sendall(b":1x\r\n+PONG\r\n")
    with pytest.raises(ProtocolError):
        client.ping()
    with pytest.raises(NotConnected):
        client.ping()
    peer.close()


def test_a_failed_send_is_an_unknown_outcome() -> None:
    client, peer = _pair()
    peer.close()
    with pytest.raises((OutcomeUnknown, NotConnected)):
        for _ in range(64):  # the first sends may land in the socket buffer
            client.set(b"k", b"v" * 65536)
    with pytest.raises(NotConnected):
        client.ping()


def test_an_unknown_outcome_is_a_protocol_error_for_older_callers() -> None:
    assert issubclass(OutcomeUnknown, ProtocolError)


def test_a_server_error_keeps_the_connection() -> None:
    client, peer = _pair()
    peer.sendall(b"-ERR nope\r\n+PONG\r\n")
    with pytest.raises(ServerError):
        client.ping()
    assert client.ping() == b"PONG"
    peer.close()


def test_the_deadline_is_per_reply_not_per_connection() -> None:
    client, peer = _pair(timeout=0.5)
    for _ in range(4):
        time.sleep(0.2)
        peer.sendall(b"+PONG\r\n")
        assert client.ping() == b"PONG"
    peer.close()
