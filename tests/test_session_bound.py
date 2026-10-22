"""A view bound to the session token: checked and sent under one lock."""

from __future__ import annotations

import socket
import threading
import time

import pytest

from skeg._collection_keys import Keys
from skeg._id_map import assign, run
from skeg.errors import ServerError, StaleSession
from skeg.resp import RespClient
from test_vector_api_08 import Peer

HELLO_OK = b"%1\r\n+server\r\n+skeg\r\n"
WRONGPASS = b"-WRONGPASS invalid username-password pair or user is disabled.\r\n"
K = Keys("docs", "inc-1")


def test_a_bound_view_sends_while_the_identity_holds() -> None:
    p = Peer(b"$1\r\nv\r\n", b"+OK\r\n")
    v = p.client.bound()
    assert v.get(b"k") == b"v"
    v.set(b"k", b"w")
    assert [c[0] for c in p.sent()] == [b"GET", b"SET"]


@pytest.mark.parametrize(
    ("reply", "login"),
    [
        (HELLO_OK, lambda c: c.hello(3, auth=("bob", "pw"))),
        (b"+OK\r\n", lambda c: c.skeg_auth("bob", "pw")),
    ],
)
def test_after_a_login_the_old_view_sends_nothing(reply: bytes, login) -> None:  # type: ignore[no-untyped-def]
    p = Peer(reply)
    v = p.client.bound()
    login(p.client)
    p.sent()
    with pytest.raises(StaleSession):
        v.get(b"k")
    with pytest.raises(StaleSession):
        v.pipeline([[b"GET", b"k"]])
    assert p.sent() == []


def test_a_refused_login_keeps_the_view() -> None:
    p = Peer(WRONGPASS, b"$1\r\nv\r\n")
    v = p.client.bound()
    with pytest.raises(ServerError):
        p.client.hello(3, auth=("bob", "bad"))
    assert v.get(b"k") == b"v"


def test_a_view_takes_the_token_it_is_given() -> None:
    p = Peer(HELLO_OK)
    t = p.client.session_token
    p.client.hello(3, auth=("bob", "pw"))
    with pytest.raises(StaleSession):
        p.client.bound(t).get(b"k")


# ── the counterexample: prepared, login, resumed ─────────────────────


def test_a_prepared_mapper_op_resumed_after_a_login_is_not_sent() -> None:
    p = Peer(HELLO_OK)
    v = p.client.bound()
    m = assign(K, b"x", polls=1)
    op = next(m)  # prepared: the GET it will send
    assert op.key == K.forward(b"x")
    t = threading.Thread(target=lambda: p.client.hello(3, auth=("bob", "pw")))
    t.start()
    t.join()
    p.sent()
    with pytest.raises(StaleSession):
        run(m, v)  # the generator is resumed from its first op
    assert p.sent() == []


def test_a_bound_command_waiting_on_a_login_in_flight_is_not_sent() -> None:
    # The login holds the lock while its reply is pending; the bound GET
    # waits on the lock, then must see the new token and send nothing.
    ours, theirs = socket.socketpair()
    c = RespClient(ours, timeout=5.0)
    v = c.bound()
    got: list[object] = []

    def login() -> None:
        c.hello(3, auth=("bob", "pw"))

    def bound_get() -> None:
        try:
            got.append(v.get(b"k"))
        except StaleSession as e:
            got.append(e)

    a = threading.Thread(target=login)
    a.start()
    first = theirs.recv(65536)
    assert first.startswith(b"*5\r\n$5\r\nHELLO")
    b = threading.Thread(target=bound_get)
    b.start()
    time.sleep(0.1)  # b is now blocked on the lock
    theirs.sendall(HELLO_OK)
    a.join()
    b.join()
    assert isinstance(got[0], StaleSession)
    theirs.setblocking(False)
    with pytest.raises(BlockingIOError):
        theirs.recv(65536)  # nothing after the HELLO


class SpyLock:
    """Records the session token at each release."""

    def __init__(self, client: RespClient) -> None:
        self._lock = threading.Lock()
        self._client = client
        self.at_release: list[int] = []

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *exc: object) -> None:
        self.at_release.append(self._client.session_token)
        self._lock.release()


def test_the_token_moves_before_the_lock_is_released() -> None:
    p = Peer(HELLO_OK)
    spy = SpyLock(p.client)
    p.client._lock = spy  # type: ignore[assignment]
    t0 = p.client.session_token
    p.client.hello(3, auth=("bob", "pw"))
    assert spy.at_release == [t0 + 1]


def test_a_login_cannot_go_in_a_pipeline() -> None:
    from skeg.errors import PipelineStopped

    p = Peer(b"+PONG\r\n")
    with pytest.raises(PipelineStopped) as e:
        p.client.pipeline([[b"PING"], [b"HELLO", b"3", b"AUTH", b"bob", b"pw"]])
    assert e.value.completed == [b"PONG"]
    assert [c[0] for c in p.sent()] == [b"PING"]


def test_a_raw_login_through_cmd_moves_the_token() -> None:
    p = Peer(b"+OK\r\n")
    t = p.client.session_token
    p.client._cmd([b"SKEG.AUTH", b"bob", b"pw"])
    assert p.client.session_token == t + 1


def test_a_bound_view_drives_the_mapper() -> None:
    p = Peer(b"_\r\n", b":1\r\n", b":1\r\n", b"+OK\r\n", b"+OK\r\n")
    assert run(assign(K, b"x", polls=1), p.client.bound()) == 1
