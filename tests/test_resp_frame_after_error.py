"""A reply that holds an error inside an aggregate is consumed whole: the
next command reads its own reply, never the rest of the previous one."""
import socket

import pytest

from skeg.errors import ServerError
from skeg.resp import RespClient


def _client_with_replies(*replies: bytes) -> RespClient:
    ours, theirs = socket.socketpair()
    theirs.sendall(b"".join(replies))
    client = RespClient(ours)
    client._peer = theirs  # kept open for the test's life
    return client


@pytest.mark.xfail(strict=True, reason="audit 2026-10-08 P1: an error inside an array leaves the rest of the frame unread")
def test_an_error_inside_an_array_does_not_shift_the_next_reply() -> None:
    client = _client_with_replies(b"*2\r\n-ERR inner\r\n:1\r\n", b"+PONG\r\n")
    with pytest.raises(ServerError):
        client.ping()
    assert client.ping() == b"PONG"


def test_a_top_level_error_leaves_the_next_reply_in_place() -> None:
    client = _client_with_replies(b"-ERR outer\r\n", b"+PONG\r\n")
    with pytest.raises(ServerError):
        client.ping()
    assert client.ping() == b"PONG"
