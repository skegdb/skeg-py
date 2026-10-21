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


@pytest.mark.parametrize(
    "reply,first",
    [
        (b"*2\r\n-ERR inner\r\n:1\r\n", "ERR inner"),
        (b"*2\r\n:1\r\n*1\r\n-ERR deep\r\n", "ERR deep"),
        (b"%1\r\n+k\r\n-ERR value\r\n", "ERR value"),
        (b"%1\r\n-ERR key\r\n+v\r\n", "ERR key"),
        (b"%1\r\n-ERR key\r\n-ERR value\r\n", "ERR key"),
        (b"~2\r\n+a\r\n-ERR member\r\n", "ERR member"),
        (b"*3\r\n-ERR one\r\n:1\r\n-ERR two\r\n", "ERR one"),
        (b"!10\r\nERR blob\r\n\r\n", "ERR blob\r\n"),
    ],
)
def test_an_error_inside_a_reply_does_not_shift_the_next_reply(
    reply: bytes, first: str
) -> None:
    client = _client_with_replies(reply, b"+PONG\r\n")
    with pytest.raises(ServerError) as e:
        client.ping()
    assert e.value.message == first
    assert client.ping() == b"PONG"


def test_a_top_level_error_leaves_the_next_reply_in_place() -> None:
    client = _client_with_replies(b"-ERR outer\r\n", b"+PONG\r\n")
    with pytest.raises(ServerError):
        client.ping()
    assert client.ping() == b"PONG"


def test_two_replies_in_one_read_each_go_to_their_command() -> None:
    client = _client_with_replies(b"+PONG\r\n$2\r\nhi\r\n")
    assert client.ping() == b"PONG"
    assert client.echo(b"hi") == b"hi"
