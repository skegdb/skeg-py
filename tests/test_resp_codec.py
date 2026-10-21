"""The RESP decoder: a frame is decoded whole or not at all, at every split
of its bytes; a server error is a value inside the frame; anything that is
not RESP is a terminal ProtocolError."""

from __future__ import annotations

import math

import pytest

from skeg._resp_codec import INCOMPLETE, Decoder, ErrorReply, Limits, Push
from skeg.errors import ProtocolError

FRAMES: list[tuple[bytes, object]] = [
    (b"+OK\r\n", b"OK"),
    (b"-ERR boom\r\n", ErrorReply("ERR boom")),
    (b":-42\r\n", -42),
    (b"$5\r\nhe\r\nl\r\n", b"he\r\nl"),
    (b"$0\r\n\r\n", b""),
    (b"$-1\r\n", None),
    (b"*-1\r\n", None),
    (b"_\r\n", None),
    (b"#t\r\n", True),
    (b"#f\r\n", False),
    (b",1.5\r\n", 1.5),
    (b",-inf\r\n", -math.inf),
    (b"(123456789012345678901234567890\r\n", 123456789012345678901234567890),
    (b"=8\r\ntxt:abcd\r\n", b"abcd"),
    (b"!9\r\nERR inner\r\n", ErrorReply("ERR inner")),
    (b"*2\r\n-ERR inner\r\n:1\r\n", [ErrorReply("ERR inner"), 1]),
    (b"*2\r\n*1\r\n-ERR deep\r\n+x\r\n", [[ErrorReply("ERR deep")], b"x"]),
    (
        b"%2\r\n+k\r\n-ERR v\r\n-ERR k\r\n+v\r\n",
        {b"k": ErrorReply("ERR v"), ErrorReply("ERR k"): b"v"},
    ),
    (b"~2\r\n+a\r\n-ERR s\r\n", [b"a", ErrorReply("ERR s")]),
    (b"|1\r\n+ttl\r\n:3\r\n+OK\r\n", b"OK"),
    (b">2\r\n+message\r\n+x\r\n", Push([b"message", b"x"])),
    (b"*0\r\n", []),
    (b"%0\r\n", {}),
]


@pytest.mark.parametrize("frame,want", FRAMES, ids=[repr(f) for f, _ in FRAMES])
def test_every_split_decodes_the_same_frame(frame: bytes, want: object) -> None:
    for cut in range(len(frame) + 1):
        d = Decoder()
        d.feed(frame[:cut])
        got = d.decode_one()
        if cut < len(frame):
            assert got is INCOMPLETE, f"cut {cut}: {got!r}"
            d.feed(frame[cut:])
            got = d.decode_one()
        assert got == want, f"cut {cut}"
        assert d.decode_one() is INCOMPLETE
        assert d.buffered() == 0


@pytest.mark.parametrize("frame,want", FRAMES, ids=[repr(f) for f, _ in FRAMES])
def test_byte_by_byte_then_the_next_frame_is_untouched(
    frame: bytes, want: object
) -> None:
    d = Decoder()
    got = INCOMPLETE
    for i in range(len(frame)):
        d.feed(frame[i : i + 1])
        got = d.decode_one()
        if i < len(frame) - 1:
            assert got is INCOMPLETE
    assert got == want
    d.feed(b"+PONG\r\n")
    assert d.decode_one() == b"PONG"


def test_two_frames_in_one_read_come_out_in_order() -> None:
    d = Decoder()
    d.feed(b"*2\r\n-ERR inner\r\n:1\r\n+PONG\r\n")
    assert d.decode_one() == [ErrorReply("ERR inner"), 1]
    assert d.decode_one() == b"PONG"
    assert d.decode_one() is INCOMPLETE


@pytest.mark.parametrize(
    "bad",
    [
        b"?x\r\n",  # unknown marker
        b":1a\r\n",
        b":+1\r\n",
        b":\r\n",
        b": 1\r\n",
        b":1\n",  # bare LF ends nothing; then a stray byte follows
        b"$-2\r\n",
        b"$3\r\nabcXY",  # bulk not followed by CRLF
        b"*-2\r\n",
        b"%-1\r\n",
        b"~-1\r\n",
        b"#x\r\n",
        b"_x\r\n",
        b",abc\r\n",
        b"=3\r\nabc\r\n",  # verbatim without its 3-byte format and colon
        b"+a\rb\r\n",  # CR inside a simple string
    ],
)
def test_what_is_not_resp_is_a_terminal_protocol_error(bad: bytes) -> None:
    d = Decoder()
    d.feed(bad + b"\r\n+next\r\n")
    with pytest.raises(ProtocolError):
        d.decode_one()
    with pytest.raises(ProtocolError, match="unusable"):
        d.decode_one()


def test_limits_bound_a_frame_before_it_is_buffered() -> None:
    d = Decoder(Limits(max_bulk=4, max_elements=8, max_depth=64))
    d.feed(b"$5\r\n")
    with pytest.raises(ProtocolError, match="bulk"):
        d.decode_one()

    d = Decoder(Limits(max_bulk=1 << 20, max_elements=2, max_depth=64))
    d.feed(b"*3\r\n")
    with pytest.raises(ProtocolError, match="elements"):
        d.decode_one()

    d = Decoder(Limits(max_bulk=1 << 20, max_elements=8, max_depth=2))
    d.feed(b"*1\r\n*1\r\n*1\r\n:1\r\n")
    with pytest.raises(ProtocolError, match="depth"):
        d.decode_one()


def test_a_header_line_longer_than_any_resp_line_is_refused() -> None:
    d = Decoder(Limits(max_bulk=16, max_elements=8, max_depth=8, max_line=32))
    d.feed(b"+" + b"a" * 40)
    with pytest.raises(ProtocolError, match="line"):
        d.decode_one()


def test_the_limits_at_their_bound_are_accepted() -> None:
    d = Decoder(Limits(max_bulk=4, max_elements=2, max_depth=2))
    d.feed(b"*2\r\n*1\r\n$4\r\nabcd\r\n:1\r\n")
    assert d.decode_one() == [[b"abcd"], 1]


def test_a_map_key_that_is_an_aggregate_is_kept_hashable() -> None:
    d = Decoder()
    d.feed(b"%1\r\n*2\r\n:1\r\n:2\r\n+v\r\n")
    assert d.decode_one() == {(1, 2): b"v"}


def test_error_reply_is_a_value_not_an_exception() -> None:
    e = ErrorReply("WRONGPASS invalid username-password pair")
    assert e.prefix == "WRONGPASS"
    assert e == ErrorReply("WRONGPASS invalid username-password pair")
    assert not isinstance(e, BaseException)
