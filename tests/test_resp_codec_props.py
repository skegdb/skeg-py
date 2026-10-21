"""Generated frames against the decoder: every split, every prefix, and
corrupted bytes. A reference encoder builds each frame with its expected
decoded value."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from skeg._resp_codec import INCOMPLETE, Decoder, ErrorReply, Limits, Push
from skeg.errors import ProtocolError

line_bytes = st.binary(max_size=20).filter(lambda b: b"\r" not in b and b"\n" not in b)
text = st.text(st.characters(min_codepoint=0x20, max_codepoint=0x7E), max_size=20)
ints = st.integers(min_value=-(2**70), max_value=2**70)


def _scalar() -> st.SearchStrategy[tuple[bytes, object]]:
    return st.one_of(
        line_bytes.map(lambda b: (b"+" + b + b"\r\n", b)),
        text.map(lambda t: (b"-" + t.encode() + b"\r\n", ErrorReply(t))),
        ints.map(lambda n: (b":%d\r\n" % n, n)),
        ints.map(lambda n: (b"(%d\r\n" % n, n)),
        st.floats(allow_nan=False).map(
            lambda f: (b"," + repr(f).encode() + b"\r\n", f)
        ),
        st.booleans().map(lambda v: (b"#t\r\n" if v else b"#f\r\n", v)),
        st.sampled_from([b"_\r\n", b"$-1\r\n", b"*-1\r\n"]).map(lambda b: (b, None)),
        st.binary(max_size=40).map(lambda b: (b"$%d\r\n" % len(b) + b + b"\r\n", b)),
        st.binary(max_size=40).map(
            lambda b: (b"=%d\r\ntxt:" % (len(b) + 4) + b + b"\r\n", b)
        ),
        text.map(lambda t: (b"!%d\r\n" % len(t) + t.encode() + b"\r\n", ErrorReply(t))),
    )


def _aggregates(
    child: st.SearchStrategy[tuple[bytes, object]],
) -> st.SearchStrategy[tuple[bytes, object]]:
    def seq(marker: bytes, wrap=list) -> st.SearchStrategy[tuple[bytes, object]]:  # type: ignore[no-untyped-def]
        return st.lists(child, max_size=4).map(
            lambda xs: (
                marker + b"%d\r\n" % len(xs) + b"".join(x[0] for x in xs),
                wrap([x[1] for x in xs]),
            )
        )

    keys = st.one_of(
        line_bytes.map(lambda b: (b"+" + b + b"\r\n", b)),
        ints.map(lambda n: (b":%d\r\n" % n, n)),
    )
    maps = st.dictionaries(keys, child, max_size=4).map(
        lambda d: (
            b"%%%d\r\n" % len(d) + b"".join(k[0] + v[0] for k, v in d.items()),
            {k[1]: v[1] for k, v in d.items()},
        )
    )
    attributed = st.tuples(st.dictionaries(keys, child, max_size=2), child).map(
        lambda a: (
            b"|%d\r\n" % len(a[0])
            + b"".join(k[0] + v[0] for k, v in a[0].items())
            + a[1][0],
            a[1][1],
        )
    )
    return st.one_of(seq(b"*"), seq(b"~"), seq(b">", Push), maps, attributed)


frames = st.recursive(_scalar(), _aggregates, max_leaves=12)


@settings(max_examples=400, deadline=None)
@given(frames)
def test_a_frame_decodes_to_its_value_and_is_consumed(f: tuple[bytes, object]) -> None:
    data, expected = f
    d = Decoder()
    d.feed(data)
    assert d.decode_one() == expected
    assert d.buffered() == 0


@settings(max_examples=300, deadline=None)
@given(frames, st.data())
def test_any_split_gives_the_same_frame_and_keeps_the_next(
    f: tuple[bytes, object], data: st.DataObject
) -> None:
    raw, expected = f
    stream = raw + b"+PONG\r\n"
    cuts = sorted(
        data.draw(st.sets(st.integers(1, len(stream) - 1), max_size=6), label="cuts")
    )
    d = Decoder()
    got: list[object] = []
    last = 0
    for cut in [*cuts, len(stream)]:
        d.feed(stream[last:cut])
        last = cut
        while (v := d.decode_one()) is not INCOMPLETE:
            got.append(v)
        if cut < len(raw):
            assert got == [], "a strict prefix must not decode"
    assert got == [expected, b"PONG"]
    assert d.buffered() == 0


@settings(max_examples=300, deadline=None)
@given(frames, st.data())
def test_every_strict_prefix_is_incomplete(
    f: tuple[bytes, object], data: st.DataObject
) -> None:
    raw, _ = f
    n = data.draw(st.integers(0, len(raw) - 1), label="prefix")
    d = Decoder()
    d.feed(raw[:n])
    assert d.decode_one() is INCOMPLETE
    assert d.buffered() == n


@settings(max_examples=600, deadline=None)
@given(frames, st.data())
def test_corrupted_bytes_raise_only_protocol_error(
    f: tuple[bytes, object], data: st.DataObject
) -> None:
    raw = bytearray(f[0])
    for _ in range(data.draw(st.integers(1, 3), label="edits")):
        i = data.draw(st.integers(0, len(raw) - 1), label="at")
        raw[i] = data.draw(st.integers(0, 255), label="byte")
    d = Decoder(Limits(max_bulk=1 << 16, max_elements=1 << 10, max_line=256))
    d.feed(bytes(raw))
    try:
        while d.decode_one() is not INCOMPLETE:
            pass
    except ProtocolError:
        with pytest.raises(ProtocolError):
            d.decode_one()


def test_chained_attributes_are_bounded() -> None:
    d = Decoder()
    d.feed(b"|0\r\n" * 5000 + b"+x\r\n")
    with pytest.raises(ProtocolError):
        d.decode_one()


def test_a_huge_declared_length_is_refused_before_waiting() -> None:
    d = Decoder(Limits(max_bulk=10, max_elements=10))
    d.feed(b"$11\r\n")
    with pytest.raises(ProtocolError, match="limit"):
        d.decode_one()
    d = Decoder(Limits(max_bulk=10, max_elements=10))
    d.feed(b"*11\r\n")
    with pytest.raises(ProtocolError, match="limit"):
        d.decode_one()


@settings(max_examples=300, deadline=None)
@given(st.binary(max_size=40), st.binary(min_size=2, max_size=2))
def test_a_bulk_without_its_crlf_is_refused(body: bytes, tail: bytes) -> None:
    if tail == b"\r\n":
        return
    d = Decoder()
    d.feed(b"$%d\r\n" % len(body) + body + tail)
    with pytest.raises(ProtocolError):
        d.decode_one()
