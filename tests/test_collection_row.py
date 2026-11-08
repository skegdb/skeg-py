"""`Collection.get(..., with_payload=True)`: the row read whole
(`SKEG.VGET name id WITHPAYLOAD`), decoded strictly."""

from __future__ import annotations

import dataclasses
import struct

import pytest

from collection_fake import FakeServer, cfg
from skeg._collection_keys import encode_forward
from skeg._id_map import run
from skeg._open import open_collection
from skeg.collection import Collection, Row
from skeg.errors import (
    NotSent,
    ProtocolError,
    ServerError,
    StaleDescriptor,
    Unsupported,
)
from test_vector_api_08 import Peer

INC = "18e089aa2eb260288d62f7294c394b6d"
OTHER = "0" * 32
U64_MAX = 2**64 - 1
VEC = struct.pack("<4f", 0.5, 0.25, -1.0, 2.0)
BUSY = b"-BACKPRESSURE [BUSY] the row changed during each of 3 reads; retry\r\n"
NULL = b"_\r\n"


def bulk(b: bytes) -> bytes:
    return b"$%d\r\n%s\r\n" % (len(b), b)


def row(*fields: bytes | None) -> bytes:
    return b"*%d\r\n" % len(fields) + b"".join(
        NULL if f is None else bulk(f) for f in fields
    )


def live_row(payload: bytes | None = b"lang=it", version: bytes = b"7") -> bytes:
    return row(VEC, payload, version, INC.encode())


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.now += s


def coll(
    *replies: bytes,
    features: bool = True,
    id_kind: str = "u64",
    clock: Clock | None = None,
    interval: float = 0.05,
) -> tuple[Collection, Peer]:
    s = FakeServer()
    opened = run(open_collection("docs", cfg(dim=4), id_kind, polls=1), s)
    opened = dataclasses.replace(
        opened, descriptor=dataclasses.replace(opened.descriptor, incarnation=INC)
    )
    p = Peer(*replies)
    c = clock or Clock()
    return Collection(
        p.client.bound(), opened, polls=1, interval=interval,  # type: ignore[arg-type]
        sleep=c.sleep, clock=c, row_read=features,
    ), p  # fmt: skip


# ── capability ───────────────────────────────────────────────────────


def test_without_the_feature_nothing_is_sent() -> None:
    c, p = coll(live_row(), features=False)
    with pytest.raises(Unsupported, match="vget.withpayload"):
        c.get(1, with_payload=True)
    assert p.sent() == []


def test_the_plain_get_does_not_need_the_feature() -> None:
    c, p = coll(bulk(VEC), features=False)
    assert c.get(1) == VEC
    assert p.sent() == [[b"SKEG.VGET", b"docs", b"1"]]


@pytest.mark.parametrize(
    "caps, want",
    [
        ({b"features": [b"vget.withpayload"]}, True),
        ({b"features": [b"vsearch.filter", b"vget.withpayload"]}, True),
        ({b"features": [b"vsearch.filter"]}, False),
        ({b"features": []}, False),
        ({}, False),
        ({b"features": b"vget.withpayload"}, False),  # not a list
        ({b"features": [b"VGET.WITHPAYLOAD"]}, False),
        ({b"features": [b"vget.withpayload.v2"]}, False),
    ],
)
def test_only_the_exact_feature_name_is_support(caps: dict, want: bool) -> None:  # type: ignore[type-arg]
    from skeg.collection import _has_feature

    assert _has_feature(caps, b"vget.withpayload") is want


# ── the four fields ──────────────────────────────────────────────────


def test_a_live_row_goes_out_as_withpayload_and_reads_back_whole() -> None:
    c, p = coll(live_row())
    r = c.get(9, with_payload=True)
    assert r == Row(key=9, id=9, vector=VEC, payload=b"lang=it", version=7)
    assert r.metadata == {"lang": "it"}
    assert p.sent() == [[b"SKEG.VGET", b"docs", b"9", b"WITHPAYLOAD"]]


def test_none_stored_and_stored_empty_stay_apart() -> None:
    c, _ = coll(live_row(None), live_row(b""))
    none, empty = c.get(1, with_payload=True), c.get(2, with_payload=True)
    assert none is not None and none.payload is None and none.metadata is None
    assert empty is not None and empty.payload == b"" and empty.metadata == {}


@pytest.mark.parametrize(
    "v", [b"0", b"1", b"9223372036854775808", b"18446744073709551615"]
)
def test_the_version_is_the_whole_u64(v: bytes) -> None:
    c, _ = coll(live_row(version=v))
    r = c.get(1, with_payload=True)
    assert r is not None and r.version == int(v)


def test_the_u64_ids_go_out_exactly() -> None:
    c, p = coll(live_row(), live_row())
    c.get(0, with_payload=True)
    c.get(U64_MAX, with_payload=True)
    assert [x[2] for x in p.sent()] == [b"0", b"18446744073709551615"]


def test_an_absent_row_in_this_incarnation_is_none() -> None:
    c, _ = coll(row(None, None, None, INC.encode()))
    assert c.get(1, with_payload=True) is None


@pytest.mark.parametrize(
    "reply",
    [
        bulk(VEC),  # the plain form's reply
        b"*3\r\n" + bulk(VEC) + NULL + bulk(b"7"),
        b"*5\r\n" + bulk(VEC) + NULL + bulk(b"7") + bulk(INC.encode()) + NULL,
        row(b"", None, b"7", INC.encode()),  # empty vector
        row(VEC[:6], None, b"7", INC.encode()),  # not whole f32s
        b"*4\r\n:1\r\n" + NULL + bulk(b"7") + bulk(INC.encode()),
        b"*4\r\n" + bulk(VEC) + b":0\r\n" + bulk(b"7") + bulk(INC.encode()),
        b"*4\r\n" + bulk(VEC) + NULL + b":7\r\n" + bulk(INC.encode()),  # integer
        row(VEC, None, b"18446744073709551616", INC.encode()),  # over u64
        row(VEC, None, b"-1", INC.encode()),
        row(VEC, None, b"+7", INC.encode()),
        row(VEC, None, b"07", INC.encode()),
        row(VEC, None, b" 7", INC.encode()),
        row(VEC, None, b"", INC.encode()),
        row(VEC, None, b"\xd9\xa7", INC.encode()),  # a non-ASCII digit
        row(VEC, None, b"7", INC.upper().encode()),
        row(VEC, None, b"7", INC[:31].encode()),
        row(VEC, None, b"7", INC.encode() + b"0"),
        row(VEC, None, b"7", b"g" * 32),
        b"*4\r\n" + bulk(VEC) + NULL + bulk(b"7") + b":1\r\n",
        row(VEC, None, None, INC.encode()),  # vector without version
        row(None, None, b"7", INC.encode()),  # version without vector
        row(None, b"lang=it", None, INC.encode()),  # payload without row
        row(None, b"", None, INC.encode()),
    ],
)
def test_a_reply_out_of_the_contract_is_a_protocol_error(reply: bytes) -> None:
    c, _ = coll(reply)
    with pytest.raises(ProtocolError):
        c.get(1, with_payload=True)


def test_another_dim_is_a_stale_descriptor() -> None:
    c, _ = coll(row(VEC[:8], None, b"7", INC.encode()))
    with pytest.raises(StaleDescriptor, match="dim"):
        c.get(1, with_payload=True)


# ── incarnation ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "reply",
    [
        row(VEC, b"x=1", b"7", OTHER.encode()),
        row(None, None, None, OTHER.encode()),  # absent, in another index
        row(VEC, b"x=1", b"7", None),  # legacy: no incarnation
        row(None, None, None, None),
    ],
)
def test_another_incarnation_is_a_stale_descriptor(reply: bytes) -> None:
    c, _ = coll(reply)
    with pytest.raises(StaleDescriptor, match="incarnation"):
        c.get(1, with_payload=True)


# ── string keys ──────────────────────────────────────────────────────


def test_an_unmapped_string_key_is_none_and_sends_only_the_lookup() -> None:
    c, p = coll(NULL, id_kind="string")
    assert c.get("doc-a", with_payload=True) is None
    assert [x[0] for x in p.sent()] == [b"GET"]


def test_a_string_key_reads_its_mapped_id() -> None:
    c, p = coll(bulk(encode_forward(42, b"doc-a")), live_row(), id_kind="string")
    assert c.get("doc-a", with_payload=True) == Row(
        key="doc-a", id=42, vector=VEC, payload=b"lang=it", version=7
    )
    assert p.sent()[1] == [b"SKEG.VGET", b"docs", b"42", b"WITHPAYLOAD"]


# ── Busy and the deadline ────────────────────────────────────────────


def test_busy_without_a_deadline_is_raised_and_not_retried() -> None:
    c, p = coll(BUSY, live_row())
    with pytest.raises(ServerError) as e:
        c.get(1, with_payload=True)
    assert e.value.retryable and e.value.error_code == "BUSY"
    assert len(p.sent()) == 1


def test_busy_is_read_again_within_the_deadline() -> None:
    clock = Clock()
    c, p = coll(BUSY, BUSY, live_row(), clock=clock)
    r = c.get(1, with_payload=True, deadline=1.0)
    assert r is not None and r.version == 7
    assert len(p.sent()) == 3
    assert clock.slept == [0.05, 0.05]


def test_busy_past_the_deadline_raises_the_last_busy_and_sends_no_more() -> None:
    clock = Clock()
    c, p = coll(BUSY, BUSY, BUSY, live_row(), clock=clock, interval=0.4)
    with pytest.raises(ServerError, match=r"\[BUSY\]"):
        c.get(1, with_payload=True, deadline=1.0)
    assert len(p.sent()) == 3  # at 0, 0.4, 0.8; none at or past 1.0
    assert clock.slept == [0.4, 0.4, pytest.approx(0.2)]  # never past the end
    assert clock.now == pytest.approx(1.0)


@pytest.mark.parametrize(
    "reply",
    [
        b"-BACKPRESSURE [MEMORY] over the reply credit\r\n",
        b"-RATELIMITED [RATE] slow down\r\n",
        b"-ERR [NOT_FOUND] vindex 'docs' not found\r\n",
        b"-ERR [BUSY] not the BACKPRESSURE word\r\n",
    ],
)
def test_only_backpressure_busy_is_read_again(reply: bytes) -> None:
    c, p = coll(reply, live_row())
    with pytest.raises(ServerError):
        c.get(1, with_payload=True, deadline=1.0)
    assert len(p.sent()) == 1


def test_a_deadline_spent_in_the_lookup_sends_no_read() -> None:
    clock = Clock()
    c, p = coll(
        bulk(encode_forward(42, b"doc-a")), live_row(), id_kind="string", clock=clock
    )
    real = p.client._cmd

    def slow(parts: list[bytes], expect: int | None = None) -> object:
        out = real(parts, expect)
        clock.now += 2.0
        return out

    p.client._cmd = slow  # type: ignore[method-assign]
    with pytest.raises(NotSent, match="deadline"):
        c.get("doc-a", with_payload=True, deadline=1.0)
    assert [x[0] for x in p.sent()] == [b"GET"]


@pytest.mark.parametrize("bad", [0, -1.0, True, "1"])
def test_a_bad_deadline_is_refused_before_sending(bad: object) -> None:
    c, p = coll(live_row())
    with pytest.raises((TypeError, ValueError)):
        c.get(1, with_payload=True, deadline=bad)  # type: ignore[arg-type]
    assert p.sent() == []


def test_a_deadline_passed_before_the_lookup_sends_nothing() -> None:
    class Ticking(Clock):
        def __call__(self) -> float:
            self.now += 2.0  # every reading of the clock is 2 s later
            return self.now

    c, p = coll(
        bulk(encode_forward(42, b"doc-a")),
        live_row(),
        id_kind="string",
        clock=Ticking(),
    )
    with pytest.raises(NotSent, match="deadline"):
        c.get("doc-a", with_payload=True, deadline=1.0)
    assert p.sent() == []


# ── live ─────────────────────────────────────────────────────────────


def _live(resp_server: dict, name: str):  # type: ignore[no-untyped-def, type-arg]
    from skeg.config import IndexConfig
    from skeg.resp import RespClient

    cl = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    cl.hello(3)
    cfg_ = IndexConfig(dim=4, embedding_space="m", kind="f32", backend="flat")
    return cl, Collection.open(cl, name, cfg_), cfg_


def _cleanup(cl, name: str) -> None:  # type: ignore[no-untyped-def]
    from skeg._collection_keys import NameKeys

    try:
        cl.vindex_drop(name)
    except ServerError:
        pass
    k = NameKeys(name)
    cl.delete(k.descriptor, k.init)
    cl.close()


def test_live_rows_read_back_as_stored(resp_server: dict) -> None:  # type: ignore[type-arg]
    import uuid

    name = f"rowlive{uuid.uuid4().hex[:8]}"
    cl, c, _ = _live(resp_server, name)
    try:
        assert c._row_read  # the server announces vget.withpayload
        c.add(1, VEC, metadata={"lang": "it"})
        c.add(2, VEC)  # PAYLOAD "": stored empty
        cl.vset(name, 3, VEC)  # no PAYLOAD: none stored
        c.add(U64_MAX, VEC, metadata={"n": 7})
        one = c.get(1, with_payload=True)
        assert one is not None and one.vector == VEC and one.metadata == {"lang": "it"}
        two = c.get(2, with_payload=True)
        assert two is not None and two.payload == b"" and two.metadata == {}
        three = c.get(3, with_payload=True)
        assert three is not None and three.payload is None
        top = c.get(U64_MAX, with_payload=True)
        assert top is not None and top.id == U64_MAX and top.metadata == {"n": 7}
        cl.vset(name, 1, VEC)  # no PAYLOAD: the payload is carried
        again = c.get(1, with_payload=True)
        assert again is not None and again.payload == b"lang=it"
        assert again.version > one.version
        c.delete(1)
        assert c.get(1, with_payload=True) is None
        assert c.get(99, with_payload=True) is None
        assert c.get(2) == VEC  # the plain form, unchanged
    finally:
        _cleanup(cl, name)


def test_live_a_recreated_index_is_a_stale_descriptor(resp_server: dict) -> None:  # type: ignore[type-arg]
    import uuid

    name = f"rowinc{uuid.uuid4().hex[:8]}"
    cl, c, _ = _live(resp_server, name)
    try:
        c.add(1, VEC)
        cl.vindex_drop(name)
        cl.vindex_create(name, 4, kind="f32", backend="flat", persistence="ephemeral")
        cl.vset(name, 1, VEC, payload=b"")
        for key in (1, 2):  # present and absent: both in the new incarnation
            with pytest.raises(StaleDescriptor, match="incarnation"):
                c.get(key, with_payload=True)
    finally:
        _cleanup(cl, name)


def test_live_a_row_overwritten_meanwhile_is_never_crossed(resp_server: dict) -> None:  # type: ignore[type-arg]
    import threading
    import uuid

    from skeg.resp import RespClient

    name = f"rowrace{uuid.uuid4().hex[:8]}"
    cl, c, _ = _live(resp_server, name)
    pairs = {
        struct.pack("<4f", 1, 0, 0, 0): b"v=1",
        struct.pack("<4f", 0, 1, 0, 0): b"v=2",
    }
    w = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    w.hello(3)
    stop = threading.Event()

    def writer() -> None:
        while not stop.is_set():
            for v, p in pairs.items():
                w.vset(name, 1, v, payload=p)

    try:
        w.vset(name, 1, struct.pack("<4f", 1, 0, 0, 0), payload=b"v=1")
        t = threading.Thread(target=writer)
        t.start()
        try:
            seen, last = set(), -1
            for _ in range(400):
                r = c.get(1, with_payload=True, deadline=5.0)
                assert r is not None and pairs[r.vector] == r.payload
                assert r.version >= last
                seen.add(r.payload)
                last = r.version
        finally:
            stop.set()
            t.join()
        assert len(seen) == 2  # both writes were read
    finally:
        w.close()
        _cleanup(cl, name)
