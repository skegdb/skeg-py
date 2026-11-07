"""C3: add, get and delete with u64 ids, outcome per write."""

from __future__ import annotations

import math
import struct

import pytest

from collection_fake import FakeServer, cfg
from skeg._id_map import run
from skeg._open import open_collection
from skeg.collection import Collection, Refused, Unknown, Written
from skeg.errors import ProtocolError, StaleDescriptor, StaleSession
from test_vector_api_08 import Peer

U64_MAX = 2**64 - 1
VEC = [0.5, 0.25, -1.0, 2.0]


def coll(
    *replies: bytes, dim: int = 4, id_kind: str = "u64"
) -> tuple[Collection, Peer]:
    s = FakeServer()
    opened = run(open_collection("docs", cfg(dim=dim), id_kind, polls=1), s)
    p = Peer(*replies)
    return Collection(p.client.bound(), opened), p  # type: ignore[arg-type]


def f32(xs: list[float]) -> bytes:
    return struct.pack(f"<{len(xs)}f", *xs)


# ── ids ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("i", [0, U64_MAX])
def test_the_u64_edges_go_out_exactly(i: int) -> None:
    c, p = coll(b"+OK\r\n")
    assert c.add(i, VEC) == Written(id=i)
    assert p.sent()[0][2] == str(i).encode()


@pytest.mark.parametrize("bad", [True, False, -1, U64_MAX + 1, 1.0, "1", None])
def test_bad_ids_are_refused_before_sending(bad: object) -> None:
    c, p = coll()
    for call in (lambda: c.add(bad, VEC), lambda: c.get(bad), lambda: c.delete(bad)):  # type: ignore[arg-type]
        with pytest.raises((TypeError, ValueError)):
            call()
    assert p.sent() == []


def test_a_vector_of_the_wrong_dim_is_refused_before_sending() -> None:
    c, p = coll()
    with pytest.raises(ValueError, match="dim 4"):
        c.add(1, [1.0, 2.0])
    with pytest.raises(ValueError, match="dim 4"):
        c.add(1, f32([1.0] * 5))
    assert p.sent() == []


# ── write outcomes, per command ──────────────────────────────────────

# Refused before anything was written: by the first word, or by a code
# the server decides before the write.
VSET_REFUSED = [
    b"-BACKPRESSURE [BUSY] shard queue full, retry\r\n",
    b"-BACKPRESSURE ingress budget full\r\n",
    b"-RATELIMITED tenant request rate exceeded\r\n",
    b"-CROSSSLOT keys in request don't hash to the same shard\r\n",
    b"-ERR [DIM_MISMATCH] vector dim mismatch: index has 4, got 3\r\n",
    b"-ERR [QUOTA] tenant vector quota exceeded: 10 of 10\r\n",
    b"-ERR [NOT_FOUND] vindex 'docs' not found; SKEG.VINDEX.LIST lists the indexes you can see\r\n",
    b"-ERR [TOO_LARGE] SKEG.VSET payload bytes: at most 1048576, got 2000000\r\n",
    b"-ERR [SYNTAX] wrong number of arguments for 'SKEG.VSET'\r\n",
    b"-NOAUTH Authentication required.\r\n",
]
# Anything else may have been applied: no code, a fault code, or a code or
# word this client does not know. The words of the reason are never read.
UNCERTAIN = [
    b"-ERR [STORAGE] storage error: write failed\r\n",
    b"-ERR [INDEX_FAULT] storage error: the shards disagree about vindex 'docs'\r\n",
    b"-ERR [A_FUTURE_CODE] something new\r\n",
    b"-ERR vector component 2 is not finite\r\n",
    b"-ERR vector dim mismatch: index has 4, got 3\r\n",
    b"-ERR vindex 'docs' not found; SKEG.VINDEX.LIST lists the indexes you can see\r\n",
    b"-NOTDURABLE applied, fsync failed\r\n",
]


@pytest.mark.parametrize("reply", VSET_REFUSED)
def test_add_refusals_sent_before_writing(reply: bytes) -> None:
    c, _ = coll(reply)
    assert isinstance(c.add(1, VEC), Refused)


@pytest.mark.parametrize("reply", UNCERTAIN)
def test_add_any_other_error_is_unknown(reply: bytes) -> None:
    c, _ = coll(reply)
    assert isinstance(c.add(1, VEC), Unknown)


@pytest.mark.parametrize(
    "reply",
    [
        b"-ERR vector dim mismatch: index has 4, got 3\r\n",  # no code
        b"-ERR [STORAGE] storage error: write failed\r\n",
        b"-ERR [A_FUTURE_CODE] something new\r\n",
    ],
)
def test_a_delete_without_a_refusal_code_is_unknown(reply: bytes) -> None:
    c, _ = coll(reply)
    assert isinstance(c.delete(1), Unknown)


@pytest.mark.parametrize(
    "reply",
    [
        b"-BACKPRESSURE [BUSY] shard queue full, retry\r\n",
        b"-ERR [NOT_FOUND] vindex 'docs' not found; SKEG.VINDEX.LIST lists the indexes you can see\r\n",
        b"-NOAUTH Authentication required.\r\n",
    ],
)
def test_delete_refusals(reply: bytes) -> None:
    c, _ = coll(reply)
    assert isinstance(c.delete(1), Refused)


def test_a_lost_reply_is_unknown_and_not_retried() -> None:
    c, p = coll()  # the peer never answers
    p.client._timeout = 0.2
    assert isinstance(c.add(1, VEC), Unknown)
    assert [x[0] for x in p.sent()] == [b"SKEG.VSET"]
    later = c.add(2, VEC)  # the connection closed: nothing more goes out
    assert isinstance(later, Refused) and "not sent" in later.reason
    assert p.sent() == []


def test_an_unexpected_reply_is_unknown() -> None:
    c, _ = coll(b"+QUEUED\r\n")
    assert isinstance(c.add(1, VEC), Unknown)


def test_delete_reports_whether_it_was_there() -> None:
    c, _ = coll(b":1\r\n", b":0\r\n")
    assert c.delete(1) == Written(existed=True, id=1)
    assert c.delete(1) == Written(existed=False, id=1)


# ── get reads the vector itself ──────────────────────────────────────


def test_get_returns_the_stored_floats_or_none() -> None:
    raw = f32(VEC)
    c, _ = coll(b"$16\r\n" + raw + b"\r\n", b"_\r\n")
    assert c.get(7) == raw
    assert c.get(8) is None


def test_get_tells_a_malformed_reply_from_a_wrong_dim() -> None:
    c, _ = coll(b":3\r\n")
    with pytest.raises(ProtocolError):
        c.get(1)
    c, _ = coll(b"$8\r\n" + f32([1.0, 2.0]) + b"\r\n")
    with pytest.raises(StaleDescriptor, match="dim"):
        c.get(1)


# ── identity ─────────────────────────────────────────────────────────


def test_after_a_login_the_collection_sends_nothing() -> None:
    c, p = coll(b"%1\r\n+server\r\n+skeg\r\n")
    p.client.hello(3, auth=("bob", "pw"))
    p.sent()
    for call in (lambda: c.add(1, VEC), lambda: c.get(1), lambda: c.delete(1)):
        with pytest.raises(StaleSession):
            call()
    assert p.sent() == []


# ── live ─────────────────────────────────────────────────────────────


def test_live_add_get_delete_at_the_u64_edges(resp_server: dict) -> None:  # type: ignore[type-arg]
    import uuid

    from skeg._collection_keys import NameKeys
    from skeg.config import IndexConfig
    from skeg.errors import ServerError
    from skeg.resp import RespClient

    name = f"c3live{uuid.uuid4().hex[:8]}"
    cl = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    cl.hello(3)
    try:
        c = Collection.open(
            cl,
            name,
            IndexConfig(dim=4, embedding_space="m", kind="f32", backend="flat"),
        )
        for i in (0, U64_MAX):
            assert c.add(i, VEC) == Written(id=i)
            assert c.get(i) == f32(VEC)
        assert c.get(5) is None
        assert c.delete(U64_MAX) == Written(existed=True, id=U64_MAX)
        assert c.delete(U64_MAX) == Written(existed=False, id=U64_MAX)
        assert c.get(U64_MAX) is None and c.get(0) == f32(VEC)
        bad = c.add(1, [math.nan, 0.0, 0.0, 0.0])
        assert isinstance(bad, Refused), bad  # the server's component check
    finally:
        try:
            cl.vindex_drop(name)
        except ServerError:
            pass
        k = NameKeys(name)
        cl.delete(k.descriptor, k.init)
        cl.close()


def test_an_uncertain_error_is_not_retried_on_a_live_connection() -> None:
    c, p = coll(b"-ERR storage error: write failed\r\n", b"+OK\r\n")
    assert isinstance(c.add(1, VEC), Unknown)
    assert [x[0] for x in p.sent()] == [b"SKEG.VSET"]


@pytest.mark.parametrize(
    "reply",
    [
        b"-ERR vindex 'docs' is being dropped\r\n",
        b"-ERR vindex 'do'cs' not found\r\n",
    ],
)
def test_only_the_exact_not_found_form_is_a_refusal(reply: bytes) -> None:
    c, _ = coll(reply)
    assert isinstance(c.add(1, VEC), Unknown)


@pytest.mark.parametrize(
    "reply",
    [
        b":-1\r\n",
        b":2\r\n",
        b"_\r\n",
        b"#t\r\n",
        b"#f\r\n",
        b",1\r\n",
        b"+1\r\n",
        b"$1\r\n0\r\n",
    ],
)
def test_a_delete_reply_other_than_integer_0_or_1_is_unknown(reply: bytes) -> None:
    c, p = coll(reply, b":1\r\n")
    assert isinstance(c.delete(1), Unknown)
    assert [x[0] for x in p.sent()] == [b"SKEG.VDEL"]  # not retried


# ── metadata ─────────────────────────────────────────────────────────


def test_metadata_goes_out_as_the_payload() -> None:
    c, p = coll(b"+OK\r\n")
    assert c.add(7, VEC, metadata={"lang": "en", "year": 2024}) == Written(id=7)
    sent = p.sent()[0]
    assert sent[-2:] == [b"PAYLOAD", b"lang=en year=2024"]


@pytest.mark.parametrize("empty", [None, {}])
def test_no_metadata_sends_an_empty_payload(empty: object) -> None:
    """Without PAYLOAD the server keeps the old payload; an empty one
    replaces it."""
    c, p = coll(b"+OK\r\n")
    c.add(7, VEC, metadata=empty)  # type: ignore[arg-type]
    assert p.sent()[0][-2:] == [b"PAYLOAD", b""]


@pytest.mark.parametrize(
    ("bad", "err"),
    [({"f": True}, TypeError), ({"f": "a b"}, ValueError), ({"f": "12"}, ValueError)],
)
def test_bad_metadata_is_refused_before_sending(bad: object, err: type) -> None:
    c, p = coll()
    with pytest.raises(err):
        c.add(7, VEC, metadata=bad)  # type: ignore[arg-type]
    assert p.sent() == []


def test_a_match_decodes_its_payload_as_metadata() -> None:
    from skeg.collection import Match

    m = Match(key=1, id=1, score=0.5, payload=b"lang=en year=2024")
    assert m.metadata == {"lang": "en", "year": 2024}
    assert Match(key=1, id=1, score=0.5).metadata is None
