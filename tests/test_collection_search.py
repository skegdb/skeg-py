"""C5: search, and string ids resolved from the handle's incarnation.

The hit parser first: ids exact in u64, finite scores, payload bulk or
null. Then hit -> resolution -> public result, replayed on every final
store of the PY04 model (its traces unchanged).
"""

from __future__ import annotations

import struct

import pytest

from collection_fake import DataServer, cfg
from id_map_model import explore
from skeg._collection_keys import ID_MAX, Keys, encode_reverse
from skeg._id_map import run
from skeg._open import open_collection
from skeg.collection import Collection, Match
from skeg.errors import (
    MappingCorrupt,
    OutcomeUnknown,
    ProtocolError,
    ServerError,
    StaleSession,
)
from skeg.resp import _hits
from test_id_map_model import CASES, K, replay
from test_vector_api_08 import Peer

U64_MAX = 2**64 - 1
VEC = [0.5, 0.25, -1.0, 2.0]


def bulk(b: bytes) -> bytes:
    return b"$%d\r\n%s\r\n" % (len(b), b)


def reply(*items: bytes) -> bytes:
    return b"*%d\r\n" % len(items) + b"".join(items)


# ── the hit parser ───────────────────────────────────────────────────


@pytest.mark.parametrize("i", [0, 1, ID_MAX, ID_MAX + 1, U64_MAX])
def test_hit_ids_are_exact_in_u64(i: int) -> None:
    hits = _hits([str(i).encode(), 0.5], False)
    assert hits[0].id == i and type(hits[0].id) is int


@pytest.mark.parametrize(
    "bad",
    [
        b"-1",
        b"18446744073709551616",  # 2**64
        b"99999999999999999999999",
        b"+1",
        b" 1",
        b"1 ",
        b"01",
        b"1.0",
        b"1e3",
        b"1_0",
        b"",
        b"\xd9\xa1",  # Arabic-Indic digit one
        7,  # a RESP integer: the server sends a bulk
        True,
        0.0,
        None,
        [b"1"],
    ],
)
def test_a_bad_hit_id_is_a_protocol_error(bad: object) -> None:
    with pytest.raises(ProtocolError, match="id"):
        _hits([bad, 0.5], False)


@pytest.mark.parametrize("score", [0.5, -1.0, 0.0, b"0.25", b"-3", b"1e-07"])
def test_finite_scores_pass_as_floats(score: object) -> None:
    s = _hits([b"1", score], False)[0].score
    assert type(s) is float and s == float(score)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        b"nan",
        b"inf",
        b"-inf",
        b"1_0",
        b" 1",
        b"0x10",
        b"",
        True,
        1,  # a RESP integer: the server sends a double
        None,
        [0.5],
    ],
)
def test_a_bad_score_is_a_protocol_error(bad: object) -> None:
    with pytest.raises(ProtocolError, match="score"):
        _hits([b"1", bad], False)


def test_payload_is_bulk_or_null() -> None:
    hits = _hits([b"1", 0.5, b"", b"2", 0.25, None, b"3", 0.1, bytearray(b"p")], True)
    assert [h.payload for h in hits] == [b"", None, b"p"]
    assert type(hits[2].payload) is bytes


@pytest.mark.parametrize("bad", [7, 0.5, True, [b"p"], {b"k": b"v"}, "p"])
def test_a_payload_of_another_type_is_a_protocol_error(bad: object) -> None:
    with pytest.raises(ProtocolError, match="payload"):
        _hits([b"1", 0.5, bad], True)


def test_the_wire_reply_keeps_big_ids_exact() -> None:
    p = Peer(reply(bulk(str(U64_MAX).encode()), b",0.5\r\n", bulk(b"0"), b",0.25\r\n"))
    hits = p.client.vsearch("d", VEC, k=2)
    assert [(h.id, h.score) for h in hits] == [(U64_MAX, 0.5), (0, 0.25)]


# ── search on a u64 collection ───────────────────────────────────────


def u64_coll(*replies: bytes) -> tuple[Collection, Peer]:
    from collection_fake import FakeServer

    opened = run(open_collection("docs", cfg(), "u64", polls=1), FakeServer())
    p = Peer(*replies)
    return Collection(p.client.bound(), opened), p  # type: ignore[arg-type]


def test_u64_hits_come_back_exact_in_order_with_scores_and_payload() -> None:
    c, p = u64_coll(
        reply(
            bulk(str(U64_MAX).encode()),
            b",0.25\r\n",
            bulk(b"a"),
            bulk(b"0"),
            b",0.75\r\n",
            b"_\r\n",
        )  # fmt: skip
    )
    out = c.search(VEC, k=2, with_payload=True)
    # the server's order, even when the scores run the other way
    assert out == [
        Match(key=U64_MAX, id=U64_MAX, score=0.25, payload=b"a"),
        Match(key=0, id=0, score=0.75, payload=None),
    ]
    assert [x[0] for x in p.sent()] == [b"SKEG.VSEARCH"]  # nothing to resolve


def test_search_checks_query_and_k_before_sending() -> None:
    c, p = u64_coll()
    for call in (
        lambda: c.search([1.0, 2.0]),
        lambda: c.search(b"\x00" * 3),
        lambda: c.search(VEC, k=0),
        lambda: c.search(VEC, k=True),
    ):
        with pytest.raises((TypeError, ValueError)):
            call()  # type: ignore[no-untyped-call]
    assert p.sent() == []


def test_more_hits_than_k_is_a_protocol_error() -> None:
    c, _ = u64_coll(reply(bulk(b"1"), b",0.5\r\n", bulk(b"2"), b",0.4\r\n"))
    with pytest.raises(ProtocolError, match="k=1"):
        c.search(VEC, k=1)


# ── search on a string collection ────────────────────────────────────


class SearchServer(DataServer):
    """DataServer whose VSEARCH answers fixed hits; it counts what was asked."""

    def __init__(
        self, hits: list[tuple[int, float, bytes | None]] | None = None
    ) -> None:
        super().__init__()
        self.hits = hits or []

    def vsearch(self, name: str, query: bytes, **kw: object) -> list[object]:
        from skeg.binary import Hit

        self.ops.append(("vsearch", kw.get("k")))
        return [Hit(id=i, score=s, payload=p) for i, s, p in self.hits]


def str_coll(s: SearchServer) -> Collection:
    opened = run(open_collection("docs", cfg(), "string", polls=1), s)
    s.ops.clear()
    return Collection(s, opened, polls=1, sleep=lambda _: None)  # type: ignore[arg-type]


def keys(c: Collection) -> Keys:
    return Keys("docs", c.descriptor.incarnation)


def test_string_hits_resolve_in_order_with_one_read_each() -> None:
    s = SearchServer()
    c = str_coll(s)
    for e in ("a", "b", "ç"):
        c.add(e, VEC)
    s.hits = [(3, 0.1, None), (1, 0.9, b"p"), (2, 0.5, b"")]
    s.ops.clear()
    out = c.search(VEC, k=3, with_payload=True)
    assert out == [
        Match(key="ç", id=3, score=0.1, payload=None),
        Match(key="a", id=1, score=0.9, payload=b"p"),
        Match(key="b", id=2, score=0.5, payload=b""),
    ]
    k = keys(c)
    assert s.ops == [("vsearch", 3)] + [("get", k.reverse(i)) for i in (3, 1, 2)]


def test_resolution_reads_the_handle_incarnation() -> None:
    s = SearchServer()
    c = str_coll(s)
    c.add("a", VEC)
    other = Keys("docs", "inc-other")
    s.data[other.reverse(1)] = encode_reverse(b"intruder")
    s.hits = [(1, 0.5, None)]
    assert c.search(VEC, k=1)[0].key == "a"
    del s.data[keys(c).reverse(1)]
    with pytest.raises(MappingCorrupt):  # another incarnation's record is not ours
        c.search(VEC, k=1)


@pytest.mark.parametrize(
    "raw",
    [
        None,  # absent
        b"R1short",
        b"F1" + b"\x00" * 40,
        b"R1" + b"\x00" * 32 + b"x",  # digest wrong
        encode_reverse(b"\xff\xfe"),  # not UTF-8
        encode_reverse(b"x" * 1025),  # too long for an external id
    ],
)
def test_a_hit_without_a_valid_reverse_is_corrupt_and_nothing_is_dropped(
    raw: bytes | None,
) -> None:
    s = SearchServer()
    c = str_coll(s)
    c.add("a", VEC)
    c.add("b", VEC)
    if raw is None:
        del s.data[keys(c).reverse(2)]
    else:
        s.data[keys(c).reverse(2)] = raw
    s.hits = [(1, 0.9, None), (2, 0.5, None)]
    before = dict(s.data)
    with pytest.raises(MappingCorrupt):
        c.search(VEC, k=2)
    assert s.data == before  # no repair


@pytest.mark.parametrize("i", [0, ID_MAX + 1, U64_MAX])
def test_a_string_hit_outside_the_mapper_range_is_corrupt_without_a_read(
    i: int,
) -> None:
    s = SearchServer([(i, 0.5, None)])
    c = str_coll(s)
    with pytest.raises(MappingCorrupt):
        c.search(VEC, k=1)
    assert s.ops == [("vsearch", 1)]


@pytest.mark.parametrize(
    "fail",
    [ServerError("ERR shard unavailable"), OutcomeUnknown("reply lost")],
)
def test_an_error_mid_resolution_returns_no_list_and_writes_nothing(
    fail: Exception,
) -> None:
    s = SearchServer()
    c = str_coll(s)
    for e in ("a", "b", "c"):
        c.add(e, VEC)
    s.hits = [(1, 0.9, None), (2, 0.5, None), (3, 0.1, None)]
    reads = 0
    get = s.get

    def failing_get(key: bytes) -> bytes | None:
        nonlocal reads
        reads += 1
        if reads == 2:
            raise fail
        return get(key)

    s.get = failing_get  # type: ignore[method-assign]
    before, writes = dict(s.data), s._writes
    with pytest.raises(type(fail)):
        c.search(VEC, k=3)
    assert reads == 2  # stopped there: the third hit is not read
    assert s.data == before and s._writes == writes


def test_a_login_between_search_and_resolution_stops_the_next_read() -> None:
    hello = b"%1\r\n+server\r\n+skeg\r\n"
    p = Peer(reply(bulk(b"1"), b",0.5\r\n", bulk(b"2"), b",0.4\r\n"), hello)
    view = p.client.bound()

    class LoginAfterSearch:
        def __getattr__(self, name: str) -> object:
            return getattr(view, name)

        def vsearch(self, *a: object, **kw: object) -> object:
            out = view.vsearch(*a, **kw)
            p.client.hello(3, auth=("bob", "pw"))  # someone else logs in
            return out

    opened = run(open_collection("docs", cfg(), "string", polls=1), DataServer())
    c = Collection(LoginAfterSearch(), opened, polls=1)  # type: ignore[arg-type]
    with pytest.raises(StaleSession):
        c.search(VEC, k=2)
    assert [x[0] for x in p.sent()] == [b"SKEG.VSEARCH", b"HELLO"]  # no GET


# ── replay: every PY04 final store, hit -> resolution -> result ──────


def test_every_py04_store_resolves_each_vector_hit_to_its_mapping() -> None:
    n = 0
    for name, (exts, faults, start) in CASES.items():
        for t in explore(exts, polls=1, max_faults=faults, start=start):
            _, data = replay(exts, t, start)
            fwd = dict(t.store.forward)
            # a vector exists only for an id an add got back
            got = sorted({o[1] for o in t.outcomes if o and o[0] == "ok"})
            s = SearchServer([(i, 1.0 / (j + 1), None) for j, i in enumerate(got)])
            c = str_coll(s)
            ours = keys(c)._ns  # type: ignore[attr-defined]
            s.data.update({k.replace(K._ns, ours, 1): v for k, v in data.items()})  # type: ignore[attr-defined]
            s.ops.clear()
            out = c.search(VEC, k=max(1, len(got)))
            assert [(m.id, m.score) for m in out] == [(h[0], h[1]) for h in s.hits]
            for m in out:
                assert fwd[m.key] == m.id, (name, t.choices)  # type: ignore[index]
            assert len(s.ops) == 1 + len(got)  # one read per hit
            n += 1
    assert n > 1000, n


# ── live ─────────────────────────────────────────────────────────────


def test_live_search_resolves_string_ids(resp_server: dict) -> None:  # type: ignore[type-arg]
    import uuid

    from skeg.config import IndexConfig
    from skeg.resp import RespClient

    name = f"c5live{uuid.uuid4().hex[:8]}"
    config = IndexConfig(dim=4, embedding_space="m", kind="f32", backend="flat")
    cl = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    cl.hello(3)
    try:
        c = Collection.open(cl, name, config, id_kind="string")
        vecs = {"a": [1.0, 0, 0, 0], "b": [0, 1.0, 0, 0], "ç": [1.0, 1.0, 0, 0]}
        for e, v in vecs.items():
            c.add(e, v)
        out = c.search([1.0, 0.1, 0, 0], k=3)
        assert [m.key for m in out] == ["a", "ç", "b"]
        assert [m.id for m in out] == [1, 3, 2]
        raw = cl.vsearch(name, struct.pack("<4f", 1.0, 0.1, 0, 0), k=3)
        assert [(m.id, m.score) for m in out] == [(h.id, h.score) for h in raw]
        u = Collection.open(cl, name + "u", config)
        u.add(U64_MAX, [1.0, 0, 0, 0])
        u.add(0, [0, 1.0, 0, 0])
        assert [m.key for m in u.search([1.0, 0, 0, 0], k=2)] == [U64_MAX, 0]
    finally:
        from skeg._collection_keys import NameKeys

        for n in (name, name + "u"):
            try:
                cl.vindex_drop(n)
            except ServerError:
                pass
            k = NameKeys(n)
            cl.delete(k.descriptor, k.init)
        cl.close()
