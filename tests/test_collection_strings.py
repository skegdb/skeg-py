"""C4: string ids over the mapper, mapper -> VSET/VGET/VDEL -> outcome.

The mapper's own protocol is the PY04 replay (test_id_map_model.py),
unchanged. Here: how its results compose with the vector command into the
public outcome.
"""

from __future__ import annotations

import struct

import pytest

from collection_fake import DataServer, cfg
from skeg._collection_keys import Keys
from skeg._id_map import run
from skeg._open import open_collection
from skeg.collection import Collection, Refused, Unknown, Written
from skeg.errors import StaleSession
from test_vector_api_08 import Peer

VEC = [0.5, 0.25, -1.0, 2.0]
RAW = struct.pack("<4f", *VEC)


def coll(s, **kw) -> Collection:  # type: ignore[no-untyped-def]
    """Open on a clean server, then arm its faults: they count the
    collection's writes from 0."""
    faults, replies = s.faults, s.replies
    s.faults, s.replies = {}, {}
    opened = run(open_collection("docs", cfg(), "string", polls=1), s)
    s.ops.clear()
    s._writes = 0
    s.faults, s.replies = faults, replies
    return Collection(s, opened, polls=1, sleep=lambda _: None, **kw)  # type: ignore[arg-type]


def keys(c: Collection) -> Keys:
    return Keys("docs", c.descriptor.incarnation)


def writes(s: DataServer) -> list[tuple[str, object]]:
    return [o for o in s.ops if o[0] in ("incr", "set", "create", "vset", "vdel")]


# ── 1. validation before any effect ──────────────────────────────────


@pytest.mark.parametrize(
    ("ext", "vector"),
    [
        ("", VEC),
        ("x" * 1025, VEC),
        (b"x", VEC),
        (7, VEC),
        ("x", [1.0]),
        ("x", b"\x00" * 3),
    ],
)
def test_a_bad_ext_or_vector_spends_nothing(ext: object, vector: object) -> None:
    s = DataServer()
    c = coll(s)
    with pytest.raises((TypeError, ValueError)):
        c.add(ext, vector)  # type: ignore[arg-type]
    assert s.ops == []


# ── 2. get and delete never assign ───────────────────────────────────


def test_get_and_delete_of_an_unknown_ext_write_nothing() -> None:
    s = DataServer()
    c = coll(s)
    assert c.get("nobody") is None
    assert c.delete("nobody") == Written(existed=False, id=None)
    assert writes(s) == []
    assert all(op == "get" for op, _ in s.ops)


# ── 3. mapping and vector are separate effects ───────────────────────


def test_a_refused_vector_leaves_the_mapping_and_says_so() -> None:
    s = DataServer(replies={4: "BACKPRESSURE shard queue full, retry"})
    c = coll(s)
    out = c.add("x", VEC)
    assert out == Refused(out.reason, id=1, stage="vector")
    assert s.data[keys(c).forward(b"x")]  # the mapping stays
    assert c.add("x", VEC) == Written(id=1)


def test_an_uncertain_vector_names_its_id() -> None:
    s = DataServer(replies={4: "ERR storage error: write failed"})
    c = coll(s)
    assert c.add("x", VEC) == Unknown(
        "ERR storage error: write failed", id=1, stage="vector"
    )


# ── 4. a fault at each write of the composed add ─────────────────────
# writes: 0 election, 1 counter, 2 reverse, 3 forward, 4 VSET

INCOMPLETE = ("Refused", "mapping", None)


@pytest.mark.parametrize(
    ("at", "mode", "first", "then"),
    [
        (0, "before", ("Unknown", "mapping", None), ("Written", None, 1)),
        (0, "after", ("Unknown", "mapping", None), INCOMPLETE),
        (1, "before", ("Unknown", "mapping", None), INCOMPLETE),
        (1, "after", ("Unknown", "mapping", None), INCOMPLETE),
        (2, "before", ("Unknown", "mapping", None), INCOMPLETE),
        (2, "after", ("Unknown", "mapping", None), INCOMPLETE),
        (3, "before", ("Unknown", "mapping", None), INCOMPLETE),
        (3, "after", ("Unknown", "mapping", None), ("Written", None, 1)),
        (4, "before", ("Unknown", "vector", 1), ("Written", None, 1)),
        (4, "after", ("Unknown", "vector", 1), ("Written", None, 1)),
    ],
)
def test_a_fault_at_each_write_of_an_add(
    at: int, mode: str, first: tuple, then: tuple
) -> None:  # type: ignore[type-arg]
    def shape(o: object) -> tuple:  # type: ignore[type-arg]
        return (type(o).__name__, getattr(o, "stage", None), o.id)  # type: ignore[attr-defined]

    s = DataServer({at: mode})
    c = coll(s)
    assert shape(c.add("x", VEC)) == first
    sent = len(writes(s))
    assert sent == at + 1  # nothing after the fault: no retry
    s.faults = {}
    assert shape(c.add("x", VEC)) == then
    if then == INCOMPLETE:  # never reset, no new id spent
        k = keys(c)
        assert s.data.get(k.election(b"x")) == b"2"
        assert int(s.data.get(k.counter, b"0")) <= 1


def test_an_id_burned_by_a_fault_is_not_reused() -> None:
    s = DataServer({2: "before"})  # counter taken, reverse refused
    c = coll(s)
    c.add("x", VEC)
    s.faults = {}
    assert c.add("y", VEC) == Written(id=2)


# ── 5. identity between two mapper steps ─────────────────────────────


def test_a_login_between_two_mapper_steps_stops_the_next_one() -> None:
    hello = b"%1\r\n+server\r\n+skeg\r\n"
    p = Peer(b"_\r\n", hello)
    view = p.client.bound()

    class LoginAfterGet:
        def __getattr__(self, name: str) -> object:
            return getattr(view, name)

        def get(self, key: bytes) -> bytes | None:
            out = view.get(key)
            p.client.hello(3, auth=("bob", "pw"))  # someone else logs in
            return out

    s = DataServer()
    opened = run(open_collection("docs", cfg(), "string", polls=1), s)
    c = Collection(LoginAfterGet(), opened, polls=1)  # type: ignore[arg-type]
    with pytest.raises(StaleSession):
        c.add("x", VEC)
    assert [x[0] for x in p.sent()] == [b"GET", b"HELLO"]  # no INCR went out


# ── 6. delete keeps the mapping ──────────────────────────────────────


def test_after_delete_the_same_ext_takes_its_id_back() -> None:
    s = DataServer()
    c = coll(s)
    assert c.add("x", VEC) == Written(id=1)
    assert c.add("y", VEC) == Written(id=2)
    assert c.get("x") == RAW
    assert c.delete("x") == Written(existed=True, id=1)
    assert c.get("x") is None
    assert s.data[keys(c).forward(b"x")]
    assert c.add("x", VEC) == Written(id=1)
    assert int(s.data[keys(c).counter]) == 2


def test_get_of_a_mapped_ext_without_vector_is_none() -> None:
    s = DataServer(replies={4: "BACKPRESSURE shard queue full, retry"})
    c = coll(s)
    c.add("x", VEC)
    assert c.get("x") is None


# ── live ─────────────────────────────────────────────────────────────


def test_live_string_ids(resp_server: dict) -> None:  # type: ignore[type-arg]
    import threading
    import uuid

    from skeg.config import IndexConfig
    from skeg.errors import ServerError
    from skeg.resp import RespClient

    name = f"c4live{uuid.uuid4().hex[:8]}"
    config = IndexConfig(dim=4, embedding_space="m", kind="f32", backend="flat")

    def connect() -> RespClient:
        c = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
        c.hello(3)
        return c

    admin = connect()
    clients = [connect() for _ in range(6)]
    try:
        first = Collection.open(admin, name, config, id_kind="string")
        assert first.add("a", VEC) == Written(id=1)
        cols = [Collection.open(c, name, config, id_kind="string") for c in clients]
        out: list[object] = [None] * 6
        barrier = threading.Barrier(6)

        def go(i: int) -> None:
            barrier.wait()
            out[i] = cols[i].add("shared", VEC)

        ts = [threading.Thread(target=go, args=(i,)) for i in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert out == [Written(id=2)] * 6, out
        assert first.get("shared") == RAW
        assert first.get("never") is None
        assert first.delete("a") == Written(existed=True, id=1)
        assert first.get("a") is None
        assert first.add("a", VEC) == Written(id=1)  # its number back
    finally:
        try:
            admin.vindex_drop(name)
        except ServerError:
            pass
        for c in (admin, *clients):
            c.close()
