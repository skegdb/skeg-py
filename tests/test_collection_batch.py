"""C6: batches. The batch model (batch_model.py) replayed against
`Collection.add_many` through the real client and decoder, then string ids,
reads and `search_many`.
"""

from __future__ import annotations

import itertools
import socket
import struct
from collections.abc import Iterator

import pytest

from batch_model import KINDS, check
from batch_model import run as model_run
from collection_fake import DataServer, FakeServer, cfg
from skeg._id_map import run
from skeg._open import open_collection
from skeg.collection import Batch, Collection, Match, Refused, Unknown, Written
from skeg.errors import (
    MappingCorrupt,
    NotSent,
    OutcomeUnknown,
    ProtocolError,
    ServerError,
    StaleDescriptor,
)
from test_vector_api_08 import Peer

U64_MAX = 2**64 - 1
KEYS = [7, 7, 0, U64_MAX]  # a duplicate and both u64 edges
HELLO = b"%1\r\n+server\r\n+skeg\r\n"
REPLY = {"ok": b"+OK\r\n", "refused": b"-BACKPRESSURE shard queue full, retry\r\n",
         "bad": b":1\r\n"}  # fmt: skip
OPENED_U64 = run(open_collection("docs", cfg(), "u64", polls=1), FakeServer())


def vec(p: int) -> list[float]:
    return [float(p), 0.0, 0.0, 1.0]


def f32(xs: list[float]) -> bytes:
    return struct.pack(f"<{len(xs)}f", *xs)


class Clock:
    """Call 0 fixes the deadline; check c (from 0) is late from `late_at`."""

    def __init__(self, late_at: int | None) -> None:
        self.calls, self.late_at = 0, late_at

    def __call__(self) -> float:
        c, self.calls = self.calls, self.calls + 1
        if c == 0 or self.late_at is None:
            return 0.0
        return 1.0 if c - 1 >= self.late_at else 0.0


class LoginBefore:
    """A view that logs the connection in again before pipeline call `n`."""

    def __init__(self, p: Peer, n: int | None) -> None:
        self.p, self.n, self.calls = p, n, 0
        self.view = p.client.bound()

    def __getattr__(self, name: str) -> object:
        return getattr(self.view, name)

    def pipeline(self, *a: object, **kw: object) -> list[object]:
        if self.calls == self.n:
            self.p.client.hello(3, auth=("bob", "pw"))
        self.calls += 1
        return self.view.pipeline(*a, **kw)  # type: ignore[arg-type]


def shape(o: object) -> str:
    if isinstance(o, Written):
        return "written"
    if isinstance(o, Refused):
        if o.stage == "input":
            return "invalid"
        return "notsent" if o.reason.startswith("not sent") else "refused"
    assert isinstance(o, Unknown), o
    return "unknown"


STOPS = {"deadline": "deadline", "input": "input", "identity": "login",
         "reply lost": "lost"}  # fmt: skip


def replay(kinds: tuple[str, ...], cap: int, ev: dict[str, int]) -> None:
    t = model_run(kinds, cap, **ev)
    check(t, cap)
    stream = b""
    answered = 0
    for w in t.windows:
        if not w:
            stream += HELLO
        for p in w:
            if ev.get("replies") is None or answered < ev["replies"]:
                stream += REPLY[kinds[p]]
                answered += 1
    p = Peer(stream)
    if ev.get("replies") is not None:
        p.theirs.shutdown(socket.SHUT_WR)
    view = LoginBefore(p, ev.get("login_before"))
    c = Collection(view, OPENED_U64, clock=Clock(ev.get("late_at")))  # type: ignore[arg-type]
    pulled = 0

    def items() -> Iterator[tuple[int, list[float]]]:
        nonlocal pulled
        for q, k in enumerate((*kinds, "end")):
            pulled += 1
            if q == ev.get("raise_at"):
                raise RuntimeError("source failed")
            if k == "end":
                return
            yield KEYS[q], ([1.0] if k == "invalid" else vec(q))

    b = c.add_many(items(), window=cap, deadline=0.5)
    assert [shape(o) for o in b.results] == t.results, (kinds, cap, ev)
    stop = None if b.stopped is None else STOPS[b.stopped.split(":")[0]]
    assert (stop, b.stopped_at) == (t.stopped, t.stopped_at), (kinds, cap, ev, b)
    assert pulled == t.taken + t.at_end  # the call that raised or ended counts
    sent = [x for x in p.sent() if x[0] != b"HELLO"]
    want = [[b"SKEG.VSET", b"docs", str(KEYS[q]).encode(), f32(vec(q))] for q in t.sent]
    assert sent == want, (kinds, cap, ev)
    for q, o in enumerate(b.results):
        if not isinstance(o, Refused) or o.stage != "input":
            assert o.id == KEYS[q]  # type: ignore[union-attr]


def events(n: int) -> Iterator[dict[str, int]]:
    one = (
        [("raise_at", i) for i in range(n + 1)]
        + [("login_before", i) for i in range(n)]
        + [("late_at", i) for i in range(2 * n + 1)]
        + [("replies", i) for i in range(n)]
    )
    yield {}
    for e in one:
        yield dict([e])
    for a, b in itertools.combinations(one, 2):
        if a[0] != b[0]:
            yield dict([a, b])


def test_every_model_trace_replays_against_add_many() -> None:
    n = 0
    stops: set[str | None] = set()
    for kinds in itertools.product(KINDS, repeat=3):
        for cap in (1, 2):
            for ev in events(3):
                replay(kinds, cap, ev)
                stops.add(model_run(kinds, cap, **ev).stopped)
                n += 1
    assert stops == {None, "deadline", "input", "login", "lost"}
    assert n > 10_000, n


def test_the_model_checks_bite() -> None:
    t = model_run(("ok", "ok"), 2, replies=1)
    t.results[1] = "written"  # confirmed without its reply
    with pytest.raises(AssertionError):
        check(t, 2)
    t = model_run(("ok", "ok", "ok"), 1)
    t.sent.append(0)  # sent twice
    with pytest.raises(AssertionError):
        check(t, 1)


# ── windows and input ────────────────────────────────────────────────


def test_windows_are_bounded_by_bytes_too() -> None:
    p = Peer(b"+OK\r\n" * 4)
    view = LoginBefore(p, None)
    c = Collection(view, OPENED_U64)  # type: ignore[arg-type]
    b = c.add_many(((i, vec(i)) for i in range(4)), window=100, max_bytes=120)
    assert b.results == [Written(id=i) for i in range(4)]
    assert view.calls == 4  # one VSET of ~70 bytes per window


def test_an_endless_input_is_read_one_window_past_the_stop() -> None:
    p = Peer(b"+OK\r\n" * 2)
    p.theirs.shutdown(socket.SHUT_WR)
    c = Collection(p.client.bound(), OPENED_U64)  # type: ignore[arg-type]
    pulled = 0

    def endless() -> Iterator[tuple[int, list[float]]]:
        nonlocal pulled
        for i in itertools.count():
            pulled += 1
            yield i, vec(i)

    b = c.add_many(endless(), window=3)
    assert b.stopped is not None and b.stopped.startswith("reply lost")
    assert [shape(o) for o in b.results] == ["written"] * 2 + ["unknown"]
    assert (b.stopped_at, pulled) == (2, 3)


def test_batch_arguments_are_checked_before_reading_the_input() -> None:
    c = Collection(Peer().client.bound(), OPENED_U64)  # type: ignore[arg-type]
    for kw in ({"window": 0}, {"max_bytes": 0}, {"deadline": -1.0}, {"window": True}):
        with pytest.raises((TypeError, ValueError)):
            c.add_many(iter(()), **kw)  # type: ignore[arg-type]


# ── string ids ───────────────────────────────────────────────────────


def str_coll(s: DataServer, **kw: object) -> Collection:
    """Open, then arm the faults: they count the collection's writes."""
    faults, replies = s.faults, s.replies
    s.faults, s.replies = {}, {}
    opened = run(open_collection("docs", cfg(), "string", polls=1), s)
    s.ops.clear()
    s._writes = 0
    s.faults, s.replies = faults, replies
    kw.setdefault("polls", 1)
    return Collection(s, opened, sleep=lambda _: None, **kw)  # type: ignore[arg-type]


class PipeServer(DataServer):
    """DataServer with a pipeline of VSET/VGET/VSEARCH, one call per window."""

    def __init__(self, *a: object, **kw: object) -> None:
        super().__init__(*a, **kw)  # type: ignore[arg-type]
        self.calls: list[list[bytes]] = []
        self.hits: list[tuple[int, float]] = []
        self.lose_after: int | None = None  # replies, then the stream ends

    def pipeline(self, cmds: list[list[bytes]], **kw: object) -> list[object]:
        out: list[object] = []
        for parts in cmds:
            if self.lose_after is not None and len(out) == self.lose_after:
                raise OutcomeUnknown("reply lost", completed=out, unknown_from=len(out))
            self.calls.append(parts)
            op, i = parts[0], int(parts[2]) if parts[0] != b"SKEG.VSEARCH" else 0
            try:
                if op == b"SKEG.VSET":
                    self.vset("docs", i, parts[3])
                    out.append(b"OK")
                elif op == b"SKEG.VGET":
                    out.append(self.vget("docs", i))
                else:
                    flat: list[object] = []
                    for h, sc in self.hits:
                        flat += [str(h).encode(), sc]
                    out.append(flat)
            except ServerError as e:
                out.append(e)
        return out


def test_string_items_map_then_go_out_as_one_window() -> None:
    s = PipeServer()
    c = str_coll(s)
    b = c.add_many([("a", vec(0)), ("b", vec(1)), ("a", vec(2))], window=8)
    assert b == Batch([Written(id=1), Written(id=2), Written(id=1)])
    assert [x[2] for x in s.calls] == [b"1", b"2", b"1"]  # each position its id
    assert s.vectors[1] == f32(vec(2))  # the later duplicate wins, in order


def test_a_mapping_refusal_stays_at_its_item() -> None:
    s = PipeServer(replies={0: "ERR shard unavailable"})  # the first election
    c = str_coll(s)
    b = c.add_many([("a", vec(0)), ("b", vec(1))])
    assert b.stopped is None
    assert b.results[0] == Unknown("ERR shard unavailable", stage="mapping")
    assert b.results[1] == Written(id=1)


def test_a_lost_mapping_reply_stops_and_the_mapped_window_is_not_sent() -> None:
    s = PipeServer({4: "after"})  # b's election applied, its reply lost
    c = str_coll(s)
    b = c.add_many([("a", vec(0)), ("b", vec(1)), ("c", vec(2))], window=8)
    assert [type(o).__name__ for o in b.results] == ["Refused", "Unknown"]
    assert b.results[0] == Refused(b.results[0].reason, id=1)  # type: ignore[union-attr]
    assert b.results[0].reason.startswith("not sent")  # type: ignore[union-attr]
    assert b.results[1].stage == "mapping"  # type: ignore[union-attr]
    assert b.stopped_at == 0 and b.stopped.startswith("reply lost")  # type: ignore[union-attr]
    assert s.calls == []  # no VSET; "c" never read


def test_the_deadline_stops_a_loser_polling_for_a_mapping() -> None:
    s = PipeServer()
    c = str_coll(s, polls=1000, clock=Clock(late_at=3))
    k = c._keys
    s.data[k.election(b"x")] = b"1"  # someone else won, never published
    b = c.add_many([("x", vec(0)), ("y", vec(1))], deadline=0.5)
    assert b.results == [Refused(b.results[0].reason, stage="mapping")]  # type: ignore[union-attr]
    assert b.stopped == "deadline" and b.stopped_at == 0
    polls = [op for op in s.ops if op == ("get", k.forward(b"x"))]
    assert len(polls) == 2  # the forward read and one poll: not 1000


def test_a_login_during_mapping_stops_before_the_next_send() -> None:
    p = Peer(b"_\r\n", HELLO)
    view = p.client.bound()

    class LoginAfterGet:
        def __getattr__(self, name: str) -> object:
            return getattr(view, name)

        def get(self, key: bytes) -> bytes | None:
            out = view.get(key)
            p.client.hello(3, auth=("bob", "pw"))
            return out

    opened = run(open_collection("docs", cfg(), "string", polls=1), DataServer())
    c = Collection(LoginAfterGet(), opened, polls=1)  # type: ignore[arg-type]
    b = c.add_many([("a", vec(0)), ("b", vec(1))])
    assert b.results == [Refused(b.results[0].reason, stage="mapping")]  # type: ignore[union-attr]
    assert b.results[0].reason.startswith("not sent")  # type: ignore[union-attr]
    assert b.stopped.startswith("identity")  # type: ignore[union-attr]
    assert [x[0] for x in p.sent()] == [b"GET", b"HELLO"]


def test_a_login_after_the_election_leaves_the_mapping_unknown() -> None:
    p = Peer(b"_\r\n", b":1\r\n", HELLO)  # forward absent, election won
    view = p.client.bound()

    class LoginAfterIncr:
        def __getattr__(self, name: str) -> object:
            return getattr(view, name)

        def incr(self, key: bytes) -> int:
            out = view.incr(key)
            p.client.hello(3, auth=("bob", "pw"))
            return out  # type: ignore[no-any-return]

    opened = run(open_collection("docs", cfg(), "string", polls=1), DataServer())
    c = Collection(LoginAfterIncr(), opened, polls=1)  # type: ignore[arg-type]
    b = c.add_many([("a", vec(0))])
    assert b.results == [Unknown(b.results[0].reason, stage="mapping")]  # type: ignore[union-attr]
    assert [x[0] for x in p.sent()] == [b"GET", b"INCR", b"HELLO"]


# ── get_many ─────────────────────────────────────────────────────────


def test_get_many_one_result_per_position() -> None:
    s = PipeServer()
    c = str_coll(s)
    c.add_many([("a", vec(0)), ("b", vec(1))])
    s.data[c._keys.forward(b"z")] = b"F1junk"
    s.calls.clear()
    b = c.get_many(["b", "nobody", "a", "", "z", "b"])
    assert b.results[0] == f32(vec(1)) and b.results[5] == f32(vec(1))
    assert b.results[1] is None and b.results[2] == f32(vec(0))
    assert isinstance(b.results[3], ValueError)
    assert isinstance(b.results[4], MappingCorrupt)
    assert b.stopped is None
    assert [x[:3] for x in s.calls] == [
        [b"SKEG.VGET", b"docs", i] for i in (b"2", b"1", b"2")
    ]


def test_get_many_tells_wrong_dim_and_malformed_apart() -> None:
    p = Peer(b"$8\r\n" + f32([1.0, 2.0]) + b"\r\n:3\r\n")
    c = Collection(p.client.bound(), OPENED_U64)  # type: ignore[arg-type]
    b = c.get_many([1, 2])
    assert isinstance(b.results[0], StaleDescriptor)
    assert isinstance(b.results[1], ProtocolError)


def test_a_lost_read_keeps_the_complete_replies() -> None:
    raw = f32(vec(0))
    p = Peer(b"$16\r\n" + raw + b"\r\n_\r\n")
    p.theirs.shutdown(socket.SHUT_WR)
    c = Collection(p.client.bound(), OPENED_U64)  # type: ignore[arg-type]
    b = c.get_many([1, 2, 3, 4], window=3)
    assert b.results[:2] == [raw, None]
    assert isinstance(b.results[2], OutcomeUnknown)
    assert (len(b.results), b.stopped_at) == (3, 2)  # 4 never read


# ── search_many ──────────────────────────────────────────────────────


def test_search_many_resolves_per_query_and_a_failure_stays_its_own() -> None:
    s = PipeServer()
    c = str_coll(s)
    c.add_many([("a", vec(0)), ("b", vec(1))])
    s.hits = [(2, 0.9), (1, 0.5)]
    good = [Match("b", 2, 0.9), Match("a", 1, 0.5)]
    q = [vec(0), [1.0], vec(1)]
    b = c.search_many(q, k=2)
    assert b.results[0] == good and b.results[2] == good
    assert isinstance(b.results[1], ValueError)
    del s.data[c._keys.reverse(1)]
    b = c.search_many([vec(0), vec(1)], k=2)
    assert all(isinstance(r, MappingCorrupt) for r in b.results)  # no shortened list
    assert b.stopped is None


def test_a_lost_resolution_stops_and_later_queries_are_not_sent() -> None:
    s = PipeServer()
    c = str_coll(s)
    c.add_many([("a", vec(0))])
    s.hits = [(1, 0.5)]
    get = s.get
    n = 0

    def lost_on_second(key: bytes) -> bytes | None:
        nonlocal n
        n += 1
        if n == 2:
            raise OutcomeUnknown("reply lost")
        return get(key)

    s.get = lost_on_second  # type: ignore[method-assign]
    b = c.search_many([vec(0)] * 4, k=1, window=3)
    assert b.results[0] == [Match("a", 1, 0.5)]
    assert isinstance(b.results[1], OutcomeUnknown)
    assert isinstance(b.results[2], NotSent)
    assert (len(b.results), b.stopped_at) == (3, 1)


def test_search_many_more_hits_than_k_is_that_querys_error() -> None:
    s = PipeServer()
    c = str_coll(s)
    s.hits = [(1, 0.5), (2, 0.4)]
    b = c.search_many([vec(0)], k=1)
    assert isinstance(b.results[0], ProtocolError)


# ── live ─────────────────────────────────────────────────────────────


def test_live_batches(resp_server: dict) -> None:  # type: ignore[type-arg]
    import uuid

    from skeg._collection_keys import NameKeys
    from skeg.config import IndexConfig
    from skeg.resp import RespClient

    name = f"c6live{uuid.uuid4().hex[:8]}"
    config = IndexConfig(dim=4, embedding_space="m", kind="f32", backend="flat")
    cl = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    cl.hello(3)
    try:
        c = Collection.open(cl, name, config, id_kind="string")
        exts = [f"doc-{i}" for i in range(300)] + ["doc-0"]
        rows = ((e, [float(i), 1.0, 0.0, 0.0]) for i, e in enumerate(exts))
        b = c.add_many(rows, window=64, max_bytes=2048, deadline=30)
        assert b.stopped is None and len(b.results) == 301
        assert [o.id for o in b.results] == list(range(1, 301)) + [1]  # type: ignore[union-attr]
        g = c.get_many(["doc-5", "nobody", "doc-0"], window=2)
        assert g.results == [f32([5.0, 1.0, 0, 0]), None, f32([300.0, 1.0, 0, 0])]
        s = c.search_many([[1.0, 1.0, 0, 0], [5.0, 1.0, 0, 0]], k=1)
        assert [r[0].key for r in s.results] == ["doc-1", "doc-5"]  # type: ignore[index]
        u = Collection.open(cl, name + "u", config)
        b = u.add_many([(U64_MAX, vec(1)), (0, vec(2)), (1, [1.0])])
        assert [shape(o) for o in b.results] == ["written", "written", "invalid"]
        assert u.get_many([U64_MAX, 0]).results == [f32(vec(1)), f32(vec(2))]
    finally:
        for n in (name, name + "u"):
            try:
                cl.vindex_drop(n)
            except ServerError:
                pass
            k = NameKeys(n)
            cl.delete(k.descriptor, k.init)
        cl.close()
