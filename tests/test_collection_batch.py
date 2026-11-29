"""C6: batches. The batch model (batch_model.py) replayed against
`add_many` (u64 and string ids) and `search_many` through the real client
and decoder, then targeted cases for reads, mapping and limits.
"""

from __future__ import annotations

import itertools
import math
import socket
import struct
from collections.abc import Iterator

import pytest

from batch_model import HITS, KINDS, MAP_NEW, check
from batch_model import run as model_run
from collection_fake import DataServer, FakeServer, cfg
from skeg._collection_keys import encode_forward, encode_reverse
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
    Unresolved,
)
from skeg.resp import RespClient, _vsearch_parts
from test_vector_api_08 import Peer

U64_MAX = 2**64 - 1
KEYS = [7, 7, 0, U64_MAX]  # a duplicate and both u64 edges
EXTS = ("a", "a", "b")  # a duplicate, then a new ext
HIT_EXTS = ("b", "a")  # search hits: ids 2 and 1, in the server's order
HELLO = b"%1\r\n+server\r\n+skeg\r\n"
REPLY = {"ok": b"+OK\r\n", "refused": b"-BACKPRESSURE shard queue full, retry\r\n",
         "bad": b":1\r\n"}  # fmt: skip
SEARCH = {"ok": b"*4\r\n$1\r\n2\r\n,0.9\r\n$1\r\n1\r\n,0.5\r\n",
          "refused": b"-ERR index busy\r\n", "bad": b":1\r\n"}  # fmt: skip
OPENED_U64 = run(open_collection("docs", cfg(), "u64", polls=1), FakeServer())
OPENED_STR = run(open_collection("docs", cfg(), "string", polls=1), DataServer())
STR_KEYS = Collection(DataServer(), OPENED_STR)._keys  # type: ignore[arg-type]


def vec(p: int) -> list[float]:
    return [float(p), 0.0, 0.0, 1.0]


def f32(xs: list[float]) -> bytes:
    return struct.pack(f"<{len(xs)}f", *xs)


def bulk(b: bytes) -> bytes:
    return b"$%d\r\n%s\r\n" % (len(b), b)


def vset_size(key: int) -> int:
    return len(
        RespClient._encode(
            [b"SKEG.VSET", b"docs", b"%d" % key, f32(vec(0)), b"PAYLOAD", b""]
        )
    )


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
            return "big" if "max_bytes" in o.reason else "invalid"
        return "notsent" if o.reason.startswith("not sent") else "refused"
    assert isinstance(o, Unknown), o
    return "unknown"


def search_shape(o: object) -> str:
    for cls, name in ((OutcomeUnknown, "lost"), (ProtocolError, "bad"),
                      (ServerError, "refused"), (ValueError, "invalid"),
                      (NotSent, "notsent"), (Unresolved, "unresolved")):  # fmt: skip
        if isinstance(o, cls):
            return name
    assert o == [Match("b", 2, 0.9), Match("a", 1, 0.5)], o  # nothing dropped
    return "matches"


STOPS = {"deadline": "deadline", "input": "input", "identity": "login",
         "reply lost": "lost"}  # fmt: skip


def wire(t: object, keys: object) -> tuple[bytes, list[list[bytes]]]:
    """The peer's reply stream and the commands it must receive, per op."""
    stream, want = b"", []
    for e, ok in zip(t.wire, t.answered):  # type: ignore[attr-defined]
        kind, p = e[0], e[1] if len(e) > 1 else None
        i = t.ids.get(p, 1)  # type: ignore[attr-defined]  # missing only if unanswered
        ext = EXTS[p].encode() if t.mode == "string" and p is not None else b""  # type: ignore[attr-defined]
        if kind == "hello":
            stream += HELLO
            want.append([b"HELLO"])
            continue
        if kind == "map":
            step = e[2]
            if step == "get":
                cmd, reply = [b"GET", keys.forward(ext)], b"_\r\n"
            elif step == "known":
                cmd, reply = [b"GET", keys.forward(ext)], bulk(encode_forward(i, ext))
            elif step == "elect":
                cmd, reply = [b"INCR", keys.election(ext)], b":1\r\n"
            elif step == "count":
                cmd, reply = [b"INCR", keys.counter], b":%d\r\n" % i
            elif step == "rev":
                cmd, reply = [b"SET", keys.reverse(i), encode_reverse(ext)], b"+OK\r\n"
            else:
                cmd, reply = (
                    [b"SET", keys.forward(ext), encode_forward(i, ext)],
                    b"+OK\r\n",
                )
        elif kind == "res":
            hit = HIT_EXTS[e[2]].encode()
            cmd, reply = [b"GET", keys.reverse(2 - e[2])], bulk(encode_reverse(hit))
        elif t.mode == "search":  # type: ignore[attr-defined]
            cmd = _vsearch_parts("docs", f32(vec(p)), HITS, 0, False, None)
            reply = SEARCH[t.kinds[p]]  # type: ignore[attr-defined]
        else:
            key = KEYS[p] if t.mode == "u64" else i  # type: ignore[attr-defined]
            cmd = [b"SKEG.VSET", b"docs", b"%d" % key, f32(vec(p)), b"PAYLOAD", b""]
            reply = REPLY[t.kinds[p]]  # type: ignore[attr-defined]
        want.append(cmd)
        stream += reply if ok else b""
    return stream, want


def replay(mode: str, kinds: tuple[str, ...], cap: int, ev: dict[str, int]) -> None:
    t = model_run(kinds, cap, mode=mode, exts=EXTS, **ev)
    check(t, cap)
    opened = OPENED_U64 if mode == "u64" else OPENED_STR
    stream, want = wire(t, STR_KEYS)
    p = Peer(stream)
    if ev.get("replies") is not None:
        p.theirs.shutdown(socket.SHUT_WR)
    view = LoginBefore(p, ev.get("login_before"))
    c = Collection(view, opened, polls=1, clock=Clock(ev.get("late_at")))  # type: ignore[arg-type]
    pulled = 0

    def items() -> Iterator[object]:
        nonlocal pulled
        for q, k in enumerate((*kinds, "end")):
            pulled += 1
            if q == ev.get("raise_at"):
                raise RuntimeError("source failed")
            if k == "end":
                return
            v = [1.0] if k == "invalid" else vec(q)
            if mode == "search":
                yield v
            elif mode == "string":
                yield EXTS[q], v
            else:
                yield (10 if k == "big" else KEYS[q]), v

    if mode == "search":
        b = c.search_many(items(), k=HITS, window=cap, deadline=0.5)
        got = [search_shape(o) for o in b.results]
    else:
        # cap 1 sets the byte bound at the exact size of a VSET of a
        # one-digit id: those fit exactly, key 10 is one byte over
        mb = vset_size(7) if cap == 1 and mode == "u64" else 4 * 1024 * 1024
        b = c.add_many(items(), window=cap, max_bytes=mb, deadline=0.5)
        got = [shape(o) for o in b.results]
    assert got == t.results, (mode, kinds, cap, ev, b)
    stop = None if b.stopped is None else STOPS[b.stopped.split(":")[0]]
    assert (stop, b.stopped_at) == (t.stopped, t.stopped_at), (mode, kinds, cap, ev, b)
    assert pulled == t.taken + t.at_end  # the call that raised or ended counts
    sent = [x[:1] if x[0] == b"HELLO" else x for x in p.sent()]
    assert sent == want, (mode, kinds, cap, ev)
    if mode != "search":
        for q, o in enumerate(b.results):
            if not isinstance(o, Refused) or o.stage != "input":
                key = KEYS[q] if mode == "u64" else t.ids.get(q)
                assert o.id == key, (mode, kinds, cap, ev, b)  # type: ignore[union-attr]


def events(t: object, n: int) -> Iterator[dict[str, int]]:
    """No event, each one, and each pair of different kinds; the deadline
    and stream cuts range over the checks and replies of the clean run."""
    one = (
        [("raise_at", i) for i in range(n + 1)]
        + [("login_before", i) for i in range(t.calls)]  # type: ignore[attr-defined]
        + [("late_at", i) for i in range(t.checks)]  # type: ignore[attr-defined]
        + [("replies", i) for i in range(sum(t.answered))]  # type: ignore[attr-defined]
    )
    yield {}
    for e in one:
        yield dict([e])
    for a, b in itertools.combinations(one, 2):
        if a[0] != b[0]:
            yield dict([a, b])


SPACES = {
    "u64": [(k, cap) for cap in (1, 2)
            for k in itertools.product(KINDS if cap == 1 else KINDS[:4], repeat=3)],
    "string": [(k, cap) for cap in (1, 2) for k in itertools.product(KINDS[:4], repeat=3)],
    "search": [(k, cap) for cap in (1, 2) for k in itertools.product(KINDS[:4], repeat=3)],
}  # fmt: skip
WANT = {
    "u64": {"written", "refused", "unknown", "invalid", "big", "notsent"},
    "string": {"written", "refused", "unknown", "invalid", "notsent"},
    "search": {"matches", "refused", "bad", "invalid", "notsent", "unresolved", "lost"},
}


@pytest.mark.parametrize("mode", ["u64", "string", "search"])
def test_every_model_trace_replays_against_the_code(mode: str) -> None:
    n = 0
    stops: set[str | None] = set()
    seen: set[str] = set()
    for kinds, cap in SPACES[mode]:
        clean = model_run(kinds, cap, mode=mode, exts=EXTS)
        for ev in events(clean, len(kinds)):
            replay(mode, kinds, cap, ev)
            t = model_run(kinds, cap, mode=mode, exts=EXTS, **ev)
            stops.add(t.stopped)
            seen.update(t.results)
            n += 1
    assert stops == {None, "deadline", "input", "login", "lost"}
    assert seen == WANT[mode], seen
    print(f"{mode}: {n} traces")


def test_the_model_checks_bite() -> None:
    t = model_run(("ok", "ok"), 2, replies=1)
    t.results[1] = "written"  # confirmed without its reply
    with pytest.raises(AssertionError):
        check(t, 2)
    t = model_run(("ok", "ok", "ok"), 1)
    t.sent.append(0)
    t.wire.append(("send", 0))  # sent twice
    with pytest.raises(AssertionError):
        check(t, 1)
    t = model_run(("ok",), 1, mode="string", exts=EXTS, late_at=3)  # before count
    assert t.results == ["unknown"]
    t.results[0] = "notsent"  # a partial mapping called not sent
    with pytest.raises(AssertionError):
        check(t, 1)
    t = model_run(("ok", "ok"), 2, mode="search", late_at=5)  # 2nd query's 1st GET
    assert t.results == ["matches", "unresolved"]
    t.results[1] = "notsent"  # an answered query called not sent
    with pytest.raises(AssertionError):
        check(t, 2)
    assert len(MAP_NEW) == 5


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
    c = str_coll(s, polls=1000, clock=Clock(late_at=4))  # take, GET, INCR, poll
    k = c._keys
    s.data[k.election(b"x")] = b"1"  # someone else won, never published
    b = c.add_many([("x", vec(0)), ("y", vec(1))], deadline=0.5)
    # its own election INCR went out: an effect, so not "not sent"
    assert b.results == [Unknown(b.results[0].reason, stage="mapping")]  # type: ignore[union-attr]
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


def test_a_lost_resolution_stops_and_later_answers_are_unresolved() -> None:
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
    assert isinstance(b.results[2], Unresolved)  # its VSEARCH was answered
    assert (len(b.results), b.stopped_at) == (3, 1)


def test_search_many_more_hits_than_k_is_that_querys_error() -> None:
    s = PipeServer()
    c = str_coll(s)
    s.hits = [(1, 0.5), (2, 0.4)]
    b = c.search_many([vec(0)], k=1)
    assert isinstance(b.results[0], ProtocolError)


def test_an_answered_window_cut_in_resolution_is_unresolved_not_unsent() -> None:
    # all three VSEARCH answered, q0 resolved, then q1's first GET is cut
    rev = [bulk(encode_reverse(e.encode())) for e in HIT_EXTS]
    p = Peer(SEARCH["ok"] * 3, *rev)
    p.theirs.shutdown(socket.SHUT_WR)
    c = Collection(p.client.bound(), OPENED_STR)  # type: ignore[arg-type]
    b = c.search_many([vec(0)] * 3, k=HITS, window=3)
    assert search_shape(b.results[0]) == "matches"
    assert isinstance(b.results[1], OutcomeUnknown)
    assert isinstance(b.results[2], Unresolved) and not isinstance(
        b.results[2], NotSent
    )
    assert b.stopped_at == 1 and b.stopped.startswith("reply lost")  # type: ignore[union-attr]
    assert [x[0] for x in p.sent()] == [b"SKEG.VSEARCH"] * 3 + [b"GET"] * 3


def test_queries_never_sent_stay_not_sent() -> None:
    p = Peer()
    c = Collection(p.client.bound(), OPENED_STR, clock=Clock(late_at=2))  # type: ignore[arg-type]
    b = c.search_many([vec(0)] * 2, k=HITS, window=2, deadline=0.5)
    assert all(isinstance(r, NotSent) for r in b.results)  # the check before send
    assert p.sent() == []


# ── the deadline inside the mapping ──────────────────────────────────


class SlowOps:
    """A view whose op number `n` (GET, INCR, SET) ends past the deadline."""

    def __init__(self, view: object, clock: list[float], n: int) -> None:
        self.view, self.clock, self.n, self.ops = view, clock, n, 0

    def __getattr__(self, name: str) -> object:
        fn = getattr(self.view, name)
        if name not in ("get", "incr", "set"):
            return fn

        def timed(*a: object) -> object:
            out = fn(*a)
            if self.ops == self.n:
                self.clock[0] = 1.0
            self.ops += 1
            return out

        return timed


def slow_add(n: int, *replies: bytes) -> tuple[Batch, Peer]:
    p = Peer(*replies)
    now = [0.0]
    view = SlowOps(p.client.bound(), now, n)
    c = Collection(view, OPENED_STR, polls=1, clock=lambda: now[0])  # type: ignore[arg-type]
    return c.add_many([("a", vec(0)), ("b", vec(1))], deadline=0.5), p


def test_a_get_ending_past_the_deadline_sends_no_write() -> None:
    b, p = slow_add(0, b"_\r\n")  # the forward GET ends late
    assert b.results == [Refused("not sent: deadline", stage="mapping")]
    assert b.stopped == "deadline" and b.stopped_at == 0
    assert [x[0] for x in p.sent()] == [b"GET"]  # no INCR


def test_a_deadline_after_the_election_keeps_its_effects() -> None:
    b, p = slow_add(1, b"_\r\n", b":1\r\n")  # the election INCR ends late
    assert b.results == [Unknown(b.results[0].reason, stage="mapping")]  # type: ignore[union-attr]
    assert "1 mapping writes" in b.results[0].reason  # type: ignore[union-attr]
    assert [x[0] for x in p.sent()] == [b"GET", b"INCR"]  # no counter INCR
    b, p = slow_add(2, b"_\r\n", b":1\r\n", b":7\r\n")  # the counter ends late
    assert b.results == [Unknown(b.results[0].reason, id=7, stage="mapping")]  # type: ignore[union-attr]
    assert [x[0] for x in p.sent()] == [b"GET", b"INCR", b"INCR"]  # no SET


def test_add_reports_the_counted_id_when_its_mapping_fails_later() -> None:
    p = Peer(b"_\r\n", b":1\r\n", b":7\r\n", b"-ERR shard unavailable\r\n")
    c = Collection(p.client.bound(), OPENED_STR, polls=1)  # type: ignore[arg-type]
    assert c.add("a", vec(0)) == Unknown("ERR shard unavailable", id=7, stage="mapping")


# ── the byte bound ───────────────────────────────────────────────────


class Spy:
    def __init__(self, view: object) -> None:
        self.view, self.bounds = view, []

    def __getattr__(self, name: str) -> object:
        return getattr(self.view, name)

    def pipeline(self, cmds: list[list[bytes]], **kw: object) -> list[object]:
        self.bounds.append((sum(map(len, map(RespClient._encode, cmds))), kw))
        return self.view.pipeline(cmds, **kw)  # type: ignore[no-any-return]


def test_an_item_over_max_bytes_is_refused_at_its_position() -> None:
    exact = vset_size(7)
    p = Peer(b"+OK\r\n" * 2)
    spy = Spy(p.client.bound())
    c = Collection(spy, OPENED_U64)  # type: ignore[arg-type]
    b = c.add_many([(7, vec(0)), (10, vec(1)), (0, vec(2))], max_bytes=exact)
    assert [shape(o) for o in b.results] == ["written", "big", "written"]
    assert b.stopped is None
    assert [x[2] for x in p.sent()] == [b"7", b"0"]  # exact fits, one over never sent
    assert all(n <= exact and kw["max_bytes"] == exact for n, kw in spy.bounds)
    bound = 3 * exact - 1  # two items a window, their sum below the bound
    p = Peer(b"+OK\r\n" * 2)
    spy = Spy(p.client.bound())
    c = Collection(spy, OPENED_U64)  # type: ignore[arg-type]
    c.add_many([(7, vec(0)), (0, vec(1))], max_bytes=bound)
    assert [(n, kw["max_bytes"]) for n, kw in spy.bounds] == [(2 * exact, bound)]


def test_a_bound_below_any_command_refuses_each_item_and_sends_nothing() -> None:
    p = Peer()
    c = Collection(p.client.bound(), OPENED_U64)  # type: ignore[arg-type]
    b = c.add_many([(7, vec(0)), (0, vec(1))], max_bytes=vset_size(7) - 1)
    assert [shape(o) for o in b.results] == ["big", "big"] and b.stopped is None
    g = c.get_many([7, 0], max_bytes=10)
    assert all(isinstance(r, ValueError) for r in g.results)
    assert p.sent() == []


def test_string_items_are_sized_for_the_largest_id_before_any_mapping() -> None:
    from skeg._collection_keys import ID_MAX

    largest = vset_size(ID_MAX)
    p = Peer()
    c = Collection(p.client.bound(), OPENED_STR, polls=1)  # type: ignore[arg-type]
    b = c.add_many([("a", vec(0))], max_bytes=largest - 1)
    assert [shape(o) for o in b.results] == ["big"]
    assert p.sent() == []  # no GET, no election
    p = Peer(b"_\r\n", b":1\r\n", b":1\r\n", b"+OK\r\n" * 3)
    c = Collection(p.client.bound(), OPENED_STR, polls=1)  # type: ignore[arg-type]
    assert c.add_many([("a", vec(0))], max_bytes=largest).results == [Written(id=1)]


def test_a_query_over_max_bytes_is_that_querys_error() -> None:
    size = len(
        RespClient._encode(_vsearch_parts("docs", f32(vec(0)), 1, 0, False, None))
    )
    c = Collection(Peer().client.bound(), OPENED_U64)  # type: ignore[arg-type]
    b = c.search_many([vec(0)], k=1, max_bytes=size - 1)
    assert isinstance(b.results[0], ValueError) and b.stopped is None
    p = Peer(b"*0\r\n")
    c = Collection(p.client.bound(), OPENED_U64)  # type: ignore[arg-type]
    assert c.search_many([vec(0)], k=1, max_bytes=size).results == [[]]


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


# ── metadata in add_many ─────────────────────────────────────────────


def u64_coll(
    *replies: bytes, payload_max: int | None = None
) -> tuple[Collection, Peer]:
    p = Peer(*replies)
    return Collection(p.client.bound(), OPENED_U64, payload_max=payload_max), p  # type: ignore[arg-type]


def test_a_batch_with_an_invalid_vector_in_the_middle_goes_on() -> None:
    c, p = u64_coll(
        b"+OK\r\n-ERR [INVALID] vector component 0 must be finite, got NaN\r\n+OK\r\n"
    )
    b = c.add_many([(1, vec(1)), (2, [math.nan] * 4), (3, vec(3))])
    assert [type(o).__name__ for o in b.results] == ["Written", "Refused", "Written"]
    assert [o.id for o in b.results] == [1, 2, 3] and b.stopped is None
    assert [x[2] for x in p.sent()] == [b"1", b"2", b"3"]


def test_add_many_takes_pairs_and_triples_alike() -> None:
    c, p = u64_coll(b"+OK\r\n" * 3)
    b = c.add_many([(1, vec(1)), (2, vec(2), {"lang": "en"}), (3, vec(3), None)])
    assert b.results == [Written(id=1), Written(id=2), Written(id=3)]
    sent = p.sent()
    assert sent[0][-2:] == sent[2][-2:] == [b"PAYLOAD", b""]
    assert sent[1][-2:] == [b"PAYLOAD", b"lang=en"]


@pytest.mark.parametrize(
    "bad", [(1, vec(1), {"f": "a b"}), (1, vec(1), {"f": 1.5}), (1, vec(1), {}, "x")]
)
def test_an_item_with_bad_metadata_is_refused_alone(bad: tuple) -> None:
    c, p = u64_coll(b"+OK\r\n")
    b = c.add_many([bad, (2, vec(2))])
    assert isinstance(b.results[0], Refused) and b.results[0].stage == "input"
    assert b.results[1] == Written(id=2)
    assert [x[2] for x in p.sent()] == [b"2"]


def test_the_announced_payload_limit_is_checked_before_sending() -> None:
    c, p = u64_coll(b"+OK\r\n", payload_max=9)
    with pytest.raises(ValueError, match="payload_max_bytes 9"):
        c.add(1, vec(1), metadata={"lang": "english"})  # 12 bytes
    assert p.sent() == []
    b = c.add_many([(1, vec(1), {"lang": "english"}), (2, vec(2), {"l": "en"})])
    assert (
        isinstance(b.results[0], Refused) and "payload_max_bytes" in b.results[0].reason
    )
    assert b.results[1] == Written(id=2)


def test_a_window_holds_no_more_bytes_than_max_bytes_with_payloads() -> None:
    # Without payloads three items fit; with these payloads only one does at
    # a time, and every item still goes out, in order.
    size = vset_size(1)
    c, p = u64_coll(b"+OK\r\n" * 3)
    meta = {"f": "x" * 40}
    b = c.add_many(((i, vec(i), meta) for i in (1, 2, 3)), window=3, max_bytes=size * 3)
    assert b.results == [Written(id=1), Written(id=2), Written(id=3)]
    assert [x[2] for x in p.sent()] == [b"1", b"2", b"3"]
