"""The string-id mapper, offline: a store with faults, writers stepped by hand."""

from __future__ import annotations

import pytest

from skeg._collection_keys import ID_MAX, Keys, encode_forward, encode_reverse
from skeg._id_map import Get, Incr, Set, assign, lookup, resolve, run
from skeg.errors import (
    IdSpaceExhausted,
    MappingCorrupt,
    MappingIncomplete,
    OutcomeUnknown,
    ServerError,
)

K = Keys("docs", "inc-1")


class Store:
    """get/set/incr on a dict. `faults[i]` fails the i-th write: "before"
    refuses it, "after" applies it and loses the reply."""

    def __init__(self, faults: dict[int, str] | None = None) -> None:
        self.data: dict[bytes, bytes] = {}
        self.ops: list[tuple[str, bytes]] = []
        self.faults = faults or {}
        self._writes = 0

    def _write(self, op: str, key: bytes, apply) -> object:  # type: ignore[no-untyped-def]
        self.ops.append((op, key))
        fault = self.faults.get(self._writes)
        self._writes += 1
        if fault == "before":
            raise ServerError("ERR refused")
        out = apply()
        if fault == "after":
            raise OutcomeUnknown("reply lost")
        return out

    def get(self, key: bytes) -> bytes | None:
        self.ops.append(("get", key))
        return self.data.get(key)

    def set(self, key: bytes, value: bytes) -> None:
        self._write("set", key, lambda: self.data.__setitem__(key, value))

    def incr(self, key: bytes) -> int:
        def apply() -> int:
            n = int(self.data.get(key, b"0")) + 1
            if n > ID_MAX:  # the server's INCR is i64, and refuses
                raise ServerError(
                    "ERR [INTEGER_OVERFLOW] increment or decrement would overflow"
                )
            self.data[key] = str(n).encode()
            return n

        return self._write("incr", key, apply)  # type: ignore[return-value]


def drive(machine, replies):  # type: ignore[no-untyped-def]
    """Step a machine by hand: the ops it asks for, then its result."""
    ops = [next(machine)]
    try:
        for r in replies:
            ops.append(machine.send(r))
    except StopIteration as e:
        return ops, e.value
    return ops, None


# ── one writer ───────────────────────────────────────────────────────


def test_a_new_id_is_elected_counted_then_written_reverse_first() -> None:
    s = Store()
    assert run(assign(K, b"a", polls=3), s) == 1
    assert s.ops == [
        ("get", K.forward(b"a")),
        ("incr", K.election(b"a")),
        ("incr", K.counter),
        ("set", K.reverse(1)),
        ("set", K.forward(b"a")),
    ]
    assert run(assign(K, b"b", polls=3), s) == 2


def test_a_known_id_is_one_read_and_no_write() -> None:
    s = Store()
    run(assign(K, b"a", polls=3), s)
    s.ops.clear()
    assert run(assign(K, b"a", polls=3), s) == 1
    assert s.ops == [("get", K.forward(b"a"))]


def test_lookup_and_resolve() -> None:
    s = Store()
    assert run(lookup(K, b"a"), s) is None
    run(assign(K, b"a", polls=3), s)
    assert run(lookup(K, b"a"), s) == 1
    assert run(resolve(K, 1), s) == b"a"


def test_a_returned_id_without_its_reverse_is_corrupt() -> None:
    with pytest.raises(MappingCorrupt, match="no reverse"):
        run(resolve(K, 9), Store())


def test_a_reverse_record_for_the_wrong_id_slot_is_still_its_content() -> None:
    s = Store()
    s.data[K.reverse(3)] = encode_reverse(b"x")
    assert run(resolve(K, 3), s) == b"x"


def test_a_forward_record_naming_another_ext_is_corrupt() -> None:
    s = Store()
    s.data[K.forward(b"a")] = encode_forward(1, b"b")
    with pytest.raises(MappingCorrupt, match="another"):
        run(assign(K, b"a", polls=3), s)
    with pytest.raises(MappingCorrupt):
        run(lookup(K, b"a"), s)


# ── replies outside the domain ───────────────────────────────────────


@pytest.mark.parametrize("n", [0, -3])
def test_an_election_reply_below_one_is_corrupt(n: int) -> None:
    m = assign(K, b"a", polls=3)
    ops, _ = drive(m, [None])
    assert isinstance(ops[-1], Incr)
    with pytest.raises(MappingCorrupt, match="election"):
        m.send(n)


@pytest.mark.parametrize("n", [0, -1])
def test_a_counter_reply_below_one_is_corrupt(n: int) -> None:
    m = assign(K, b"a", polls=3)
    drive(m, [None, 1])
    with pytest.raises(MappingCorrupt, match="counter"):
        m.send(n)


def test_a_counter_past_the_domain_is_exhausted_never_wrapped() -> None:
    m = assign(K, b"a", polls=3)
    ops, _ = drive(m, [None, 1])
    with pytest.raises(IdSpaceExhausted):
        m.send(ID_MAX + 1)
    m = assign(K, b"a", polls=3)
    ops, _ = drive(m, [None, 1, ID_MAX])
    assert isinstance(ops[-1], Set) and ops[-1].key == K.reverse(ID_MAX)


@pytest.mark.parametrize("reply", [True, "1", 1.0, None])
def test_a_non_integer_reply_is_corrupt(reply: object) -> None:
    m = assign(K, b"a", polls=3)
    drive(m, [None])
    with pytest.raises(MappingCorrupt):
        m.send(reply)


# ── two writers, stepped ─────────────────────────────────────────────


def test_the_loser_waits_for_the_winner_and_writes_nothing() -> None:
    s = Store()
    a, b = assign(K, b"x", polls=3), assign(K, b"x", polls=3)
    ra = s.get(next(a).key)  # both miss the forward record
    rb = s.get(next(b).key)
    op = a.send(ra)
    ra = s.incr(op.key)  # a wins
    op_b = b.send(rb)
    assert isinstance(op_b, Incr)
    nb = s.incr(op_b.key)  # b loses
    poll = b.send(nb)
    assert isinstance(poll, Get) and poll.key == K.forward(b"x")
    nothing = s.get(poll.key)
    poll = b.send(nothing)
    assert poll.wait  # every poll after the first waits
    # a finishes
    op = a.send(ra)
    while True:
        try:
            r = s.incr(op.key) if isinstance(op, Incr) else s.set(op.key, op.value)
            op = a.send(r)
        except StopIteration as e:
            assert e.value == 1
            break
    with pytest.raises(StopIteration) as done:
        b.send(s.get(poll.key))
    assert done.value.value == 1
    b_writes = [o for o in s.ops if o[0] != "get"]
    assert b_writes.count(("incr", K.election(b"x"))) == 2  # b only voted


def test_a_loser_whose_winner_never_finishes_is_incomplete() -> None:
    s = Store()
    s.data[K.election(b"x")] = b"1"  # someone won, then died
    with pytest.raises(MappingIncomplete, match="x"):
        run(assign(K, b"x", polls=4), s, sleep=lambda _: None)
    # the first read, one at once after the election, then `polls` waiting
    assert [o for o in s.ops if o[0] == "get"] == [("get", K.forward(b"x"))] * 6
    assert s.data[K.election(b"x")] == b"2"
    assert K.counter not in s.data and K.forward(b"x") not in s.data


def test_the_runner_sleeps_before_each_waiting_poll() -> None:
    s = Store()
    s.data[K.election(b"x")] = b"1"
    slept: list[float] = []
    with pytest.raises(MappingIncomplete):
        run(assign(K, b"x", polls=3), s, interval=0.25, sleep=slept.append)
    assert slept == [0.25] * 3


# ── a fault after each write ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("at", "mode"),
    [
        (0, "after"),
        (1, "before"),
        (1, "after"),
        (2, "before"),
        (2, "after"),
        (3, "before"),
    ],
)
def test_a_failed_write_leaves_an_incomplete_id_that_nobody_adopts(
    at: int, mode: str
) -> None:
    # Writes: 0 election, 1 counter, 2 reverse, 3 forward.
    s = Store({at: mode})
    with pytest.raises((ServerError, OutcomeUnknown)):
        run(assign(K, b"x", polls=2), s)
    s.faults = {}
    with pytest.raises(MappingIncomplete):
        run(assign(K, b"x", polls=2), s, sleep=lambda _: None)
    assert K.forward(b"x") not in s.data


def test_a_refused_election_leaves_nothing_taken() -> None:
    s = Store({0: "before"})
    with pytest.raises(ServerError):
        run(assign(K, b"x", polls=2), s)
    s.faults = {}
    assert run(assign(K, b"x", polls=2), s) == 1


def test_a_lost_forward_reply_still_resolves_for_the_next_caller() -> None:
    s = Store({3: "after"})  # fwd written, its reply lost
    with pytest.raises(OutcomeUnknown):
        run(assign(K, b"x", polls=2), s)
    s.faults = {}
    assert run(assign(K, b"x", polls=2), s) == 1


def test_an_id_burned_by_a_failure_is_never_handed_out_again() -> None:
    s = Store({2: "before"})  # counter taken, reverse refused
    with pytest.raises(ServerError):
        run(assign(K, b"x", polls=2), s)
    s.faults = {}
    assert run(assign(K, b"y", polls=2), s) == 2


def test_a_lost_election_reply_never_makes_the_retry_a_winner() -> None:
    s = Store({0: "after"})  # election applied (1), reply lost
    with pytest.raises(OutcomeUnknown):
        run(assign(K, b"x", polls=2), s)
    s.faults = {}
    with pytest.raises(MappingIncomplete):
        run(assign(K, b"x", polls=2), s, sleep=lambda _: None)
    assert K.counter not in s.data


# ── live: the election is the server's INCR ──────────────────────────


@pytest.fixture
def clients(resp_server: dict):  # type: ignore[no-untyped-def]
    from skeg.resp import RespClient

    opened: list[RespClient] = []

    def make(n: int) -> list[RespClient]:
        for _ in range(n):
            c = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
            c.hello(3)
            opened.append(c)
        return opened[-n:]

    yield make
    for c in opened:
        c.close()


def race(cs, exts: list[bytes], keys: Keys) -> list[object]:  # type: ignore[no-untyped-def]
    import threading

    out: list[object] = [None] * len(cs)
    barrier = threading.Barrier(len(cs))

    def go(i: int) -> None:
        barrier.wait()
        try:
            out[i] = run(assign(keys, exts[i], polls=200), cs[i], interval=0.01)
        except Exception as e:  # noqa: BLE001 - reported below
            out[i] = e

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(cs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def test_live_one_ext_many_clients_one_id(clients) -> None:  # type: ignore[no-untyped-def]
    import uuid

    cs = clients(8)
    keys = Keys("py04_live", uuid.uuid4().hex)
    out = race(cs, [b"x"] * 8, keys)
    assert out == [1] * 8
    assert cs[0].get(keys.election(b"x")) == b"8"  # every client voted
    assert cs[0].get(keys.counter) == b"1"  # one id spent
    assert run(resolve(keys, 1), cs[0]) == b"x"
    cs[0].delete(keys.election(b"x"), keys.counter, keys.forward(b"x"), keys.reverse(1))


def test_live_distinct_exts_get_distinct_ids(clients) -> None:  # type: ignore[no-untyped-def]
    import uuid

    cs = clients(8)
    keys = Keys("py04_live", uuid.uuid4().hex)
    exts = [b"e%d" % i for i in range(8)]
    out = race(cs, exts, keys)
    assert sorted(out) == list(range(1, 9))  # type: ignore[type-var]
    for e, i in zip(exts, out):
        assert run(lookup(keys, e), cs[0]) == i
        assert run(resolve(keys, i), cs[0]) == e  # type: ignore[arg-type]
    cs[0].delete(
        keys.counter,
        *[
            k
            for e, i in zip(exts, out)
            for k in (keys.election(e), keys.forward(e), keys.reverse(i))
        ],  # type: ignore[arg-type]
    )


def test_live_the_server_counter_stops_at_the_mapper_limit(clients) -> None:  # type: ignore[no-untyped-def]
    # The server's INCR is i64: at 2**63-1 it refuses and keeps the value.
    # The mapper's limit is the same number, so the counter never passes it.
    import uuid

    (c,) = clients(1)
    keys = Keys("py04_live", uuid.uuid4().hex)
    c.set(keys.counter, str(ID_MAX - 1).encode())
    assert run(assign(keys, b"x", polls=1), c) == ID_MAX
    with pytest.raises(IdSpaceExhausted):
        run(assign(keys, b"y", polls=1), c)
    assert c.get(keys.counter) == str(ID_MAX).encode()
    assert c.get(keys.forward(b"y")) is None
    assert run(lookup(keys, b"x"), c) == ID_MAX  # still reads
    with pytest.raises(ServerError, match="would overflow"):
        c.incr(keys.counter)
    c.delete(
        keys.counter, keys.election(b"x"), keys.election(b"y"),
        keys.forward(b"x"), keys.reverse(ID_MAX),
    )  # fmt: skip


def test_an_overflow_refusal_on_the_counter_is_exhausted() -> None:
    s = Store()
    s.data[K.counter] = str(ID_MAX).encode()
    with pytest.raises(IdSpaceExhausted):
        run(assign(K, b"x", polls=1), s)
    assert s.data[K.counter] == str(ID_MAX).encode()
    assert K.reverse(ID_MAX + 1) not in s.data and K.forward(b"x") not in s.data


def test_an_uncoded_overflow_line_is_not_read_as_exhaustion() -> None:
    # An older server's line, without the code: the reason is not read.
    class Old(Store):
        def incr(self, key: bytes) -> int:
            if key == K.counter:
                raise ServerError("ERR increment or decrement would overflow")
            return super().incr(key)

    s = Old()
    with pytest.raises(ServerError) as e:
        run(assign(K, b"x", polls=1), s)
    assert not isinstance(e.value, IdSpaceExhausted)


def test_an_overflow_refusal_elsewhere_stays_a_server_error() -> None:
    s = Store()
    s.data[K.election(b"x")] = str(ID_MAX).encode()
    with pytest.raises(ServerError, match="would overflow"):
        run(assign(K, b"x", polls=1), s)
