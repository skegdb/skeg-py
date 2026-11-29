"""Every trace of the abstract model, replayed against `skeg._id_map`.

The model checks its properties on each state it reaches. The replay
drives the real machines through the same interleaving and the same
faults, and requires the same outcomes and the same final store.
"""

from __future__ import annotations

import pytest

from id_map_model import Store as ModelStore
from id_map_model import Trace, explore
from skeg._collection_keys import (
    ID_MAX,
    Keys,
    decode_forward,
    decode_reverse,
    encode_forward,
    encode_reverse,
)
from skeg._id_map import Get, Incr, assign
from skeg.errors import (
    IdSpaceExhausted,
    MappingIncomplete,
    OutcomeUnknown,
    ServerError,
)

K = Keys("docs", "inc-1")
POLLS = 1

# The counter one short of the end, with "p" published as id 1 before.
NEAR_END = ModelStore(
    election=(("p", 1),), counter=ID_MAX - 1, forward=(("p", 1),), reverse=((1, "p"),)
)

# name: (writers' exts, faults at most, start). Three writers explode with
# faults (443k traces at one fault), so they run fault-free.
CASES = {
    "same ext, 2 writers": (["x", "x"], 2, ModelStore()),
    "two exts": (["x", "y"], 2, ModelStore()),
    "same ext, 3 writers": (["x", "x", "x"], 0, ModelStore()),
    "near the end, two exts": (["x", "y"], 2, NEAR_END),
    "near the end, a published ext reads": (["x", "y", "p"], 1, NEAR_END),
}


def seed(s: ModelStore) -> dict[bytes, bytes]:
    data = {K.election(e.encode()): str(n).encode() for e, n in s.election}
    if s.counter:
        data[K.counter] = str(s.counter).encode()
    data.update(
        {K.forward(e.encode()): encode_forward(i, e.encode()) for e, i in s.forward}
    )
    data.update({K.reverse(i): encode_reverse(e.encode()) for i, e in s.reverse})
    return data


def replay(
    exts: list[str], trace: Trace, start: ModelStore
) -> tuple[list[object], dict[bytes, bytes]]:
    data = seed(start)
    machines = [assign(K, e.encode(), polls=POLLS) for e in exts]
    pending = [next(m) for m in machines]
    outcomes: list[object] = [None] * len(exts)
    for i, fault in trace.choices:
        op = pending[i]
        exc: Exception | None = None
        reply: object = None
        if fault == "before":
            exc = ServerError("ERR refused")
        elif isinstance(op, Get):
            reply = data.get(op.key)
        elif isinstance(op, Incr):
            reply = int(data.get(op.key, b"0")) + 1
            if reply > ID_MAX:  # the server's i64 INCR: refused, not applied
                exc = ServerError(
                    "ERR [INTEGER_OVERFLOW] increment or decrement would overflow"
                )
            else:
                data[op.key] = str(reply).encode()
        else:
            data[op.key] = op.value
        if fault == "after":
            exc = OutcomeUnknown("reply lost")
        try:
            m = machines[i]
            pending[i] = m.throw(exc) if exc is not None else m.send(reply)
        except StopIteration as e:
            outcomes[i] = ("ok", e.value)
        except MappingIncomplete:
            outcomes[i] = ("incomplete", 0)
        except IdSpaceExhausted:
            outcomes[i] = ("exhausted", 0)
        except (ServerError, OutcomeUnknown):
            outcomes[i] = ("error", 0)
    return outcomes, data


def model_store(s: ModelStore) -> dict[bytes, object]:
    out: dict[bytes, object] = {K.election(e.encode()): n for e, n in s.election}
    if s.counter:
        out[K.counter] = s.counter
    out.update({K.forward(e.encode()): (i, e.encode()) for e, i in s.forward})
    out.update({K.reverse(i): e.encode() for i, e in s.reverse})
    return out


def real_store(data: dict[bytes, bytes]) -> dict[bytes, object]:
    out: dict[bytes, object] = {}
    for key, raw in data.items():
        if key == K.counter or b"/e/" in key:
            out[key] = int(raw)
        elif b"/f/" in key:
            ext = raw[10:]
            out[key] = (decode_forward(raw, ext), ext)
        else:
            out[key] = decode_reverse(raw)
    return out


@pytest.mark.parametrize("name", CASES)
def test_every_model_trace_replays_the_same(name: str) -> None:
    exts, faults, start = CASES[name]
    n = 0
    for trace in explore(exts, polls=POLLS, max_faults=faults, start=start):
        outcomes, data = replay(exts, trace, start)
        assert outcomes == trace.outcomes, trace.choices
        assert real_store(data) == model_store(trace.store), trace.choices
        if not any(f for _, f in trace.choices) and start == ModelStore():
            # without faults every ext ends mapped, whoever polled out
            assert {e for e, _ in trace.store.forward} == set(exts)
        if start == NEAR_END:
            # the published mapping stays, and only one id is left to give
            assert ("p", 1) in trace.store.forward
            assert {i for _, i in trace.store.forward} <= {1, ID_MAX}
            for e, o in zip(exts, trace.outcomes):
                if e == "p":
                    assert o == ("ok", 1)
        n += 1
    assert n > 100, n  # the exploration ran


def test_the_model_reaches_every_outcome() -> None:
    seen = {
        o[0]
        for t in explore(["x", "x"], polls=POLLS, max_faults=1)
        for o in t.outcomes
        if o
    }
    assert seen == {"ok", "incomplete", "error"}


def test_near_the_end_one_ext_gets_the_last_id_and_the_other_is_exhausted() -> None:
    outcomes = {
        tuple(t.outcomes)
        for t in explore(["x", "y"], polls=POLLS, max_faults=0, start=NEAR_END)
    }
    assert outcomes == {
        (("ok", ID_MAX), ("exhausted", 0)),
        (("exhausted", 0), ("ok", ID_MAX)),
    }


def test_a_lost_reply_on_the_last_increment_does_not_restart_the_counter() -> None:
    # x's counter INCR takes the last id and its reply is lost; y's INCR is
    # then refused by the server. The counter stays at the last id.
    lost = [
        t
        for t in explore(["x", "y"], polls=POLLS, max_faults=1, start=NEAR_END)
        if t.outcomes == [("error", 0), ("exhausted", 0)]
        and t.store.counter == ID_MAX
        and t.store.forward == NEAR_END.forward  # x stopped at the counter
    ]
    assert lost
    for t in lost:
        outcomes, data = replay(["x", "y"], t, NEAR_END)
        assert outcomes == t.outcomes
        assert int(data[K.counter]) == ID_MAX  # burned, never passed
        assert K.forward(b"x") not in data and K.forward(b"y") not in data
