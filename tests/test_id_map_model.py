"""Every trace of the abstract model, replayed against `skeg._id_map`.

The model checks its properties on each state it reaches. The replay
drives the real machines through the same interleaving and the same
faults, and requires the same outcomes and the same final store.
"""

from __future__ import annotations

import pytest

from id_map_model import Store as ModelStore
from id_map_model import Trace, explore
from skeg._collection_keys import Keys, decode_forward, decode_reverse
from skeg._id_map import Get, Incr, assign
from skeg.errors import MappingIncomplete, OutcomeUnknown, ServerError

K = Keys("docs", "inc-1")
POLLS = 1

# (writers' exts, faults at most). Three writers explode with faults
# (443k traces at one fault), so they run fault-free.
CASES = {
    "same ext, 2 writers": (["x", "x"], 2),
    "two exts": (["x", "y"], 2),
    "same ext, 3 writers": (["x", "x", "x"], 0),
}


def replay(exts: list[str], trace: Trace) -> tuple[list[object], dict[bytes, bytes]]:
    data: dict[bytes, bytes] = {}
    machines = [assign(K, e.encode(), polls=POLLS) for e in exts]
    pending = [next(m) for m in machines]
    outcomes: list[object] = [None] * len(exts)
    for i, fault in trace.choices:
        op = pending[i]
        try:
            if fault == "before":
                raise ServerError("ERR refused")
            if isinstance(op, Get):
                reply = data.get(op.key)
            elif isinstance(op, Incr):
                reply = int(data.get(op.key, b"0")) + 1
                data[op.key] = str(reply).encode()
            else:
                data[op.key] = op.value
                reply = None
            if fault == "after":
                raise OutcomeUnknown("reply lost")
            pending[i] = machines[i].send(reply)
        except StopIteration as e:
            outcomes[i] = ("ok", e.value)
        except MappingIncomplete:
            outcomes[i] = ("incomplete", 0)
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
    exts, faults = CASES[name]
    n = 0
    for trace in explore(exts, polls=POLLS, max_faults=faults):
        outcomes, data = replay(exts, trace)
        assert outcomes == trace.outcomes, trace.choices
        assert real_store(data) == model_store(trace.store), trace.choices
        if not any(f for _, f in trace.choices):
            # without faults every ext ends mapped, whoever polled out
            assert {e for e, _ in trace.store.forward} == set(exts)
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
