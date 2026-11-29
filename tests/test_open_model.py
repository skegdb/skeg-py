"""The open model: properties on every trace, every trace replayed against
`skeg._open`, and two reproduced limits of a same-name rebuild.

The limits are kept as counterexamples, not counted as properties met:
they hold until the engine offers fencing or generations (E-GEN).
"""

from __future__ import annotations

import pytest

from collection_fake import FakeServer, cfg, info_for
from open_model import Trace, descriptor_hazard, explore
from skeg._collection_keys import NameKeys
from skeg._descriptor import Descriptor, decode, encode
from skeg._open import open_collection
from skeg.errors import (
    ConfigMismatch,
    IncompleteCollection,
    OutcomeUnknown,
    ServerError,
    StaleDescriptor,
    UnmanagedIndex,
)

POLLS = 1
K = NameKeys("docs")

# name: (requested configs, faults at most, drops, late effects)
CASES = {
    "same config": ([1, 1], 2, 0, False),
    "different configs": ([1, 2], 1, 0, False),
}
LIMITS = {
    "rebuild": ([1, 1], 0, 1, False),
    "late effect": ([1, 1], 0, 1, True),
}


def replay(cfgs: list[int], t: Trace) -> tuple[list[object], FakeServer]:
    s = FakeServer()
    ms = [open_collection("docs", cfg(dim=4 * c), "string", polls=POLLS) for c in cfgs]
    pending = [next(m) for m in ms]
    out: list[object] = [None] * len(cfgs)
    late: list[tuple[bytes, bytes]] = []
    for who, mode in t.choices:
        if who == "drop":
            s.drop("docs")
            s.data.pop(K.init, None)
            s.data.pop(K.descriptor, None)
            continue
        if who == "apply":
            key, value = late.pop(0)
            s.data[key] = value
            continue
        i = int(who)  # type: ignore[call-overload]
        op = pending[i]
        if mode == "deliver":
            late.append((op.key, op.value))  # type: ignore[attr-defined]
            out[i] = ("closed", 0)
            continue
        exc: Exception | None = None
        reply: object = None
        if mode == "before":
            exc = ServerError("ERR refused")
        else:
            try:
                reply = op.do(s)
            except Exception as e:  # noqa: BLE001 - the server's own refusal
                exc = e
            if mode == "after":
                exc = OutcomeUnknown("reply lost")
        try:
            pending[i] = ms[i].throw(exc) if exc else ms[i].send(reply)
        except StopIteration as e:
            out[i] = ("ok", int(e.value.descriptor.incarnation[3:]))
        except ConfigMismatch:
            out[i] = ("mismatch", 0)
        except StaleDescriptor:
            out[i] = ("stale", 0)
        except IncompleteCollection:
            out[i] = ("incomplete", 0)
        except UnmanagedIndex:
            out[i] = ("unmanaged", 0)
        except (ServerError, OutcomeUnknown):
            out[i] = ("error", 0)
    return out, s


def same_state(t: Trace, s: FakeServer) -> None:
    w = t.world
    info = s.indexes.get("docs")
    got = None if info is None else (int(info.incarnation[3:]), info.dim // 4)
    assert got == w.index
    assert int(s.data.get(K.init, b"0")) == w.init
    raw = s.data.get(K.descriptor)
    d = None if raw is None else decode(raw)
    assert (None if d is None else (int(d.incarnation[3:]), d.dim // 4)) == w.descriptor


def properties(cfgs: list[int], t: Trace) -> None:
    w = t.world
    for c, o in zip(cfgs, t.outcomes):
        if o and o[0] == "ok":
            # it holds the live, published incarnation of its own config
            assert w.index == (o[1], c) and w.descriptor == w.index
    assert w.next_inc <= 2  # one initialiser created, at most once
    assert not descriptor_hazard(t)


@pytest.mark.parametrize("name", CASES)
def test_every_trace_holds_the_properties_and_replays(name: str) -> None:
    cfgs, faults, drops, late = CASES[name]
    n = 0
    for t in explore(cfgs, polls=POLLS, faults=faults, drops=drops, late=late):
        properties(cfgs, t)
        out, s = replay(cfgs, t)
        assert out == t.outcomes, t.choices
        same_state(t, s)
        n += 1
    assert n > 100, n


def test_without_faults_and_one_config_nobody_errs() -> None:
    for t in explore([1, 1], polls=POLLS, faults=0):
        assert all(o and o[0] in ("ok", "incomplete") for o in t.outcomes)
        assert any(o and o[0] == "ok" for o in t.outcomes)


def test_with_two_configs_the_loser_is_a_mismatch_or_waits_out() -> None:
    for t in explore([1, 2], polls=POLLS, faults=0):
        kinds = sorted(o[0] for o in t.outcomes if o)
        assert kinds in (["mismatch", "ok"], ["incomplete", "ok"]), t.choices


# ── reproduced limits (not properties) ───────────────────────────────


# Every trace of the limits is enumerated; "late effect" takes over the
# global 30 s on a slow runner.
@pytest.mark.timeout(180)
@pytest.mark.parametrize("name", LIMITS)
def test_limits_replay_too(name: str) -> None:
    cfgs, faults, drops, late = LIMITS[name]
    n = 0
    for t in explore(cfgs, polls=POLLS, faults=faults, drops=drops, late=late):
        out, s = replay(cfgs, t)
        assert out == t.outcomes, t.choices
        same_state(t, s)
        n += 1
    assert n > 100, n


def test_limit_a_paused_opener_overwrites_the_descriptor_after_a_rebuild() -> None:
    # o0 reads INFO after creating, the index is dropped, o1 opens afresh,
    # then o0's SET lands.
    want = [(0, None)] * 7 + [("drop", None)] + [(1, None)] * 8 + [(0, None)]
    t = next(
        t for t in explore([1, 1], polls=POLLS, faults=0, drops=1) if t.choices == want
    )
    assert descriptor_hazard(t)
    assert t.outcomes == [("ok", 1), ("ok", 2)]
    assert (t.world.index, t.world.descriptor) == ((2, 1), (1, 1))
    out, s = replay([1, 1], t)
    assert out == t.outcomes
    same_state(t, s)


def test_limit_a_closed_connection_still_lands_its_admitted_set() -> None:
    # o0 delivers its SET and its connection closes before the DROP; the
    # server applies it after o1 opened incarnation 2.
    t = next(
        t
        for t in explore([1, 1], polls=POLLS, faults=0, drops=1, late=True)
        if descriptor_hazard(t)
        and t.outcomes[0] == ("closed", 0)
        and t.choices.index((0, "deliver")) < t.choices.index(("drop", None))
    )
    assert t.choices.index(("drop", None)) < t.choices.index(("apply", None))
    assert t.outcomes[1] == ("ok", 2)
    assert (t.world.index, t.world.descriptor) == ((2, 1), (1, 1))
    out, s = replay([1, 1], t)
    assert out == t.outcomes
    same_state(t, s)


def test_a_later_opener_refuses_the_stale_descriptor_and_writes_nothing() -> None:
    s = FakeServer()
    s.indexes["docs"] = info_for("docs", 4, "inc2")
    stale = Descriptor("docs", "docs", "inc1", 4, "tq2", "disk", "durable", 64,
                       "cosine", "string", "m")  # fmt: skip
    s.data[K.descriptor] = encode(stale)
    s.data[K.init] = b"1"
    before = dict(s.data)
    m = open_collection("docs", cfg(), "string", polls=POLLS)
    op = next(m)
    with pytest.raises(StaleDescriptor):
        while True:
            op = m.send(op.do(s))
    assert s.data == before
