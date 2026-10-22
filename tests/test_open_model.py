"""The open model: same-name rebuild is unsafe while an old opener lives."""

from __future__ import annotations

from open_model import (
    Opener,
    Trace,
    World,
    _open_step,
    consistent,
    descriptor_hazard,
    drop,
    explore,
)

POLLS = 1


def run_choices(choices: list[str], openers: int) -> Trace:
    w, os = World(), [Opener() for _ in range(openers)]
    for c in choices:
        if c == "drop":
            w = drop(w)
            continue
        i = int(c[1 : c.index(":")])
        assert os[i].step == c[c.index(":") + 1 :], (c, os[i])
        w, os[i] = _open_step(w, os[i], POLLS)
    return Trace(choices, [o.outcome for o in os], w)


def test_without_a_drop_every_open_is_consistent() -> None:
    # Two openers; three run past a minute and add no new step kind.
    traces = list(explore(2, polls=POLLS, drops=0))
    assert len(traces) > 50
    assert all(consistent(t) for t in traces)


def test_the_paused_old_opener_overwrites_the_descriptor_after_a_rebuild() -> None:
    # o0 creates inc 1 and reads INFO, then pauses before SET descriptor.
    # The index is dropped (with E-CLEAN) and o1 opens afresh: inc 2.
    # o0 resumes and its unconditional SET names the dead incarnation.
    t = run_choices(
        ["o0:desc", "o0:init", "o0:unmanaged", "o0:elect", "o0:create", "o0:info",
         "drop",
         "o1:desc", "o1:init", "o1:unmanaged", "o1:elect", "o1:create", "o1:info",
         "o1:set",
         "o0:set"],
        2,
    )  # fmt: skip
    assert t.outcomes == [("ok", 1), ("ok", 2)]
    assert (t.world.index, t.world.descriptor) == (2, 1)
    assert not consistent(t) and descriptor_hazard(t)


def test_the_exploration_finds_that_trace_itself() -> None:
    traces = list(explore(2, polls=POLLS, drops=1))
    hazards = [t for t in traces if descriptor_hazard(t)]
    assert hazards
    # every hazard has a SET descriptor after the drop by an opener that
    # captured its incarnation before it
    for t in hazards:
        d = t.choices.index("drop")
        assert any(c.endswith(":set") for c in t.choices[d:])
    assert not any(descriptor_hazard(t) for t in explore(2, polls=POLLS, drops=0))


def test_a_later_opener_refuses_the_stale_descriptor_but_cannot_heal_it() -> None:
    t = run_choices(
        ["o0:desc", "o0:init", "o0:unmanaged", "o0:elect", "o0:create", "o0:info",
         "drop",
         "o1:desc", "o1:init", "o1:unmanaged", "o1:elect", "o1:create", "o1:info",
         "o1:set", "o0:set"],
        2,
    )  # fmt: skip
    w, o = t.world, Opener()
    while o.step != "done":
        w, o = _open_step(w, o, POLLS)
    assert o.outcome == ("stale", 0)
    assert w == t.world  # it writes nothing: no repair without fencing
