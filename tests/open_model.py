"""An abstract model of opening a collection, explored exhaustively.

Written from the open table (the Collection contract, §2, and
`skeg._open`); it imports nothing from skeg. One step is one server
command. Descriptor and init are per name.

Besides the openers, two actors can move:
- **the operator** may DROP the index. This is modelled with E-CLEAN: the
  index, init and descriptor all go, the most favourable case for a
  same-name rebuild;
- **the server** may apply, late, a SET descriptor that an opener
  delivered just before its connection closed ("deliver").

A write can fail: refused before the effect, or applied with the reply
lost.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

WRITES = {"elect", "create", "set"}


@dataclass(frozen=True)
class World:
    index: tuple[int, int] | None = None  # (incarnation, config)
    next_inc: int = 1
    init: int = 0
    descriptor: tuple[int, int] | None = None
    late: tuple[tuple[int, int], ...] = ()  # delivered, not yet applied


@dataclass(frozen=True)
class Opener:
    cfg: int
    step: str = "desc"
    seen: tuple[int, int] | None = None  # what it read or created
    polls_left: int = 0
    won: bool = False
    outcome: tuple[str, int] | None = None


@dataclass
class Trace:
    choices: list[tuple[object, str | None]] = field(default_factory=list)
    outcomes: list[tuple[str, int] | None] = field(default_factory=list)
    world: World = field(default_factory=World)


def _done(o: Opener, what: str, n: int = 0) -> Opener:
    return replace(o, step="done", outcome=(what, n))


def _cmp(w: World, o: Opener) -> Opener:
    d = o.seen
    assert d is not None
    if w.index is None or w.index != d:
        return _done(o, "stale")
    if d[1] != o.cfg:
        return _done(o, "mismatch")
    return _done(o, "ok", d[0])


def step(w: World, o: Opener, fault: str | None, polls: int) -> tuple[World, Opener]:
    s = o.step
    if s in WRITES and fault == "before":
        return w, _done(o, "error")
    if s == "desc":
        if w.descriptor is not None:
            return w, replace(o, step="cmp", seen=w.descriptor)
        return w, replace(o, step="init")
    if s == "init":
        if w.init:
            return w, replace(o, step="wait", polls_left=polls)
        return w, replace(o, step="unmanaged")
    if s == "unmanaged":
        if w.index is not None:
            return w, replace(o, step="recheck")
        return w, replace(o, step="caps")
    if s == "caps":  # the request against capabilities, before voting
        return w, replace(o, step="elect")
    if s == "recheck":  # GET init again: initialised meanwhile?
        if w.init:
            return w, replace(o, step="wait", polls_left=polls)
        return w, _done(o, "unmanaged")
    if s == "elect":
        w = replace(w, init=w.init + 1)
        o = (
            replace(o, step="create", won=True)
            if w.init == 1
            else replace(o, step="wait", polls_left=polls)
        )
    elif s == "create":
        assert o.won, "only the winner creates"
        if w.index is None:
            w = replace(w, index=(w.next_inc, o.cfg), next_inc=w.next_inc + 1)
        elif w.index[1] != o.cfg:
            return w, _done(o, "error")  # the server's IFNOTEXISTS refusal
        o = replace(o, step="info")
    elif s == "info":
        if w.index is None:
            return w, _done(o, "incomplete")
        if w.index[1] != o.cfg:
            return w, _done(o, "mismatch")
        return w, replace(o, step="set", seen=w.index)
    elif s == "set":
        assert o.won, "only the winner publishes"
        if fault == "deliver":  # the SET is admitted, the connection closes
            return replace(w, late=(*w.late, o.seen)), _done(o, "closed")  # type: ignore[arg-type]
        w = replace(w, descriptor=o.seen)
        o = _done(o, "ok", o.seen[0])  # type: ignore[index]
    elif s == "wait":
        if w.descriptor is not None:
            return w, replace(o, step="cmp", seen=w.descriptor)
        if o.polls_left == 0:
            return w, _done(o, "incomplete")
        return w, replace(o, polls_left=o.polls_left - 1)
    elif s == "cmp":
        return w, _cmp(w, o)
    else:
        raise AssertionError(s)
    if fault == "after":
        o = _done(o, "error")
    return w, o


def drop(w: World) -> World:
    return replace(w, index=None, init=0, descriptor=None)


def apply_late(w: World) -> World:
    return replace(w, descriptor=w.late[0], late=w.late[1:])


def explore(
    cfgs: list[int], *, polls: int, faults: int, drops: int = 0, late: bool = False
) -> Iterator[Trace]:
    def go(
        w: World,
        os: tuple[Opener, ...],
        f: int,
        d: int,
        ch: list[tuple[object, str | None]],
    ) -> Iterator[Trace]:
        live = [i for i, o in enumerate(os) if o.step != "done"]
        if not live and not w.late:
            yield Trace(list(ch), [o.outcome for o in os], w)
            return
        for i in live:
            modes: list[str | None] = [None]
            if os[i].step in WRITES and f < faults:
                modes += ["before", "after"]
            if late and os[i].step == "set":
                modes.append("deliver")
            for mode in modes:
                w2, o2 = step(w, os[i], mode, polls)
                ch.append((i, mode))
                spent = mode in ("before", "after")
                yield from go(w2, os[:i] + (o2,) + os[i + 1 :], f + spent, d, ch)
                ch.pop()
        if d and w.index is not None:
            ch.append(("drop", None))
            yield from go(drop(w), os, f, d - 1, ch)
            ch.pop()
        if w.late:
            ch.append(("apply", None))
            yield from go(apply_late(w), os, f, d, ch)
            ch.pop()

    yield from go(World(), tuple(Opener(c) for c in cfgs), 0, drops, [])


def descriptor_hazard(t: Trace) -> bool:
    """A live index whose shared descriptor names another incarnation or
    configuration: shared state nobody can safely repair."""
    w = t.world
    return w.index is not None and w.descriptor not in (None, w.index)
