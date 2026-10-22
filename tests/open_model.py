"""An abstract model of opening a collection (contract §2), explored
exhaustively, with an operator who may DROP the index between steps.

Written from the open table in the Collection contract; imports nothing
from skeg. Descriptor and init are per name, as in the contract. DROP is
modelled with E-CLEAN semantics (it removes descriptor and init too), the
most favourable case for a same-name rebuild.

The open protocol has no C2 code yet. Its replay against the product comes
with C2; until then this model is the spec it will be replayed against.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class World:
    index: int | None = None  # the live incarnation
    next_inc: int = 1
    init: int = 0
    descriptor: int | None = None  # the incarnation it names


@dataclass(frozen=True)
class Opener:
    step: str = (
        "desc"  # desc, init, unmanaged, elect, create, info, set, wait, cmp, done
    )
    inc: int = 0  # the incarnation it captured
    polls_left: int = 0
    outcome: tuple[str, int] | None = None


@dataclass
class Trace:
    choices: list[str] = field(default_factory=list)
    outcomes: list[tuple[str, int] | None] = field(default_factory=list)
    world: World = field(default_factory=World)


def _open_step(w: World, o: Opener, polls: int) -> tuple[World, Opener]:
    s = o.step
    if s == "desc":  # GET descriptor
        if w.descriptor is not None:
            return w, replace(o, step="cmp", inc=w.descriptor)
        return w, replace(o, step="init")
    if s == "init":  # GET init
        if w.init:
            return w, replace(o, step="wait", polls_left=polls)
        return w, replace(o, step="unmanaged")
    if s == "unmanaged":  # INFO: an index nobody initialised
        if w.index is not None:
            return w, replace(o, step="done", outcome=("unmanaged", 0))
        return w, replace(o, step="elect")
    if s == "elect":  # INCR init
        w = replace(w, init=w.init + 1)
        if w.init == 1:
            return w, replace(o, step="create")
        return w, replace(o, step="wait", polls_left=polls)
    if s == "create":  # CREATE IFNOTEXISTS
        if w.index is None:
            w = replace(w, index=w.next_inc, next_inc=w.next_inc + 1)
        return w, replace(o, step="info")
    if s == "info":  # INFO: capture the incarnation
        if w.index is None:
            return w, replace(o, step="done", outcome=("error", 0))
        return w, replace(o, step="set", inc=w.index)
    if s == "set":  # SET descriptor: unconditional, per name
        w = replace(w, descriptor=o.inc)
        return w, replace(o, step="done", outcome=("ok", o.inc))
    if s == "wait":  # GET descriptor, bounded
        if w.descriptor is not None:
            return w, replace(o, step="cmp", inc=w.descriptor)
        if o.polls_left == 0:
            return w, replace(o, step="done", outcome=("incomplete", 0))
        return w, replace(o, polls_left=o.polls_left - 1)
    if s == "cmp":  # INFO and compare the incarnation
        if w.index == o.inc:
            return w, replace(o, step="done", outcome=("ok", o.inc))
        return w, replace(o, step="done", outcome=("stale", 0))
    raise AssertionError(s)


def drop(w: World) -> World:
    """DROP with E-CLEAN: the index, its descriptor and its init go."""
    return replace(w, index=None, init=0, descriptor=None)


def explore(openers: int, *, polls: int, drops: int) -> Iterator[Trace]:
    """Every interleaving of `openers` openers and up to `drops` DROPs."""

    def go(
        w: World, os: tuple[Opener, ...], left: int, ch: list[str]
    ) -> Iterator[Trace]:
        live = [i for i, o in enumerate(os) if o.step != "done"]
        if not live:
            yield Trace(list(ch), [o.outcome for o in os], w)
            return
        for i in live:
            w2, o2 = _open_step(w, os[i], polls)
            ch.append(f"o{i}:{os[i].step}")
            yield from go(w2, os[:i] + (o2,) + os[i + 1 :], left, ch)
            ch.pop()
        if left and w.index is not None:
            ch.append("drop")
            yield from go(drop(w), os, left - 1, ch)
            ch.pop()

    yield from go(World(), tuple(Opener() for _ in range(openers)), drops, [])


def consistent(t: Trace) -> bool:
    """Every opener that succeeded holds the live incarnation, and the
    descriptor names it."""
    w = t.world
    oks = [o[1] for o in t.outcomes if o and o[0] == "ok"]
    return all(i == w.index for i in oks) and (w.descriptor in (None, w.index))


def descriptor_hazard(t: Trace) -> bool:
    """A live index whose shared descriptor names another incarnation.
    Unlike a handle left on a dropped index (expected, caught at reopen),
    this is shared state that nobody can safely repair."""
    w = t.world
    return w.index is not None and w.descriptor not in (None, w.index)
