"""An abstract model of the id-mapping protocol, explored exhaustively.

Written from the transition table in `skeg._id_map`, not from its code: it
imports nothing from skeg. State is the store (election counts, counter,
forward and reverse records) and each writer's step. Every interleaving is
explored, with up to `max_faults` failed writes: refused ("before") or
applied with the reply lost ("after"). A failed writer stops.

`explore` yields each complete trace with its writers' outcomes and the
final store; `check` asserts the properties on every state reached.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

ID_MAX = 2**63 - 1


@dataclass(frozen=True)
class Store:
    election: tuple[tuple[str, int], ...] = ()
    counter: int = 0
    forward: tuple[tuple[str, int], ...] = ()
    reverse: tuple[tuple[int, str], ...] = ()

    def get(self, table: str, k: object) -> object:
        return dict(getattr(self, table)).get(k)

    def put(self, table: str, k: object, v: object) -> Store:
        d = dict(getattr(self, table))
        d[k] = v
        return replace(self, **{table: tuple(sorted(d.items()))})


@dataclass(frozen=True)
class Writer:
    ext: str
    step: str = "read"  # read, elect, count, rev, fwd, poll, done
    polls_left: int = 0
    id: int = 0
    # ("ok", id) | ("incomplete", 0) | ("exhausted", 0) | ("error", 0)
    outcome: tuple[str, int] | None = None
    wrote: bool = False  # wrote anything past its election


WRITES = {"elect", "count", "rev", "fwd"}


@dataclass
class Trace:
    choices: list[tuple[int, str | None]] = field(default_factory=list)
    outcomes: list[tuple[str, int] | None] = field(default_factory=list)
    store: Store = field(default_factory=Store)


def _step(
    s: Store, w: Writer, fault: str | None, polls: int, max_id: int
) -> tuple[Store, Writer]:
    """One op of one writer. `fault` applies only to a write."""
    if w.step in WRITES and fault == "before":
        return s, replace(w, step="done", outcome=("error", 0))
    if w.step == "read" or w.step == "poll":
        found = s.get("forward", w.ext)
        if found is not None:
            return s, replace(w, step="done", outcome=("ok", found))
        if w.step == "read":
            return s, replace(w, step="elect")
        if w.polls_left == 0:
            return s, replace(w, step="done", outcome=("incomplete", 0))
        return s, replace(w, polls_left=w.polls_left - 1)
    if w.step == "elect":
        n = (s.get("election", w.ext) or 0) + 1
        s = s.put("election", w.ext, n)
        w = (
            replace(w, step="count")
            if n == 1
            else replace(w, step="poll", polls_left=polls)
        )
    elif w.step == "count":
        if s.counter >= max_id:
            # The server's INCR refuses past its i64 limit, which is max_id,
            # and applies nothing; a lost reply to that refusal is an error.
            out = ("exhausted", 0) if fault is None else ("error", 0)
            return s, replace(w, step="done", outcome=out)
        s = replace(s, counter=s.counter + 1)
        w = replace(w, step="rev", id=s.counter, wrote=True)
    elif w.step == "rev":
        s = s.put("reverse", w.id, w.ext)
        w = replace(w, step="fwd")
    elif w.step == "fwd":
        s = s.put("forward", w.ext, w.id)
        w = replace(w, step="done", outcome=("ok", w.id))
    if fault == "after":
        w = replace(w, step="done", outcome=("error", 0))
    return s, w


def check(s: Store, ws: tuple[Writer, ...], max_id: int) -> None:
    fwd, rev = dict(s.forward), dict(s.reverse)
    assert s.counter <= max_id, s  # the counter never passes the last id
    # forward records are injective, and each is backed by its reverse
    assert len(set(fwd.values())) == len(fwd), s
    for e, i in fwd.items():
        assert rev.get(i) == e, s
        assert 1 <= i <= s.counter, s
    for w in ws:
        # an id returned is the published one
        if w.outcome and w.outcome[0] == "ok":
            assert fwd.get(w.ext) == w.outcome[1], (s, w)
        # only an election winner writes past the election
        if w.wrote:
            assert 1 <= w.id <= max_id
    winners = [w for w in ws if w.wrote]
    assert len({w.id for w in winners}) == len(winners), ws  # no id handed twice
    for e in {w.ext for w in winners}:
        assert sum(w.ext == e for w in winners) <= 1, ws  # one winner per ext


def explore(
    exts: list[str],
    *,
    polls: int,
    max_faults: int,
    start: Store | None = None,
    max_id: int = ID_MAX,
) -> Iterator[Trace]:
    """`start` seeds the store, e.g. a counter near `max_id` with mappings
    already published."""
    first = (start or Store(), tuple(Writer(e) for e in exts))

    def go(
        s: Store,
        ws: tuple[Writer, ...],
        faults: int,
        choices: list[tuple[int, str | None]],
    ) -> Iterator[Trace]:
        check(s, ws, max_id)
        live = [i for i, w in enumerate(ws) if w.step != "done"]
        if not live:
            yield Trace(list(choices), [w.outcome for w in ws], s)
            return
        for i in live:
            modes: list[str | None] = [None]
            if ws[i].step in WRITES and faults < max_faults:
                modes += ["before", "after"]
            for mode in modes:
                s2, w2 = _step(s, ws[i], mode, polls, max_id)
                assert s2.counter >= s.counter  # never restarted
                ws2 = ws[:i] + (w2,) + ws[i + 1 :]
                choices.append((i, mode))
                yield from go(s2, ws2, faults + (mode is not None), choices)
                choices.pop()

    yield from go(*first, 0, [])
