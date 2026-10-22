"""An abstract model of a batch, from the contract (§4b).

It imports nothing from skeg. Items are taken one by one into a window;
the window goes out as one pipeline call. Three modes:

- "u64": VSET with numeric ids;
- "string": VSET with string ids. Before an item joins the window the
  mapper runs on it: a new ext costs GET, INCR election, INCR counter,
  SET reverse, SET forward; an ext already mapped costs one GET;
- "search": VSEARCH on a string collection. Each "ok" query is answered
  with HITS hits, each resolved by one GET once its reply is read.

Per item the server answers OK (search: hits), refuses, or sends a reply
that is no ACK (search: malformed). An item can also be invalid, or over
the byte bound ("big"): refused at its position, nothing sent for it.
Four events can stop the batch:

- the input raises when item `raise_at` would be taken;
- a login moves the session before pipeline call `login_before`;
- the deadline: every check from number `late_at` on says late. A check
  runs before each item is taken, before each mapper or resolution op,
  and before each window is sent;
- the server's stream ends after `replies` complete replies, of any op.

`run` returns the trace; `check` asserts the properties on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("ok", "refused", "bad", "invalid", "big")
HITS = 2
MAP_NEW = ("get", "elect", "count", "rev", "fwd")
MAP_KNOWN = ("known",)  # the forward GET that finds the record
UNDONE = {"notsent", "unknown", "unresolved", "lost"}


@dataclass
class Trace:
    results: list[str] = field(default_factory=list)
    stopped: str | None = None
    stopped_at: int | None = None
    sent: list[int] = field(default_factory=list)  # pipeline positions, in order
    calls: int = 0  # pipeline calls
    windows: list[list[int]] = field(default_factory=list)  # per call
    taken: int = 0  # items read from the input
    at_end: bool = False  # the input was asked past its last item
    kinds: tuple[str, ...] = ()
    mode: str = "u64"
    wire: list[tuple] = field(default_factory=list)  # every op the server got
    answered: list[bool] = field(default_factory=list)  # per wire entry
    ids: dict[int, int] = field(default_factory=dict)  # string: id per position
    checks: int = 0  # deadline checks


def run(
    kinds: tuple[str, ...],
    cap: int,
    *,
    mode: str = "u64",
    exts: tuple[str, ...] = (),
    raise_at: int | None = None,
    login_before: int | None = None,
    late_at: int | None = None,
    replies: int | None = None,
) -> Trace:
    t = Trace(kinds=kinds, mode=mode)
    n = len(kinds) if raise_at is None else raise_at
    mapped: dict[str, int] = {}
    got = 0

    def late() -> bool:
        t.checks += 1
        return late_at is not None and t.checks - 1 >= late_at

    def op(entry: tuple) -> bool:  # False: its reply never came
        nonlocal got
        ok = replies is None or got < replies
        got += ok
        t.wire.append(entry)
        t.answered.append(ok)
        return ok

    def map_item(p: int) -> tuple[str, str] | None:
        ext = exts[p]
        writes = 0
        for s in MAP_KNOWN if ext in mapped else MAP_NEW:
            if late():
                return ("unknown" if writes else "notsent"), "deadline"
            if not op(("map", p, s)):
                return "unknown", "lost"
            writes += s not in ("get", "known")
            if s in ("known", "count"):  # the id, once its reply is read
                t.ids[p] = mapped.get(ext, len(mapped) + 1)
        mapped[ext] = t.ids[p]
        return None

    def resolve(p: int, gone: bool) -> tuple[str, str] | None:
        for h in range(HITS):
            if late():
                return "unresolved", "deadline"
            if gone:  # the connection closed with the lost reply
                return "unresolved", "connection"
            if not op(("res", p, h)):
                return "lost", "lost"
        return None

    while True:
        win: list[int] = []
        stop: str | None = None
        at: int | None = None
        ended = raised = False
        while len(win) < cap:
            if late():
                stop = "deadline"
                break
            if t.taken == n:
                t.at_end = True
                if raise_at is None:
                    ended = True
                else:
                    stop, raised = "input", True
                break
            pos = t.taken
            t.taken += 1
            t.results.append("")
            if kinds[pos] in ("invalid", "big"):
                t.results[pos] = kinds[pos]
                continue
            if mode == "string" and (r := map_item(pos)) is not None:
                t.results[pos], stop = r
                at = pos
                break
            win.append(pos)
        send = bool(win) and (stop is None or raised)
        if send and late():
            send, stop = False, stop or "deadline"
        if send and t.calls == login_before:
            t.calls += 1
            t.windows.append([])
            t.wire.append(("hello",))
            t.answered.append(True)
            send, stop = False, "login"
        if send:
            t.calls += 1
            t.windows.append(win)
            t.sent += win
            acked = [p for p in win if op(("send", p))]  # a prefix
            lost = win[len(acked) :]
            for j, p in enumerate(acked):
                if mode != "search":
                    t.results[p] = {"ok": "written", "refused": "refused"}.get(
                        kinds[p], "unknown"
                    )
                    continue
                if kinds[p] != "ok":
                    t.results[p] = kinds[p]  # that query's error
                    continue
                r = resolve(p, bool(lost))
                if r is None:
                    t.results[p] = "matches"
                    continue
                t.results[p] = r[0]
                for q in acked[j + 1 :]:
                    t.results[q] = "unresolved"
                for q in lost:
                    t.results[q] = "lost"
                stop, at = ("lost" if lost else r[1]), p
                break
            else:
                if lost:
                    for q in lost:
                        t.results[q] = "lost" if mode == "search" else "unknown"
                    stop, at = "lost", lost[0]
        elif win:
            for p in win:
                t.results[p] = "notsent"
            at = win[0]
        if stop is not None:
            t.stopped = stop
            t.stopped_at = len(t.results) if at is None else at
            return t
        if ended:
            return t


def check(t: Trace, cap: int) -> None:
    res = t.results
    log = list(zip(t.wire, t.answered))
    sends = [e[1] for e in t.wire if e[0] == "send"]
    acked = {e[1] for e, a in log if e[0] == "send" and a}
    assert all(res), t
    # 1. nothing confirmed without its replies
    for p, r in enumerate(res):
        if r == "written":
            assert t.kinds[p] == "ok" and p in acked, t
        if r == "matches":
            got = [e for e, a in log if e[:2] == ("res", p) and a]
            assert p in acked and len(got) == HITS, t
    # 2. no earlier result lost: every position before the stop is complete
    end = len(res) if t.stopped_at is None else t.stopped_at
    assert all(r not in UNDONE or (r == "unknown" and t.kinds[p] == "bad")
               for p, r in enumerate(res[:end])), t  # fmt: skip
    # 3. nothing retried: an op goes out at most once
    ops = [e for e in t.wire if e != ("hello",)]
    assert len(set(ops)) == len(ops), t
    # 4. "not sent" is never a sent item, nor a partial mapping; after the
    # stop only uncertain items went out; the input is not drained
    for p, r in enumerate(res):
        mine = [e for e in t.wire if e[1:2] == (p,)]
        writes = [e for e in mine if e[0] == "map" and e[2] in MAP_NEW[1:]]
        if r in ("invalid", "big"):
            assert not mine, t
        if r == "notsent":
            assert p not in sends and len(writes) in (0, len(MAP_NEW) - 1), t
        if 0 < len(writes) < len(MAP_NEW) - 1:
            assert r == "unknown", t
        if r == "unresolved":
            assert p in acked, t
    if t.stopped is not None:
        assert all(p < t.stopped_at or res[p] in UNDONE for p in sends), t
        live = [p for p in range(t.stopped_at, t.taken)
                if t.kinds[p] not in ("invalid", "big")]  # fmt: skip
        assert len(live) <= cap, t
    # 5. input order: sends in order; each item's mapping before its send,
    # its resolution after
    assert sends == sorted(sends), t
    for p in set(sends):
        i = t.wire.index(("send", p))
        assert all(j < i for j, e in enumerate(t.wire) if e[:2] == ("map", p)), t
        assert all(j > i for j, e in enumerate(t.wire) if e[:2] == ("res", p)), t
    order = [e[1] for e in t.wire if e[0] == "res"]
    assert order == sorted(order), t
