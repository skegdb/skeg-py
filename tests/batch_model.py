"""An abstract model of a write batch, from the contract (§4b).

It imports nothing from skeg. Items are taken one by one into a window;
the window goes out as one pipeline call. Per item the server answers OK,
refuses, or sends a reply that is no ACK; an item can also be invalid
(refused at its position, never sent). Four events can stop the batch:

- the input raises when item `raise_at` would be taken;
- a login moves the session before pipeline call `login_before`;
- the deadline: every check from number `late_at` on says late. A check
  runs before each item is taken and before each window is sent;
- the server's stream ends after `replies` complete replies.

`run` returns the trace; `check` asserts the five properties on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("ok", "refused", "bad", "invalid")


@dataclass
class Trace:
    results: list[str] = field(default_factory=list)
    stopped: str | None = None
    stopped_at: int | None = None
    sent: list[int] = field(default_factory=list)  # positions, in send order
    calls: int = 0  # pipeline calls
    windows: list[list[int]] = field(default_factory=list)  # per call
    taken: int = 0  # items read from the input
    at_end: bool = False  # the input was asked past its last item
    kinds: tuple[str, ...] = ()


def run(
    kinds: tuple[str, ...],
    cap: int,
    *,
    raise_at: int | None = None,
    login_before: int | None = None,
    late_at: int | None = None,
    replies: int | None = None,
) -> Trace:
    t = Trace(kinds=kinds)
    n = len(kinds) if raise_at is None else raise_at
    checks = 0
    answered = 0

    def late() -> bool:
        nonlocal checks
        checks += 1
        return late_at is not None and checks - 1 >= late_at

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
            if kinds[pos] == "invalid":
                t.results[pos] = "invalid"
            else:
                win.append(pos)
        if win and (stop is None or raised):
            if late():
                stop = stop or "deadline"
                for p in win:
                    t.results[p] = "notsent"
                at = win[0]
            else:
                call = t.calls
                t.calls += 1
                t.windows.append(win if call != login_before else [])
                if call == login_before:
                    stop = "login"
                    for p in win:
                        t.results[p] = "notsent"
                    at = win[0]
                else:
                    t.sent += win
                    for j, p in enumerate(win):
                        if replies is not None and answered == replies:
                            for q in win[j:]:
                                t.results[q] = "unknown"
                            stop, at = "lost", p
                            break
                        answered += 1
                        t.results[p] = {"ok": "written", "refused": "refused"}.get(
                            kinds[p], "unknown"
                        )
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
    # 1. nothing confirmed without its ACK
    for p, r in enumerate(t.results):
        if r == "written":
            assert t.kinds[p] == "ok" and p in t.sent
    # 2. no earlier result lost: every position before the stop is complete
    assert all(t.results), t
    end = len(t.results) if t.stopped_at is None else t.stopped_at
    assert all(r not in ("notsent", "unknown") or t.kinds[p] == "bad"
               for p, r in enumerate(t.results[:end])), t  # fmt: skip
    # 3. nothing retried: a position goes out at most once
    assert len(set(t.sent)) == len(t.sent)
    # 4. nothing sent after the stop, and the input not read past a window
    if t.stopped is not None:
        assert all(p < t.stopped_at or t.results[p] in ("unknown",) for p in t.sent)
        live = [p for p in range(t.stopped_at, t.taken) if t.kinds[p] != "invalid"]
        assert len(live) <= cap  # the input is not drained to count the rest
    # 5. sent in input order, so each command answers its own position
    assert t.sent == sorted(t.sent)
