"""String ids to vector ids: the mapper as a state machine, without I/O.

Each machine is a generator that yields the store operation it needs
(`Get`, `Incr`, `Set`) and receives its reply; `run` drives one against a
store (a `RespClient` or its `bound()` view): each op knows its command. Tests step two machines by
hand to interleave them.

`assign(ext)`, one row per step:

| step | op                     | reply             | next                         |
|------|------------------------|-------------------|------------------------------|
| 1    | GET forward(ext)       | record            | done: its id (ext compared)  |
|      |                        | none              | 2                            |
| 2    | INCR election(ext)     | 1                 | 3: this caller won           |
|      |                        | n > 1             | 5: someone else won          |
| 3    | INCR counter           | 1..2**63-1        | 4 (the id, never reused)     |
|      |                        | overflow refused  | IdSpaceExhausted             |
| 4    | SET reverse(id)        |                   | then SET forward(ext): done  |
| 5    | GET forward(ext), wait | record            | done: its id                 |
|      |                        | none, polls left  | 5                            |
|      |                        | none, no polls    | MappingIncomplete            |

A failed op is thrown into the machine; it ends with that error, except
the server's overflow refusal on the counter. The server's INCR is i64 and
refuses past 2**63-1 without applying, which is the mapper's last id: the
counter stops there. A reply past it (a store that does not refuse) is
refused by the client too. Election and counter are
spent, so a retry is a loser: it waits for the forward record, and without
it reports the mapping incomplete. Only the election winner writes.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any, Protocol

from ._collection_keys import ID_MAX, Keys, decode_forward, decode_reverse
from ._collection_keys import encode_forward, encode_reverse
from .errors import IdSpaceExhausted, MappingCorrupt, MappingIncomplete, ServerError

OVERFLOW = "ERR increment or decrement would overflow"


class Store(Protocol):
    def get(self, key: bytes) -> bytes | None: ...
    def set(self, key: bytes, value: bytes) -> None: ...
    def incr(self, key: bytes) -> int: ...


@dataclass(frozen=True)
class Get:
    key: bytes
    wait: bool = False  # the runner sleeps first

    def do(self, store: Store) -> object:
        return store.get(self.key)


@dataclass(frozen=True)
class Incr:
    key: bytes

    def do(self, store: Store) -> object:
        return store.incr(self.key)


@dataclass(frozen=True)
class Set:
    key: bytes
    value: bytes

    def do(self, store: Store) -> object:
        store.set(self.key, self.value)
        return None


class Op(Protocol):
    def do(self, store: Any) -> object: ...


Machine = Generator[Op, object, object]


def _count(n: object, what: str) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise MappingCorrupt(f"{what} replied {n!r}, not a count from 1")
    return n


def assign(keys: Keys, ext: bytes, *, polls: int) -> Machine:
    """The id of `ext`, elected and written if new. `polls` bounds the wait
    of a loser for the winner's forward record."""
    raw = yield Get(keys.forward(ext))
    if raw is not None:
        return decode_forward(raw, ext)  # type: ignore[arg-type]
    if _count((yield Incr(keys.election(ext))), "election") == 1:
        try:
            i = _count((yield Incr(keys.counter)), "counter")
        except ServerError as e:
            if e.message.startswith(OVERFLOW):
                raise IdSpaceExhausted("id counter at 2**63-1: no id left") from e
            raise
        if i > ID_MAX:
            raise IdSpaceExhausted(f"id counter at {i}, past 2**63-1")
        yield Set(keys.reverse(i), encode_reverse(ext))
        yield Set(keys.forward(ext), encode_forward(i, ext))
        return i
    for n in range(polls + 1):
        raw = yield Get(keys.forward(ext), wait=n > 0)
        if raw is not None:
            return decode_forward(raw, ext)  # type: ignore[arg-type]
    raise MappingIncomplete(
        f"external id {ext!r}: the mapping did not appear within the wait; "
        f"its writer may still be running ({keys.forward(ext)!r} not written)"
    )


def lookup(keys: Keys, ext: bytes) -> Machine:
    """The id of `ext`, or None when it has no mapping."""
    raw = yield Get(keys.forward(ext))
    return None if raw is None else decode_forward(raw, ext)  # type: ignore[arg-type]


def resolve(keys: Keys, i: int) -> Machine:
    """The external id of vector id `i`. The reverse is written before the
    forward record and the vector, so a hit without one is corruption."""
    raw = yield Get(keys.reverse(i))
    if raw is None:
        raise MappingCorrupt(f"vector id {i} has no reverse record")
    return decode_reverse(raw)  # type: ignore[arg-type]


def run(
    machine: Machine,
    store: Any,
    *,
    interval: float = 0.05,
    sleep: Callable[[float], None] = time.sleep,
) -> object:
    op = next(machine)
    while True:
        try:
            if isinstance(op, Get) and op.wait:
                sleep(interval)
            reply = op.do(store)
        except Exception as e:  # the machine decides what an error means
            try:
                op = machine.throw(e)
            except StopIteration as done:
                return done.value
            continue
        try:
            op = machine.send(reply)
        except StopIteration as done:
            return done.value
