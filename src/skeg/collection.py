"""A collection: an index opened through its descriptor, used through a
view bound to the session that opened it.

Each write reports one outcome:
- `Written`: the server answered OK;
- `Refused`: nothing was applied. Either nothing was sent, or the server
  answered in a form it sends only before writing; the forms are per
  command, read from the server source at the pinned revision;
- `Unknown`: anything else, a lost reply included. The write may have been
  applied, and it is never retried here.

Every outcome carries the numeric id when one is mapped. With string ids,
`stage` says where an add stopped: "mapping" (the id map) or "vector"
(VSET). A `Refused` vector with an id means the mapping exists and stays;
only the vector was not written. An error inside the mapping is `Unknown`
unless the mapper itself refused: `MappingIncomplete` (the mapping did not
appear within the wait; its writer may still be running) or
`IdSpaceExhausted`, which are `Refused` at "mapping".
Mappings are never deleted: a delete removes the vector, and adding the
same external id again takes its old number back.

`search` returns the server's hits in its order, each with its key; with
string ids a hit is resolved through its reverse record, and a hit that
cannot be resolved raises rather than being dropped.

`NotDurable` (applied, not durable) is in the contract but not here: the
pinned server has no such reply, and an unknown reply stays `Unknown`.

A retry of the same bytes on the same id is the caller's choice. It
restores those bytes, and can overwrite a newer write by someone else.
Nothing here protects against a concurrent DROP and re-create of the index
(that needs E-GEN); a reopen detects it.
"""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from ._collection_keys import ID_MAX, Keys, check_ext
from ._id_map import assign, lookup, resolve, run
from ._open import Opened, open_collection
from .binary import Hit
from .config import IndexConfig
from .filter import Filter
from .metadata import Metadata, decode, encode
from .errors import (
    IdSpaceExhausted,
    MappingCorrupt,
    MappingIncomplete,
    NotConnected,
    NotSent,
    OutcomeUnknown,
    ProtocolError,
    ServerError,
    StaleDescriptor,
    StaleSession,
    Unresolved,
    Unsupported,
)
from .resp import Bound, RespClient, _check_count, _check_id, _hits, _vector
from .resp import _vsearch_parts


@dataclass(frozen=True)
class Written:
    existed: bool | None = None  # delete only: was the vector there
    id: int | None = None


@dataclass(frozen=True)
class Refused:
    reason: str
    id: int | None = None
    stage: str = "vector"


@dataclass(frozen=True)
class Unknown:
    reason: str
    id: int | None = None
    stage: str = "vector"


Outcome = Written | Refused | Unknown


@dataclass(frozen=True)
class Match:
    """One search hit: `key` is the caller's key (the u64 id, or the
    external string), `id` the vector id. Score and payload as the server
    sent them, in the server's order."""

    key: int | str
    id: int
    score: float
    payload: bytes | None = None

    @property
    def metadata(self) -> dict[str, str | int] | None:
        """The payload's fields as the server indexes them; None without a
        payload. Asked with `with_payload=True`."""
        return None if self.payload is None else decode(self.payload)


@dataclass(frozen=True)
class Row:
    """One row read whole: vector, payload and version from one
    observation, in the collection's incarnation. `payload` is None when
    none is stored, b"" when an empty one is."""

    key: int | str
    id: int
    vector: bytes
    payload: bytes | None
    version: int

    @property
    def metadata(self) -> dict[str, str | int] | None:
        """The payload's fields as the server indexes them; None without a
        payload, {} for an empty one."""
        return None if self.payload is None else decode(self.payload)


# Words whose refusal comes before any write: admission (retryable or a
# slot), and authentication.
_REFUSING_WORDS = frozenset({"BACKPRESSURE", "RATELIMITED", "CROSSSLOT", "NOAUTH"})
# Codes the server decides before it writes. Any other code, an unknown one,
# or none at all may have been applied.
_REFUSING_CODES = frozenset(
    {"NOT_FOUND", "DIM_MISMATCH", "TOO_LARGE", "QUOTA", "SYNTAX", "MEMORY", "BUSY"}
)


def _refused_before_write(e: ServerError) -> bool:
    if e.word in _REFUSING_WORDS:
        return True
    return e.word == "ERR" and e.error_code in _REFUSING_CODES


# Codes refused before the write for one command only. SKEG.VSET checks
# the vector's components and its f32 norm before it stages or commits
# anything; a fault once the commit has started answers STORAGE.
_REFUSING_CODES_BY_COMMAND = {"SKEG.VSET": frozenset({"INVALID"})}


def _outcome(command: str, e: Exception, i: int | None) -> Outcome:
    if isinstance(e, NotConnected):
        return Refused(f"not sent: {e}", id=i)
    if isinstance(e, ServerError) and (
        _refused_before_write(e)
        or (
            e.word == "ERR"
            and e.error_code in _REFUSING_CODES_BY_COMMAND.get(command, ())
        )
    ):
        return Refused(e.message, id=i)
    return Unknown(str(e), id=i)


def _mapping_outcome(e: Exception, i: int | None = None) -> Outcome:
    """`i`: the id the counter gave before the mapping stopped, if any."""
    if isinstance(e, (MappingIncomplete, IdSpaceExhausted)):
        return Refused(str(e), stage="mapping")
    return Unknown(str(e), id=i, stage="mapping")


class Collection:
    """Use `Collection.open`. Every command goes through the bound view, so
    after a login on the same connection the handle sends nothing."""

    def __init__(
        self,
        view: Bound,
        opened: Opened,
        *,
        polls: int = 100,
        interval: float = 0.05,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        payload_max: int | None = None,
        row_read: bool = False,
    ) -> None:
        self._view = view
        self._clock = clock
        # The server announced `vget.withpayload`.
        self._row_read = row_read
        # The server's announced `payload_max_bytes`; None when not announced.
        self._payload_max = payload_max
        self.descriptor = opened.descriptor
        self.digest = opened.digest
        self.name = opened.descriptor.vindex
        self.dim = opened.descriptor.dim
        self._keys = Keys(self.name, opened.descriptor.incarnation)
        self._run = {"interval": interval, "sleep": sleep}
        self._polls = polls

    @classmethod
    def open(
        cls,
        client: RespClient,
        name: str,
        config: IndexConfig,
        *,
        id_kind: str = "u64",
        wait: float = 5.0,
        interval: float = 0.05,
    ) -> Collection:
        view = client.bound()
        polls = max(1, math.ceil(wait / interval))
        opened = run(
            open_collection(name, config, id_kind, polls=polls), view, interval=interval
        )
        caps = view.skeg_capabilities()
        return cls(
            view,  # type: ignore[arg-type]
            opened,
            polls=polls,
            interval=interval,
            payload_max=_announced(caps, b"payload_max_bytes"),
            row_read=_has_feature(caps, b"vget.withpayload"),
        )

    @property
    def _strings(self) -> bool:
        return self.descriptor.id_kind == "string"

    def _ext(self, ext: object) -> bytes:
        return check_ext(ext)  # type: ignore[arg-type]

    def _vector(self, v: bytes | Iterable[float]) -> bytes:
        if isinstance(v, (bytes, bytearray, memoryview)):
            raw = bytes(v)
            if len(raw) != 4 * self.dim:
                raise ValueError(
                    f"vector of {len(raw)} bytes: dim {self.dim} needs {4 * self.dim}"
                )
            return raw
        xs = list(v)
        if len(xs) != self.dim:
            raise ValueError(
                f"vector of {len(xs)} floats: the collection has dim {self.dim}"
            )
        return struct.pack(f"<{len(xs)}f", *xs)

    def _payload(self, metadata: Metadata | None) -> bytes:
        """The encoded metadata, empty for none; over the announced limit is
        refused here, before anything is sent."""
        payload = encode(metadata) if metadata is not None else b""
        if self._payload_max is not None and len(payload) > self._payload_max:
            raise ValueError(
                f"metadata of {len(payload)} bytes over the server's "
                f"payload_max_bytes {self._payload_max}"
            )
        return payload

    def _lookup(self, ext: bytes) -> int | None:
        return run(lookup(self._keys, ext), self._view, **self._run)  # type: ignore[return-value, arg-type]

    def add(
        self,
        key: int | str,
        vector: bytes | Iterable[float],
        *,
        metadata: Metadata | None = None,
    ) -> Outcome:
        """Write the vector under `key`; one outcome, never retried.

        `metadata` is what a filtered search selects on (`skeg.metadata`).
        The write replaces the vector and its metadata together: without
        `metadata`, or with `{}`, the vector has none, whatever an earlier
        write gave it: an empty payload is sent, never left out. A string
        key is mapped first (elected and written if new). Key, vector and metadata are checked before
        anything is sent.
        """
        ext = self._ext(key) if self._strings else None
        raw = self._vector(vector)
        payload = self._payload(metadata)
        if ext is None:
            i = key
        else:
            t = _Timed(self._view, lambda: False, self._keys.counter)
            try:
                i = run(assign(self._keys, ext, polls=self._polls), t, **self._run)
            except (
                ServerError,
                ProtocolError,
                NotConnected,
                MappingIncomplete,
                IdSpaceExhausted,
            ) as e:
                return _mapping_outcome(e, t.id)
        try:
            self._view.vset(self.name, i, raw, payload=payload)
        except (ServerError, ProtocolError, NotConnected) as e:
            return _outcome("SKEG.VSET", e, i)  # type: ignore[arg-type]
        return Written(id=i)  # type: ignore[arg-type]

    def delete(self, key: int | str) -> Outcome:
        """Remove the vector. A string key's mapping stays; an unmapped key
        is `Written(existed=False)` and nothing is sent but the lookup."""
        if self._strings:
            i = self._lookup(self._ext(key))
            if i is None:
                return Written(existed=False)
        else:
            i = key  # type: ignore[assignment]
        try:
            n = self._view.vdel(self.name, i)
        except (ServerError, ProtocolError, NotConnected) as e:
            return _outcome("SKEG.VDEL", e, i)
        return Written(existed=n == 1, id=i)

    def get(
        self,
        key: int | str,
        *,
        with_payload: bool = False,
        deadline: float | None = None,
    ) -> bytes | Row | None:
        """The stored vector as little-endian f32 bytes, None when absent
        (an unmapped string key included: nothing is assigned). A reply
        that is not a vector raises `ProtocolError`; one of another dim
        raises `StaleDescriptor`: the index no longer matches.

        `with_payload=True` reads the row whole (`SKEG.VGET ... WITHPAYLOAD`)
        and returns a `Row`, or None without a live row. It needs a server
        that announces `vget.withpayload`: otherwise `Unsupported`, and
        nothing is sent. An answer from another incarnation of the index,
        an absent row included, raises `StaleDescriptor`. Power loss before
        a checkpoint can keep a vector whose payload did not survive; it
        reads back with payload None, as if none had been stored.

        `deadline` (seconds, for the whole call, lookup included): a
        `BACKPRESSURE [BUSY]` reply is read again after `interval` while
        the deadline allows; past it the last one is raised. No read goes
        out at or past the deadline (`NotSent` if none went out). Without
        a deadline the first BUSY is raised.
        """
        if with_payload and not self._row_read:
            raise Unsupported(
                f"collection {self.name!r}: the server does not announce "
                "vget.withpayload"
            )
        end = self._end(deadline)
        late = (lambda: False) if end is None else (lambda: self._clock() >= end)
        if self._strings:
            ext = self._ext(key)
            try:
                i = run(lookup(self._keys, ext), _Timed(self._view, late), **self._run)
            except _Late:
                raise NotSent("deadline: the read was not sent") from None
            if i is None:
                return None
        else:
            i = key
        busy: ServerError | None = None
        while True:
            if late():
                raise busy or NotSent("deadline: the read was not sent")
            try:
                if with_payload:
                    got = self._view.vget_row(self.name, i)
                else:
                    got = self._view.vget(self.name, i)
                break
            except ServerError as e:
                if end is None or (e.word, e.error_code) != ("BACKPRESSURE", "BUSY"):
                    raise
                busy = e
            pause = min(self._run["interval"], max(0.0, end - self._clock()))  # type: ignore[type-var, operator]
            self._run["sleep"](pause)  # type: ignore[operator]
        if not with_payload:
            return self._of_dim(i, got)  # type: ignore[arg-type]
        vector, payload, version, inc = got
        if inc != self.descriptor.incarnation:
            raise StaleDescriptor(
                f"collection {self.name!r}: id {i} read in incarnation {inc}, "
                f"the descriptor says {self.descriptor.incarnation}"
            )
        if vector is None:
            return None
        return Row(key, i, self._of_dim(i, vector), payload, version)  # type: ignore[arg-type]

    def _of_dim(self, i: int, raw: bytes | None) -> bytes | None:
        if raw is not None and len(raw) != 4 * self.dim:
            raise StaleDescriptor(
                f"collection {self.name!r}: id {i} has dim {len(raw) // 4}, "
                f"the descriptor says {self.dim}"
            )
        return raw

    def search(
        self,
        query: bytes | Iterable[float],
        k: int = 10,
        *,
        l_search: int = 0,
        with_payload: bool = False,
        filter: str | Filter | None = None,
    ) -> list[Match]:
        """The server's hits, in its order, with their keys.

        A string key is read from the reverse record of the handle's
        incarnation, one GET per hit. A hit without a valid reverse raises
        `MappingCorrupt`; any error while resolving raises too: no partial
        list, nothing written or repaired. After a login on the connection
        the next read is not sent (`StaleSession`).
        """
        raw = self._vector(query)
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an int of at least 1, got {k!r}")
        hits = self._view.vsearch(
            self.name, raw, k=k, l_search=l_search,
            with_payload=with_payload, filter=filter,
        )  # fmt: skip
        return self._matches(hits, k, self._view)

    def _matches(self, hits: list[Hit], k: int, store: object) -> list[Match]:
        if len(hits) > k:
            raise ProtocolError(f"VSEARCH k={k} answered {len(hits)} hits")
        # ponytail: one round trip per hit; pipeline the GETs if k grows large
        return [Match(self._key(h.id, store), h.id, h.score, h.payload) for h in hits]

    def _key(self, i: int, store: object) -> int | str:
        if not self._strings:
            return i
        if not 1 <= i <= ID_MAX:
            raise MappingCorrupt(f"vector id {i} is outside the mapper's 1..2**63-1")
        ext = run(resolve(self._keys, i), store, **self._run)  # type: ignore[arg-type]
        return ext.decode("utf-8")  # type: ignore[attr-defined]

    # ── batches ──────────────────────────────────────────────────────

    def add_many(
        self,
        items: Iterable[
            tuple[int | str, bytes | Iterable[float]]
            | tuple[int | str, bytes | Iterable[float], Metadata | None]
        ],
        *,
        window: int = 128,
        max_bytes: int = 4 * 1024 * 1024,
        deadline: float | None = None,
    ) -> Batch:
        """`add` for each `(key, vector)` or `(key, vector, metadata)`, VSETs
        pipelined a window at a time, a window never over `max_bytes`; one
        outcome per item taken, in input order (see `Batch`).

        Not atomic, never retried. An invalid item, or one whose VSET would
        exceed `max_bytes` (with string ids, sized for the largest id), is
        `Refused` at stage "input", before any mapping, and the batch goes
        on; it stops on a lost reply, a login, a closed connection, the
        deadline (seconds, for the whole batch) or an input that raises.
        Items taken but not sent are `Refused` "not sent"; a mapping cut
        after its first write is `Unknown` at "mapping"."""
        late = self._late(deadline)
        name = self.name.encode()
        top = b"%d" % (ID_MAX if self._strings else 2**64 - 1)
        cap = _cap(window, max_bytes, _vset(name, top, bytes(4 * self.dim), b""))

        def prep(item: Any) -> tuple[bool, Any]:
            try:
                key, vector, *more = item
                if len(more) > 1:
                    raise ValueError(
                        f"an item is (key, vector[, metadata]), got {len(item)} fields"
                    )
                ext = self._ext(key) if self._strings else None
                if ext is None:
                    _check_id(key)
                raw = self._vector(vector)
                payload = self._payload(more[0] if more else None)
                _fits(_vset(name, top if ext else b"%d" % key, raw, payload), max_bytes)
            except (TypeError, ValueError) as e:
                return True, Refused(f"invalid item: {e}", stage="input")
            if ext is None:
                return False, (key, raw, payload)
            t = _Timed(self._view, late, self._keys.counter)
            try:
                i = run(assign(self._keys, ext, polls=self._polls), t, **self._run)
            except _Late:
                if t.writes:  # the election or more went out
                    why = f"deadline after {t.writes} mapping writes; vector not sent"
                    raise _Stop(
                        Unknown(why, id=t.id, stage="mapping"), "deadline"
                    ) from None
                raise _Stop(
                    Refused("not sent: deadline", stage="mapping"), "deadline"
                ) from None
            except OutcomeUnknown as e:
                lost = Unknown(str(e), id=t.id, stage="mapping")
                raise _Stop(lost, f"reply lost: {e}") from e
            except (StaleSession, NotConnected) as e:
                if t.writes:  # the election or more went out
                    raise _Stop(
                        Unknown(str(e), id=t.id, stage="mapping"), _why(e)
                    ) from e
                raise _Stop(Refused(f"not sent: {e}", stage="mapping"), _why(e)) from e
            except (
                ServerError,
                ProtocolError,
                MappingCorrupt,
                MappingIncomplete,
                IdSpaceExhausted,
            ) as e:
                return True, _mapping_outcome(e, t.id)
            return False, (i, raw, payload)

        def done(s: tuple[int, bytes, bytes], r: object) -> Outcome:
            if isinstance(r, ServerError):
                return _outcome("SKEG.VSET", r, s[0])
            if type(r) is bytes and r == b"OK":
                return Written(id=s[0])
            return Unknown(f"VSET answered {r!r}, not OK", id=s[0])

        return self._drive(
            items, cap, max_bytes, late, prep,
            cmd=lambda s: _vset(name, str(s[0]).encode(), s[1], s[2]),
            done=done,
            unsent=lambda s, why: Refused(f"not sent: {why}", id=s[0]),
            lost=lambda s, e: Unknown(str(e), id=s[0]),
        )  # fmt: skip

    def get_many(
        self,
        keys: Iterable[int | str],
        *,
        window: int = 128,
        max_bytes: int = 4 * 1024 * 1024,
        deadline: float | None = None,
    ) -> Batch:
        """`get` for each key, VGETs pipelined; one result per key: the
        vector, None, or the error of that key (`StaleDescriptor` for a
        vector of another dim, `NotSent` after a stop)."""
        late = self._late(deadline)
        name = self.name.encode()
        top = b"%d" % (ID_MAX if self._strings else 2**64 - 1)
        cap = _cap(window, max_bytes, [b"SKEG.VGET", name, top])

        def prep(key: Any) -> tuple[bool, Any]:
            try:
                ext = self._ext(key) if self._strings else None
                if ext is None:
                    _check_id(key)
                _fits([b"SKEG.VGET", name, top if ext else b"%d" % key], max_bytes)
            except (TypeError, ValueError) as e:
                return True, e
            if ext is None:
                return False, key
            try:
                i = run(lookup(self._keys, ext), _Timed(self._view, late), **self._run)
            except Exception as e:  # noqa: BLE001 - classified by _read_stop
                _read_stop(e)
                return True, e
            return (True, None) if i is None else (False, i)

        def done(i: int, r: object) -> object:
            if isinstance(r, ServerError):
                return r
            try:
                raw = _vector(r, None)
            except ProtocolError as e:
                return e
            if raw is not None and len(raw) != 4 * self.dim:
                return StaleDescriptor(
                    f"collection {self.name!r}: id {i} has dim {len(raw) // 4}, "
                    f"the descriptor says {self.dim}"
                )
            return raw

        return self._drive(
            keys, cap, max_bytes, late, prep,
            cmd=lambda i: [b"SKEG.VGET", name, str(i).encode()],
            done=done,
            unsent=lambda i, why: NotSent(why),
            lost=lambda i, e: e,
        )  # fmt: skip

    def search_many(
        self,
        queries: Iterable[bytes | Iterable[float]],
        k: int = 10,
        *,
        l_search: int = 0,
        with_payload: bool = False,
        filter: str | Filter | None = None,
        window: int = 32,
        max_bytes: int = 4 * 1024 * 1024,
        deadline: float | None = None,
    ) -> Batch:
        """`search` for each query, pipelined; one result per query: its
        list of `Match`, or the error of that query. A query whose hits
        cannot all be resolved carries the error, never a shorter list.
        After a stop, a query never sent is `NotSent`; one answered whose
        hits were not resolved is `Unresolved`."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an int of at least 1, got {k!r}")
        late = self._late(deadline)

        def cmd(raw: bytes) -> list[bytes]:
            return _vsearch_parts(self.name, raw, k, l_search, with_payload, filter)

        cap = _cap(window, max_bytes, cmd(bytes(4 * self.dim)))

        def prep(q: Any) -> tuple[bool, Any]:
            try:
                raw = self._vector(q)
                _fits(cmd(raw), max_bytes)
            except (TypeError, ValueError) as e:
                return True, e
            return False, raw

        def done(raw: bytes, r: object) -> object:
            if isinstance(r, ServerError):
                return r
            try:
                return self._matches(
                    _hits(r, with_payload), k, _Timed(self._view, late)
                )
            except Exception as e:  # noqa: BLE001 - classified by _read_stop
                _read_stop(e, Unresolved)
                return e

        return self._drive(
            queries, cap, max_bytes, late, prep, cmd=cmd, done=done,
            unsent=lambda raw, why: NotSent(why),
            lost=lambda raw, e: e,
            cut=lambda raw, why: Unresolved(why),
        )  # fmt: skip

    def _late(self, deadline: float | None) -> Callable[[], bool]:
        end = self._end(deadline)
        if end is None:
            return lambda: False
        return lambda: self._clock() >= end

    def _end(self, deadline: float | None) -> float | None:
        if deadline is None:
            return None
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)):
            raise TypeError(f"deadline must be seconds, not {type(deadline).__name__}")
        if not deadline > 0:
            raise ValueError(f"deadline must be positive, got {deadline}")
        return self._clock() + deadline

    def _drive(
        self,
        items: Iterable[Any],
        cap: int,
        max_bytes: int,
        late: Callable[[], bool],
        prep: Callable[[Any], tuple[bool, Any]],
        *,
        cmd: Callable[[Any], list[bytes]],
        done: Callable[[Any, object], object],
        unsent: Callable[[Any, str], object],
        lost: Callable[[Any, OutcomeUnknown], object],
        cut: Callable[[Any, str], object] | None = None,
    ) -> Batch:
        """The batch state machine (tests/batch_model.py): take items into
        a window, send it as one pipeline call, fill each position. `cut`
        is for an item answered but left unfinished when `done` stops."""
        out: list[object] = []
        it = iter(items)
        # An item whose command would take the window past `max_bytes` waits
        # for the next window: its preparation (a mapping) is already done.
        carry: tuple[int, Any] | None = None
        while True:
            win: list[tuple[int, Any]] = []
            used = 0
            if carry is not None:
                win, used, carry = [carry], _size(cmd(carry[1])), None
            stop: str | None = None
            at: int | None = None
            ended = raised = False
            while len(win) < cap:
                if late():
                    stop = "deadline"
                    break
                try:
                    item = next(it)
                except StopIteration:
                    ended = True
                    break
                except Exception as e:  # noqa: BLE001 - the caller's input
                    stop, raised = f"input: raised {e!r}", True
                    break
                pos = len(out)
                out.append(None)
                try:
                    finished, val = prep(item)
                except _Stop as s:
                    out[pos], stop, at = s.result, s.reason, pos
                    break
                if finished:
                    out[pos] = val
                    continue
                size = _size(cmd(val))
                if win and used + size > max_bytes:
                    carry = (pos, val)
                    break
                win.append((pos, val))
                used += size
            send = bool(win) and (stop is None or raised)
            if send and late():
                send, stop = False, stop or "deadline"
            if send:
                stop, at = self._send(
                    win, out, cmd, done, unsent, lost, cut or unsent, max_bytes, stop
                )
            elif win:
                for pos, s in win:
                    out[pos] = unsent(s, stop)  # type: ignore[arg-type]
                at = win[0][0]
            if stop is not None:
                return Batch(out, stop, len(out) if at is None else at)
            if ended:
                return Batch(out)

    def _send(
        self,
        win: list[tuple[int, Any]],
        out: list[object],
        cmd: Callable[[Any], list[bytes]],
        done: Callable[[Any, object], object],
        unsent: Callable[[Any, str], object],
        lost: Callable[[Any, OutcomeUnknown], object],
        cut: Callable[[Any, str], object],
        max_bytes: int,
        stop: str | None,
    ) -> tuple[str | None, int | None]:
        """One window, one pipeline call: the session token is checked
        under the lock before anything goes out. Every item fits
        `max_bytes` and `cap` items of the largest do too, so the pipeline
        sends the window whole."""
        cmds = [cmd(s) for _, s in win]
        gone: OutcomeUnknown | None = None
        try:
            replies = self._view.pipeline(
                cmds, max_commands=len(cmds), max_bytes=max_bytes
            )
        except OutcomeUnknown as e:
            replies, gone = list(e.completed), e
        except (StaleSession, NotConnected) as e:
            for pos, s in win:
                out[pos] = unsent(s, f"{_why(e)}")
            return _why(e), win[0][0]
        for j, ((pos, s), r) in enumerate(zip(win, replies)):
            try:
                out[pos] = done(s, r)
            except _Stop as st:
                why = f"reply lost: {gone}" if gone else st.reason
                out[pos] = st.result
                for p2, s2 in win[j + 1 : len(replies)]:
                    out[p2] = cut(s2, why)  # answered, not finished
                for p2, s2 in win[len(replies) :]:
                    out[p2] = lost(s2, gone)  # type: ignore[arg-type]
                return why, pos
        if gone is not None:
            for pos, s in win[len(replies) :]:
                out[pos] = lost(s, gone)
            return f"reply lost: {gone}", win[len(replies)][0]
        return stop, None


@dataclass(frozen=True)
class Batch:
    """One result per item taken from the input, in input order.

    `stopped` says why the batch ended before its input did. `stopped_at`
    is the first position without a completed result. Positions from it
    up to `len(results)` hold uncertain, unsent or unresolved items, and
    also items refused at the input, which are complete. The input past
    `len(results)` was not read."""

    results: list[Any]
    stopped: str | None = None
    stopped_at: int | None = None


class _Late(Exception):
    pass


class _Stop(Exception):
    """Stops a batch: `result` for the item at hand, `reason` for the batch."""

    def __init__(self, result: object, reason: str) -> None:
        self.result, self.reason = result, reason


class _Timed:
    """The store the mapper sees. Each op checks the deadline first, so
    neither polling nor the next write can outlive it. Completed writes are
    counted to tell a stop before any effect from one after, and `id` keeps
    what the `counter` key answered, so a stopped mapping reports it."""

    def __init__(
        self, view: Any, late: Callable[[], bool], counter: bytes | None = None
    ) -> None:
        self._view, self._late, self._counter = view, late, counter
        self.writes, self.id = 0, None

    def _check(self) -> None:
        if self._late():
            raise _Late

    def get(self, key: bytes) -> bytes | None:
        self._check()
        return self._view.get(key)  # type: ignore[no-any-return]

    def incr(self, key: bytes) -> int:
        self._check()
        n = self._view.incr(key)
        self.writes += 1
        if key == self._counter:
            self.id = n
        return n  # type: ignore[no-any-return]

    def set(self, key: bytes, value: bytes) -> None:
        self._check()
        self._view.set(key, value)
        self.writes += 1


def _why(e: Exception) -> str:
    if isinstance(e, StaleSession):
        return f"identity: {e}"
    return f"connection: {e}"


def _read_stop(e: Exception, cut: Callable[[str], object] = NotSent) -> None:
    """For reads: a lost reply, a login, a closed connection or the
    deadline stop the batch, and the item at hand is `cut`; any other
    error stays with its item."""
    if isinstance(e, _Late):
        raise _Stop(cut("deadline"), "deadline") from None
    if isinstance(e, OutcomeUnknown):
        raise _Stop(e, f"reply lost: {e}") from e
    if isinstance(e, (StaleSession, NotConnected)):
        raise _Stop(cut(_why(e)), _why(e)) from e
    if not isinstance(e, (ServerError, ProtocolError, MappingCorrupt)):
        raise e


def _size(parts: list[bytes]) -> int:
    return len(RespClient._encode(parts))


def _vset(name: bytes, id_: bytes, raw: bytes, payload: bytes) -> list[bytes]:
    """Always with PAYLOAD: without it the server keeps the old payload; an
    empty one replaces it and leaves no metadata fields."""
    return [b"SKEG.VSET", name, id_, raw, b"PAYLOAD", payload]


def _has_feature(caps: object, name: bytes) -> bool:
    """`name` is in the announced `features`; anything else is no support."""
    features = caps.get(b"features") if isinstance(caps, dict) else None
    return isinstance(features, list) and name in features


def _announced(caps: object, key: bytes) -> int | None:
    """A `limits` entry the server announced, or None: absent is unknown."""
    limits = caps.get(b"limits") if isinstance(caps, dict) else None
    if isinstance(limits, list):
        limits = dict(zip(limits[::2], limits[1::2]))
    v = limits.get(key) if isinstance(limits, dict) else None
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _fits(parts: list[bytes], max_bytes: int) -> None:
    n = _size(parts)
    if n > max_bytes:
        raise ValueError(f"command of {n} bytes over max_bytes {max_bytes}")


def _cap(window: int, max_bytes: int, largest: list[bytes]) -> int:
    """Items per window: at most `window`, and at most `max_bytes` of the
    largest command. At least one: an item over `max_bytes` is refused
    on its own (`_fits`), so a window of one always fits."""
    _check_count("window", window)
    _check_count("max_bytes", max_bytes)
    return max(1, min(window, max_bytes // _size(largest)))
