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

from ._collection_keys import ID_MAX, Keys, check_ext
from ._id_map import assign, lookup, resolve, run
from ._open import Opened, open_collection
from .config import IndexConfig
from .errors import (
    IdSpaceExhausted,
    MappingCorrupt,
    MappingIncomplete,
    NotConnected,
    ProtocolError,
    ServerError,
    StaleDescriptor,
)
from .resp import Bound, RespClient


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


# Forms skeg sends before writing (source 3ad9f366), after "ERR ".
_COMMON = (
    "wrong number of arguments",
    "id must be ",
    "VINDEX name",
)
_VSET = (
    *_COMMON,
    "value is not an integer or out of range",
    "vector dim mismatch:",
    "vector has ",
    "vector byte length must be",
    "vector component ",
    "name must be ",
    "SKEG.VSET expected PAYLOAD",
    "tenant vector quota exceeded",
    "tenant disk quota exceeded",
)
_REFUSED_BY = {"SKEG.VSET": _VSET, "SKEG.VDEL": _COMMON}


def _refused_before_write(command: str, message: str) -> bool:
    if message.startswith(("BACKPRESSURE ", "CROSSSLOT ", "NOAUTH")):
        return True
    if not message.startswith("ERR "):
        return False
    rest = message[4:]
    if rest.startswith("admin privileges required"):
        return True
    if rest.startswith("vindex '"):
        name, _, tail = rest[8:].partition("'")
        if "'" not in name and tail.startswith(" not found"):
            return True
    if command == "SKEG.VSET" and rest.endswith("; send it in smaller pieces"):
        return True
    return rest.startswith(_REFUSED_BY[command])


def _outcome(command: str, e: Exception, i: int | None) -> Outcome:
    if isinstance(e, NotConnected):
        return Refused(f"not sent: {e}", id=i)
    if isinstance(e, ServerError) and _refused_before_write(command, e.message):
        return Refused(e.message, id=i)
    return Unknown(str(e), id=i)


def _mapping_outcome(e: Exception) -> Outcome:
    if isinstance(e, (MappingIncomplete, IdSpaceExhausted)):
        return Refused(str(e), stage="mapping")
    return Unknown(str(e), stage="mapping")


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
    ) -> None:
        self._view = view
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
        return cls(view, opened, polls=polls, interval=interval)  # type: ignore[arg-type]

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

    def _lookup(self, ext: bytes) -> int | None:
        return run(lookup(self._keys, ext), self._view, **self._run)  # type: ignore[return-value, arg-type]

    def add(self, key: int | str, vector: bytes | Iterable[float]) -> Outcome:
        """Write the vector under `key`; one outcome, never retried.

        A string key is mapped first (elected and written if new). The key
        and the vector are checked before anything is sent.
        """
        ext = self._ext(key) if self._strings else None
        raw = self._vector(vector)
        if ext is None:
            i = key
        else:
            try:
                i = run(
                    assign(self._keys, ext, polls=self._polls), self._view, **self._run
                )  # type: ignore[arg-type]
            except (
                ServerError,
                ProtocolError,
                NotConnected,
                MappingIncomplete,
                IdSpaceExhausted,
            ) as e:
                return _mapping_outcome(e)
        try:
            self._view.vset(self.name, i, raw)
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

    def get(self, key: int | str) -> bytes | None:
        """The stored vector as little-endian f32 bytes, None when absent
        (an unmapped string key included: nothing is assigned). A reply
        that is not a vector raises `ProtocolError`; one of another dim
        raises `StaleDescriptor`: the index no longer matches."""
        if self._strings:
            i = self._lookup(self._ext(key))
            if i is None:
                return None
        else:
            i = key  # type: ignore[assignment]
        raw = self._view.vget(self.name, i)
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
        filter: str | None = None,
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
        if len(hits) > k:
            raise ProtocolError(f"VSEARCH k={k} answered {len(hits)} hits")
        # ponytail: one round trip per hit; pipeline the GETs if k grows large
        return [Match(self._key(h.id), h.id, h.score, h.payload) for h in hits]

    def _key(self, i: int) -> int | str:
        if not self._strings:
            return i
        if not 1 <= i <= ID_MAX:
            raise MappingCorrupt(f"vector id {i} is outside the mapper's 1..2**63-1")
        ext = run(resolve(self._keys, i), self._view, **self._run)  # type: ignore[arg-type]
        return ext.decode("utf-8")  # type: ignore[attr-defined]
