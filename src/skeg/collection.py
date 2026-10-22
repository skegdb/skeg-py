"""A collection: an index opened through its descriptor, used through a
view bound to the session that opened it.

Each write reports one outcome:
- `Written`: the server answered OK;
- `Refused`: nothing was applied. Either nothing was sent, or the server
  answered in a form it sends only before writing; the forms are per
  command, read from the server source at the pinned revision;
- `Unknown`: anything else, a lost reply included. The write may have been
  applied, and it is never retried here.

A retry of the same bytes on the same id is the caller's choice. It
restores those bytes, and can overwrite a newer write by someone else.
Nothing here protects against a concurrent DROP and re-create of the index
(that needs E-GEN); a reopen detects it.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable
from dataclasses import dataclass

from ._id_map import run
from ._open import Opened, open_collection
from .config import IndexConfig
from .errors import (
    NotConnected,
    ProtocolError,
    ServerError,
    StaleDescriptor,
)
from .resp import Bound, RespClient


@dataclass(frozen=True)
class Written:
    existed: bool | None = None  # delete only: was the id there


@dataclass(frozen=True)
class Refused:
    reason: str


@dataclass(frozen=True)
class Unknown:
    reason: str


Outcome = Written | Refused | Unknown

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


def _outcome(command: str, e: Exception) -> Outcome:
    if isinstance(e, NotConnected):
        return Refused(f"not sent: {e}")
    if isinstance(e, ServerError) and _refused_before_write(command, e.message):
        return Refused(e.message)
    return Unknown(str(e))


class Collection:
    """Use `Collection.open`. Every command goes through the bound view, so
    after a login on the same connection the handle sends nothing."""

    def __init__(self, view: Bound, opened: Opened) -> None:
        self._view = view
        self.descriptor = opened.descriptor
        self.digest = opened.digest
        self.name = opened.descriptor.vindex
        self.dim = opened.descriptor.dim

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
        return cls(view, opened)  # type: ignore[arg-type]

    def _id(self, i: object) -> int:
        if self.descriptor.id_kind != "u64":
            raise NotImplementedError("string ids come with the mapper slice (C4)")
        return i  # type: ignore[return-value]  # the client checks u64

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

    def add(self, i: int, vector: bytes | Iterable[float]) -> Outcome:
        """Write the vector at id `i`; one outcome, never retried."""
        i, raw = self._id(i), self._vector(vector)
        try:
            self._view.vset(self.name, i, raw)
        except (ServerError, ProtocolError, NotConnected) as e:
            return _outcome("SKEG.VSET", e)
        return Written()

    def delete(self, i: int) -> Outcome:
        i = self._id(i)
        try:
            n = self._view.vdel(self.name, i)
        except (ServerError, ProtocolError, NotConnected) as e:
            return _outcome("SKEG.VDEL", e)
        return Written(existed=n == 1)

    def get(self, i: int) -> bytes | None:
        """The stored vector as little-endian f32 bytes, None when absent.
        A reply that is not a vector raises `ProtocolError`; one of another
        dim raises `StaleDescriptor`: the index no longer matches."""
        i = self._id(i)
        raw = self._view.vget(self.name, i)
        if raw is not None and len(raw) != 4 * self.dim:
            raise StaleDescriptor(
                f"collection {self.name!r}: id {i} has dim {len(raw) // 4}, "
                f"the descriptor says {self.dim}"
            )
        return raw
