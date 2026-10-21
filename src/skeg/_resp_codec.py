"""RESP2/RESP3 frame decoder.

`feed()` appends bytes; `decode_one()` returns one complete frame and
consumes exactly its bytes, or returns `INCOMPLETE` and consumes nothing.
A server error (`-`, `!`) is an `ErrorReply` value wherever it sits in the
frame, so the caller can consume the whole frame before deciding to raise.
Bytes that are not RESP raise `ProtocolError`, and the decoder stays
unusable afterwards: what follows can no longer be attributed to a reply.

The limits bound what one frame may declare (bulk length, aggregate
length, nesting, header line), and are checked before the bytes are
waited for. They are the client's limits, not a bound on the Python heap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import ProtocolError


class _Incomplete:
    __slots__ = ()

    def __repr__(self) -> str:
        return "INCOMPLETE"


INCOMPLETE = _Incomplete()

_INT = re.compile(rb"-?[0-9]{1,1000}")
_LENGTH = re.compile(rb"-1|0|[1-9][0-9]{0,17}")
_DOUBLE = re.compile(rb"[+-]?(inf|nan|[0-9]+(\.[0-9]*)?([eE][+-]?[0-9]+)?)")


@dataclass(frozen=True)
class ErrorReply:
    """A server error inside a reply: `-ERR text` or a `!` blob error."""

    message: str

    @property
    def prefix(self) -> str:
        """The error code, by convention the first word: ERR, WRONGPASS, ..."""
        return self.message.split(" ", 1)[0]


@dataclass(frozen=True)
class Push:
    """An out-of-band RESP3 push (`>`), never the reply to a command."""

    items: list[object]


@dataclass(frozen=True)
class Limits:
    max_bulk: int = 512 * 1024 * 1024
    max_elements: int = 1 << 20
    max_depth: int = 32
    max_line: int = 64 * 1024


class _Need(Exception):
    """More bytes are needed; nothing is consumed."""


class Decoder:
    def __init__(self, limits: Limits | None = None) -> None:
        self.limits = limits or Limits()
        self._buf = bytearray()
        self._broken: str | None = None

    def feed(self, data: bytes) -> None:
        self._buf += data

    def buffered(self) -> int:
        return len(self._buf)

    def decode_one(self) -> object:
        if self._broken is not None:
            raise ProtocolError(f"decoder unusable after: {self._broken}")
        if not self._buf:
            return INCOMPLETE
        try:
            value, end = self._value(0, 0)
        except _Need:
            return INCOMPLETE
        except ProtocolError as e:
            self._broken = str(e)
            raise
        del self._buf[:end]
        return value

    # ponytail: an incomplete frame is parsed again from its start on every
    # feed, so a huge aggregate trickling in costs O(n^2); resumable state if
    # that ever shows up in a profile.

    def _line(self, pos: int) -> tuple[bytes, int]:
        end = self._buf.find(b"\r\n", pos)
        if end < 0:
            if len(self._buf) - pos > self.limits.max_line:
                raise ProtocolError(
                    f"header line longer than {self.limits.max_line} bytes"
                )
            raise _Need
        if end - pos > self.limits.max_line:
            raise ProtocolError(f"header line longer than {self.limits.max_line} bytes")
        line = bytes(self._buf[pos:end])
        if b"\r" in line or b"\n" in line:
            raise ProtocolError(f"CR or LF inside a line: {line[:64]!r}")
        return line, end + 2

    def _int(self, body: bytes) -> int:
        if not _INT.fullmatch(body):
            raise ProtocolError(f"not an integer: {body[:64]!r}")
        return int(body)

    def _length(self, body: bytes, nullable: bool, what: str, bound: int) -> int:
        if not _LENGTH.fullmatch(body):
            raise ProtocolError(f"not a {what} length: {body[:64]!r}")
        n = int(body)
        if n == -1 and nullable:
            return -1
        if n < 0:
            raise ProtocolError(f"negative {what} length {n}")
        if n > bound:
            word = "bulk" if what in ("bulk", "verbatim", "blob error") else "elements"
            raise ProtocolError(f"{what} length {n} over the {word} limit {bound}")
        return n

    def _blob(self, pos: int, n: int) -> tuple[bytes, int]:
        end = pos + n
        if len(self._buf) < end + 2:
            raise _Need
        if self._buf[end : end + 2] != b"\r\n":
            raise ProtocolError("bulk not followed by CRLF")
        return bytes(self._buf[pos:end]), end + 2

    def _value(self, pos: int, depth: int) -> tuple[object, int]:
        if pos >= len(self._buf):
            raise _Need
        marker = self._buf[pos : pos + 1]
        body, pos = self._line(pos + 1)
        lim = self.limits
        if marker == b"+":
            return body, pos
        if marker == b"-":
            return ErrorReply(body.decode("utf-8", "replace")), pos
        if marker == b":":
            return self._int(body), pos
        if marker == b"(":
            return self._int(body), pos
        if marker == b",":
            if not _DOUBLE.fullmatch(body):
                raise ProtocolError(f"not a double: {body[:64]!r}")
            return float(body), pos
        if marker == b"#":
            if body not in (b"t", b"f"):
                raise ProtocolError(f"not a boolean: {body[:64]!r}")
            return body == b"t", pos
        if marker == b"_":
            if body:
                raise ProtocolError(f"null with a body: {body[:64]!r}")
            return None, pos
        if marker == b"$":
            n = self._length(body, True, "bulk", lim.max_bulk)
            if n < 0:
                return None, pos
            return self._blob(pos, n)
        if marker == b"=":
            n = self._length(body, False, "verbatim", lim.max_bulk)
            data, pos = self._blob(pos, n)
            if len(data) < 4 or data[3:4] != b":":
                raise ProtocolError("verbatim string without its format prefix")
            return data[4:], pos
        if marker == b"!":
            n = self._length(body, False, "blob error", lim.max_bulk)
            data, pos = self._blob(pos, n)
            return ErrorReply(data.decode("utf-8", "replace")), pos
        if marker in (b"*", b"~", b">", b"%", b"|"):
            nullable = marker == b"*"
            n = self._length(body, nullable, "aggregate", lim.max_elements)
            if n < 0:
                return None, pos
            if marker in (b"%", b"|") and 2 * n > lim.max_elements:
                raise ProtocolError(
                    f"aggregate length {n} pairs over the elements limit {lim.max_elements}"
                )
            if depth + 1 > lim.max_depth:
                raise ProtocolError(f"nesting depth over {lim.max_depth}")
            if marker in (b"%", b"|"):
                out: dict[object, object] = {}
                for _ in range(n):
                    k, pos = self._value(pos, depth + 1)
                    v, pos = self._value(pos, depth + 1)
                    out[_hashable(k)] = v
                if marker == b"|":  # attributes describe the next value
                    return self._value(pos, depth + 1)
                return out, pos
            items = []
            for _ in range(n):
                v, pos = self._value(pos, depth + 1)
                items.append(v)
            return (Push(items) if marker == b">" else items), pos
        raise ProtocolError(f"unknown RESP marker {bytes(marker)!r}")


def _hashable(v: object) -> object:
    if isinstance(v, list):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, dict):
        return tuple((k, _hashable(x)) for k, x in v.items())
    return v


def first_error(v: object) -> ErrorReply | None:
    """The first error in a decoded frame, depth first, keys before values."""
    if isinstance(v, ErrorReply):
        return v
    if isinstance(v, (list, tuple)):
        for x in v:
            e = first_error(x)
            if e is not None:
                return e
    elif isinstance(v, dict):
        for k, x in v.items():
            e = first_error(k) or first_error(x)
            if e is not None:
                return e
    return None
