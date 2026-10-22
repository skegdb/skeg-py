"""Where a collection keeps its state in the KV space, and the records.

Every key starts with `PREFIX`, whose first bytes are not a payload marker
(the server refuses user keys at `\\x00vp`/`\\x00vq`). The server adds the
owner in front, so the client never builds a tenant prefix.

    PREFIX + H(name) + b"/d"                      descriptor
    PREFIX + H(name) + b"/i"                      init election
    PREFIX + H(name) + b"/" + H(inc) + b"/c"      id counter
    PREFIX + H(name) + b"/" + H(inc) + b"/e/" + H(ext)   id election
    PREFIX + H(name) + b"/" + H(inc) + b"/f/" + H(ext)   forward: ext -> id
    PREFIX + H(name) + b"/" + H(inc) + b"/r/" + id       reverse: id -> ext

H is the full SHA-256 in hex, so every part has a fixed length or is last.
Isolation from user keys is client-enforced: a raw client can write here.
"""

from __future__ import annotations

import hashlib
import re

from .errors import MappingCorrupt

PREFIX = b"\x00skc/"
ID_MAX = 2**63 - 1
EXT_MAX = 1024


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).hexdigest().encode()


class NameKeys:
    """The keys of a collection name, shared by all its incarnations."""

    def __init__(self, name: str) -> None:
        self.prefix = PREFIX + _h(name.encode()) + b"/"
        self.descriptor = self.prefix + b"d"
        self.init = self.prefix + b"i"


class Keys(NameKeys):
    """The keys of one collection incarnation."""

    def __init__(self, name: str, incarnation: str) -> None:
        super().__init__(name)
        self._ns = self.prefix + _h(incarnation.encode()) + b"/"
        self.counter = self._ns + b"c"

    def election(self, ext: bytes) -> bytes:
        return self._ns + b"e/" + _h(ext)

    def forward(self, ext: bytes) -> bytes:
        return self._ns + b"f/" + _h(ext)

    def reverse(self, i: int) -> bytes:
        return self._ns + b"r/" + str(i).encode()


_KEY = re.compile(
    rb"\x00skc/([0-9a-f]{64})/(?:(d|i)|([0-9a-f]{64})/(?:(c)|(e|f)/([0-9a-f]{64})|(r)/([1-9][0-9]*)))"
)
_KINDS = {b"d": "descriptor", b"i": "init", b"c": "counter", b"e": "election",
          b"f": "forward", b"r": "reverse"}  # fmt: skip


def parse_key(key: bytes) -> tuple[str, str, str | None, str | None]:
    """(kind, name hash, incarnation hash, ext hash or id); ValueError otherwise."""
    m = _KEY.fullmatch(key)
    if m is None:
        raise ValueError(f"not a collection key: {key[:80]!r}")
    name, top, inc, c, ef, ext, r, i = m.groups()
    kind = _KINDS[top or c or ef or r]
    arg = ext or i
    return (
        kind,
        name.decode(),
        inc.decode() if inc else None,
        arg.decode() if arg else None,
    )


def check_ext(ext: str) -> bytes:
    """An external string id: 1-1024 bytes of UTF-8."""
    if not isinstance(ext, str):
        raise TypeError(f"external id must be str, got {type(ext).__name__}")
    try:
        b = ext.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"external id {ext!r} is not valid UTF-8") from None
    if not 1 <= len(b) <= EXT_MAX:
        raise ValueError(f"external id: 1-{EXT_MAX} UTF-8 bytes, got {len(b)}")
    return b


def check_id(i: object) -> int:
    if isinstance(i, bool) or not isinstance(i, int):
        raise TypeError(f"id must be int, got {type(i).__name__}")
    if not 1 <= i <= ID_MAX:
        raise ValueError(f"id {i} outside 1..2**63-1")
    return i


# forward: b"F1" + id (8 bytes, big endian) + ext
# reverse: b"R1" + SHA-256(ext) (32 bytes) + ext


def encode_forward(i: int, ext: bytes) -> bytes:
    return b"F1" + check_id(i).to_bytes(8, "big") + ext


def decode_forward(raw: bytes, ext: bytes) -> int:
    if len(raw) < 11 or raw[:2] != b"F1":
        raise MappingCorrupt(f"forward record malformed: {raw[:40]!r}")
    i = int.from_bytes(raw[2:10], "big")
    if not 1 <= i <= ID_MAX:
        raise MappingCorrupt(f"forward record holds id {i}, outside 1..2**63-1")
    if raw[10:] != ext:
        raise MappingCorrupt(
            f"forward record for {ext!r} holds another id: {raw[10:50]!r}"
        )
    return i


def encode_reverse(ext: bytes) -> bytes:
    return b"R1" + hashlib.sha256(ext).digest() + ext


def decode_reverse(raw: bytes) -> bytes:
    if len(raw) < 35 or raw[:2] != b"R1":
        raise MappingCorrupt(f"reverse record malformed: {raw[:40]!r}")
    ext = raw[34:]
    if hashlib.sha256(ext).digest() != raw[2:34]:
        raise MappingCorrupt("reverse record digest does not match its id")
    if len(ext) > EXT_MAX:
        raise MappingCorrupt(f"reverse record holds an id of {len(ext)} bytes")
    try:
        ext.decode("utf-8")
    except UnicodeDecodeError:
        raise MappingCorrupt(f"reverse record holds non-UTF-8 {ext[:40]!r}") from None
    return ext
