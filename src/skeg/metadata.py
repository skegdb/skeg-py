"""Metadata a filtered search can select on.

skeg 0.8 indexes a vector's payload as `field=value` tokens separated by
whitespace: a value that parses as a signed 64-bit integer is an integer,
any other is a keyword. Metadata here is a flat mapping of field names to
keyword strings or `int`s, encoded so the server reads back exactly that
mapping, and so every name and value can also be written in a FILTER.

Refused rather than altered: other types (`bool`, `float`, `None`, nested
values), integers outside i64, empty names or values, Unicode whitespace,
the filter's delimiters `( ) , = < >`, the filter's words `AND OR NOT IN
BETWEEN EXISTS` in any case, and a string the server would read as an
integer (pass an `int` for an integer). There is no quoting or escaping:
the server decodes none.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

I64_MIN = -(2**63)
I64_MAX = 2**63 - 1

Metadata = Mapping[str, "str | int"]

# Rust's `char::is_whitespace` (Unicode White_Space), which the server splits
# payloads and filters on. A token refuses every `str.isspace` character, a
# superset (it adds U+001C to U+001F); decoding splits on this set only.
_WHITE_SPACE = frozenset("\t\n\x0b\x0c\r \x85\xa0                　")
_DELIMITERS = frozenset("(),=<>")
RESERVED = frozenset({"AND", "OR", "NOT", "IN", "BETWEEN", "EXISTS"})
# What Rust's `str::parse::<i64>` accepts, given the range: ASCII digits, one
# optional sign.
_INTEGER = re.compile(r"[+-]?[0-9]+\Z", re.ASCII)


def as_i64(s: str) -> int | None:
    """What Rust's `str::parse::<i64>` gives for `s`, or None. Bounded: the
    digits are counted before any conversion, so a long string costs its
    length and never meets the interpreter's own digit limit."""
    if not _INTEGER.match(s):
        return None
    digits = s.lstrip("+-").lstrip("0")
    if len(digits) > 19:
        return None
    n = int(s[0] + digits) if s[0] in "+-" and digits else int(digits or "0")
    return n if I64_MIN <= n <= I64_MAX else None


def check_token(what: str, s: str) -> None:
    """`s` is one token the payload parser and the filter grammar both keep
    whole. `what` names it in the error."""
    if not s:
        raise ValueError(f"{what}: empty")
    for c in s:
        if c.isspace() or c in _DELIMITERS:
            raise ValueError(
                f"{what} {s!r}: {c!r} cannot be carried; skeg has no escaping"
            )
    if s.upper() in RESERVED:
        raise ValueError(f"{what} {s!r}: a reserved word of the filter grammar")
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{what} {s!r}: not encodable as UTF-8") from None


def value_token(v: object) -> str:
    """The token for one value: an `int` in decimal, a keyword as itself."""
    if isinstance(v, bool) or not isinstance(v, (int, str)):
        raise TypeError(f"metadata value {v!r}: a keyword string or an int")
    if isinstance(v, int):
        if not I64_MIN <= v <= I64_MAX:
            raise ValueError(f"metadata value {v}: outside i64")
        return str(v)
    check_token("metadata value", v)
    if as_i64(v) is not None:
        raise ValueError(
            f"metadata value {v!r}: the server reads it as an integer; pass an int"
        )
    return v


def encode(metadata: Metadata) -> bytes:
    """The payload for `metadata`: fields sorted by their UTF-8 bytes,
    `name=value` joined by one space."""
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata must be a mapping, got {type(metadata).__name__}")
    tokens = []
    for name, v in metadata.items():
        if not isinstance(name, str):
            raise TypeError(f"metadata field name {name!r}: must be str")
        check_token("metadata field name", name)
        tokens.append((name.encode(), value_token(v).encode()))
    return b" ".join(k + b"=" + v for k, v in sorted(tokens))


def decode(blob: bytes) -> dict[str, str | int]:
    """The fields the server indexes for `blob`, as it reads them: tokens
    without `=` or with an empty name are skipped, the first `=` splits, an
    i64 is an `int`. A repeated name keeps its last value here, while the
    server indexes every one; `encode` never repeats a name. Not UTF-8: none."""
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        return {}
    out: dict[str, str | int] = {}
    for tok in "".join(" " if c in _WHITE_SPACE else c for c in text).split(" "):
        name, eq, v = tok.partition("=")
        if not eq or not name:
            continue
        n = as_i64(v)
        out[name] = v if n is None else n
    return out
