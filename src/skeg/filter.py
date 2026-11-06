"""Typed filters for `vsearch(filter=...)`.

Each builder checks its field name and values with the rules of
`skeg.metadata`, so whatever metadata can hold a filter can select, and
nothing reaches the server that its grammar would split or misread. `&`,
`|` and `~` combine filters; every operand is parenthesised. A raw string
is still accepted by `vsearch` and sent as written.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .metadata import check_token, value_token


@dataclass(frozen=True)
class Filter:
    """A FILTER clause, as the text sent."""

    text: str

    def __str__(self) -> str:
        return self.text

    def __and__(self, other: Filter) -> Filter:
        return Filter(f"({self.text}) AND ({_filter(other).text})")

    def __or__(self, other: Filter) -> Filter:
        return Filter(f"({self.text}) OR ({_filter(other).text})")

    def __invert__(self) -> Filter:
        return Filter(f"NOT ({self.text})")


def _filter(f: object) -> Filter:
    if not isinstance(f, Filter):
        raise TypeError(f"a Filter combines with a Filter, got {type(f).__name__}")
    return f


def _field(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"filter field name {name!r}: must be str")
    check_token("filter field name", name)
    return name


def _op(field: str, op: str, v: str | int) -> Filter:
    return Filter(f"{_field(field)} {op} {value_token(v)}")


def eq(field: str, v: str | int) -> Filter:
    return _op(field, "=", v)


def gt(field: str, v: str | int) -> Filter:
    return _op(field, ">", v)


def ge(field: str, v: str | int) -> Filter:
    return _op(field, ">=", v)


def lt(field: str, v: str | int) -> Filter:
    return _op(field, "<", v)


def le(field: str, v: str | int) -> Filter:
    return _op(field, "<=", v)


def between(field: str, lo: str | int, hi: str | int) -> Filter:
    """Both bounds included."""
    return Filter(f"{_field(field)} BETWEEN {value_token(lo)} AND {value_token(hi)}")


def in_(field: str, values: Iterable[str | int]) -> Filter:
    tokens = [value_token(v) for v in values]
    if not tokens:
        raise ValueError("IN needs at least one value")
    return Filter(f"{_field(field)} IN ({', '.join(tokens)})")


def exists(field: str) -> Filter:
    return Filter(f"{_field(field)} EXISTS")
