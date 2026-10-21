"""Typed results of the 0.8 vector commands."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class IndexInfo:
    """`SKEG.VINDEX.INFO`: the index's effective configuration and counts.

    Every field is what the server reports, not what a CREATE asked for.
    Fields this client does not name are kept in `extra`.
    """

    dim: int
    kind: str
    backend: str
    persistence: str
    l: int  # noqa: E741 - the server's name for the search-list size
    count: int
    incarnation: str
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class WriteResult:
    """The outcome of one item of a batch write, at its position `index`."""

    index: int
    id: int
    ok: bool
    error: str | None
