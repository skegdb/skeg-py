"""Index configuration: enums, `IndexConfig`, pure validation.

Checks here are structural (types, signs, names). What a server supports
(kinds, dim multiples, limits) comes from its SKEG.CAPABILITIES, so a newer
server is not held to an older client's table.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass


class Kind(str, enum.Enum):
    F32 = "f32"
    INT8 = "int8"
    BINARY = "binary"
    TQ1 = "tq1"
    TQ2 = "tq2"
    TQ4 = "tq4"


class Backend(str, enum.Enum):
    FLAT = "flat"
    DISK = "disk"


class Persistence(str, enum.Enum):
    EPHEMERAL = "ephemeral"
    DURABLE = "durable"


class Metric(str, enum.Enum):
    """The metric an index scores with.

    Three things are kept apart: the metric a config requests, the metrics
    a server announces (SKEG.CAPABILITIES `metrics`), and the index's
    effective metric (INFO `metric`, absent meaning cosine). skeg 0.8
    announces none and its CREATE cannot express one, so only cosine can
    be created there. Scores are returned as the server sends them.
    """

    COSINE = "cosine"
    DOT = "dot"
    L2 = "l2"


_NAME = re.compile(r"[A-Za-z0-9._-]{1,240}")


def check_index_name(name: str) -> None:
    """The server's index name rule: 1-240 of [A-Za-z0-9._-], no '..'."""
    if not isinstance(name, str):
        raise TypeError(f"index name must be str, got {type(name).__name__}")
    if not _NAME.fullmatch(name) or ".." in name:
        raise ValueError(f"index name {name!r}: 1-240 of [A-Za-z0-9._-], no '..'")


def _int(field: str, v: object) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"{field} must be int, got {type(v).__name__}")
    if v < 1:
        raise ValueError(f"{field} must be at least 1, got {v}")
    return v


def _enum(cls: type[enum.Enum], field: str, v: object) -> enum.Enum:
    try:
        return cls(v)
    except ValueError:
        allowed = ", ".join(m.value for m in cls)
        raise ValueError(f"{field} {v!r}: expected one of {allowed}") from None


@dataclass(frozen=True)
class IndexConfig:
    """What an index should be. Compared against INFO, field by field.

    `persistence` defaults from the backend (disk durable, flat ephemeral).
    `l` None leaves the search-list size to the server and is not compared.
    `embedding_space` names the model that made the vectors: 1-255 printable
    ASCII bytes, no whitespace.
    """

    dim: int
    embedding_space: str
    kind: Kind = Kind.TQ2
    backend: Backend = Backend.DISK
    persistence: Persistence | None = None
    l: int | None = None  # noqa: E741 - the server's name
    metric: Metric = Metric.COSINE

    def __post_init__(self) -> None:
        put = object.__setattr__
        _int("dim", self.dim)
        put(self, "kind", _enum(Kind, "kind", self.kind))
        put(self, "backend", _enum(Backend, "backend", self.backend))
        put(self, "metric", _enum(Metric, "metric", self.metric))
        if self.persistence is None:
            default = "durable" if self.backend is Backend.DISK else "ephemeral"
            put(self, "persistence", Persistence(default))
        else:
            put(
                self, "persistence", _enum(Persistence, "persistence", self.persistence)
            )
        if self.l is not None:
            _int("l", self.l)
            if self.backend is Backend.FLAT:
                raise ValueError(
                    "L applies to a disk index: a flat index walks no graph"
                )
        s = self.embedding_space
        if not isinstance(s, str):
            raise TypeError(f"embedding_space must be str, got {type(s).__name__}")
        if not 1 <= len(s) <= 255 or not all("!" <= ch <= "~" for ch in s):
            raise ValueError(
                f"embedding_space {s!r}: 1-255 printable ASCII bytes, no whitespace"
            )


def _pairs(v: object) -> dict[bytes, object]:
    if isinstance(v, dict):
        return v
    if isinstance(v, list):
        return dict(zip(v[::2], v[1::2]))
    return {}


def check_supported(config: IndexConfig, caps: dict[bytes, object]) -> None:
    """Refuse what the server's capabilities say it does not take.

    An absent entry checks nothing: the server then refuses for itself.
    Metrics are the exception: without the entry, CREATE cannot ask for one.
    """
    kind = config.kind.value.encode()
    kinds = caps.get(b"kinds")
    if isinstance(kinds, list) and kind not in kinds:
        raise ValueError(f"kind {config.kind.value} is not offered by this server")
    rule = _pairs(_pairs(caps.get(b"kind_constraints")).get(kind))
    multiple = rule.get(b"dim_multiple")
    if isinstance(multiple, int) and multiple > 1 and config.dim % multiple:
        raise ValueError(
            f"kind {config.kind.value} needs dim a multiple of {multiple}, got {config.dim}"
        )
    metric = config.metric.value.encode()
    metrics = caps.get(b"metrics")
    if not isinstance(metrics, list):
        if config.metric is not Metric.COSINE:
            raise ValueError(
                f"metric {config.metric.value}: this server announces no metric "
                "selection, so an index created now scores cosine"
            )
    elif metric not in metrics:
        raise ValueError(f"metric {config.metric.value} is not offered by this server")
    limits = _pairs(caps.get(b"limits"))
    for field, key in (("dim", b"max_dim"), ("l", b"max_l")):
        v, top = getattr(config, field), limits.get(key)
        if v is not None and isinstance(top, int) and v > top:
            raise ValueError(f"{field} {v} is over this server's max_{field} {top}")
