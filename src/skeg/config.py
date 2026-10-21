"""Index configuration: enums, `IndexConfig`, pure validation.

Checks here are structural (types, signs, names). What a server supports
(kinds, dim multiples, limits) comes from its SKEG.CAPABILITIES, so a newer
server is not held to an older client's table.
"""

from __future__ import annotations

import enum
import math
import re
import warnings
from collections.abc import Iterable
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
    """The score a caller reads.

    skeg 0.8 scores cosine. Where the server reports no metric, DOT and L2
    are the cosine score restated for unit vectors: the ranking is the
    server's, only the number changes. Not maximum inner product search.
    """

    COSINE = "cosine"
    DOT = "dot"
    L2 = "l2"

    @property
    def higher_is_better(self) -> bool:
        return self is not Metric.L2

    def from_cosine(self, cos: float) -> float:
        if self is Metric.L2:
            return math.sqrt(max(0.0, 2.0 - 2.0 * cos))
        return cos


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
    limits = _pairs(caps.get(b"limits"))
    for field, key in (("dim", b"max_dim"), ("l", b"max_l")):
        v, top = getattr(config, field), limits.get(key)
        if v is not None and isinstance(top, int) and v > top:
            raise ValueError(f"{field} {v} is over this server's max_{field} {top}")


def check_query(metric: Metric, query: Iterable[float]) -> None:
    """A query must be finite and non-zero. Under DOT or L2 restated from
    cosine, a non-unit query warns: the number is not its true dot or L2."""
    xs = list(query)
    if not all(math.isfinite(x) for x in xs):
        raise ValueError("query has a non-finite value")
    norm = math.sqrt(sum(x * x for x in xs))
    if norm == 0.0:
        raise ValueError("query is the zero vector: cosine is undefined")
    if metric is not Metric.COSINE and abs(norm - 1.0) > 1e-3:
        warnings.warn(
            f"query norm {norm:.4g} is not unit: {metric.value} is restated from cosine",
            UserWarning,
            stacklevel=2,
        )
