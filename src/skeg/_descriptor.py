"""The collection descriptor: canonical JSON, schema 1.

Decoding is strict. The size is checked before parsing. Duplicate keys,
floats, NaN, unknown or missing fields and an unknown schema are refused,
and so is any byte string that is not the canonical encoding of what it
decodes to, so a descriptor's SHA-256 identifies it. Unknown fields are
refused: schema 1 is closed, and a new field needs a new schema number.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .config import Backend, Kind, Metric, Persistence, check_index_name
from .errors import DescriptorCorrupt

MAX_BYTES = 4096
SCHEMA = 1
INT_MAX = 2**31 - 1
ID_KINDS = ("string", "u64")


@dataclass(frozen=True)
class Descriptor:
    collection: str
    vindex: str
    incarnation: str
    dim: int
    kind: str
    backend: str
    persistence: str
    l: int  # noqa: E741 - the server's name
    metric: str
    id_kind: str
    embedding_space: str


def _printable(field: str, v: object, top: int) -> None:
    if not isinstance(v, str) or not 1 <= len(v) <= top:
        raise DescriptorCorrupt(f"{field}: 1-{top} printable ASCII, got {v!r}")
    if not all("!" <= ch <= "~" for ch in v):
        raise DescriptorCorrupt(f"{field}: printable ASCII without spaces, got {v!r}")


def _int(field: str, v: object, low: int) -> None:
    if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= INT_MAX:
        raise DescriptorCorrupt(f"{field}: an integer in {low}..{INT_MAX}, got {v!r}")


def _one_of(field: str, v: object, allowed: tuple[str, ...]) -> None:
    if v not in allowed:
        raise DescriptorCorrupt(f"{field}: one of {', '.join(allowed)}, got {v!r}")


def _check(d: Descriptor) -> None:
    for field in ("collection", "vindex"):
        try:
            check_index_name(getattr(d, field))
        except (TypeError, ValueError) as e:
            raise DescriptorCorrupt(f"{field}: {e}") from None
    _printable("incarnation", d.incarnation, 128)
    _printable("embedding_space", d.embedding_space, 255)
    _int("dim", d.dim, 1)
    _int("l", d.l, 0)
    _one_of("kind", d.kind, tuple(m.value for m in Kind))
    _one_of("backend", d.backend, tuple(m.value for m in Backend))
    _one_of("persistence", d.persistence, tuple(m.value for m in Persistence))
    _one_of("metric", d.metric, tuple(m.value for m in Metric))
    _one_of("id_kind", d.id_kind, ID_KINDS)


def encode(d: Descriptor) -> bytes:
    _check(d)
    out = json.dumps(
        {"schema": SCHEMA, **asdict(d)}, sort_keys=True, separators=(",", ":")
    )
    return out.encode("ascii")


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise DescriptorCorrupt(f"duplicate key {k!r}")
        out[k] = v
    return out


def _no_float(s: str) -> object:
    raise DescriptorCorrupt(f"a float in a descriptor: {s!r}")


def decode(raw: bytes) -> Descriptor:
    if len(raw) > MAX_BYTES:
        raise DescriptorCorrupt(f"descriptor of {len(raw)} bytes, over {MAX_BYTES}")
    try:
        obj = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=_pairs,
            parse_float=_no_float,
            parse_constant=_no_float,
        )
    except (UnicodeDecodeError, ValueError) as e:
        raise DescriptorCorrupt(f"descriptor is not JSON: {e}") from None
    if not isinstance(obj, dict):
        raise DescriptorCorrupt("descriptor is not a JSON object")
    schema = obj.pop("schema", None)
    if isinstance(schema, bool) or schema != SCHEMA or type(schema) is not int:
        raise DescriptorCorrupt(f"unknown descriptor schema {schema!r}")
    names = set(Descriptor.__dataclass_fields__)
    for k in obj:
        if k not in names:
            raise DescriptorCorrupt(f"unknown field {k!r} in schema {SCHEMA}")
    for k in names:
        if k not in obj:
            raise DescriptorCorrupt(f"missing field {k!r}")
    d = Descriptor(**obj)  # type: ignore[arg-type]
    if encode(d) != raw:
        raise DescriptorCorrupt("descriptor is not in canonical form")
    return d
