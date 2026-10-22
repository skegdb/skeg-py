"""Opening a collection: the contract's open table as a state machine.

Same pattern as `_id_map`: the machine yields ops, `_id_map.run` drives it
against a store, which for a Collection is always a `bound()` view, so
INFO, the election and the descriptor write all carry the session token.

| step | op                      | reply                 | next                          |
|------|-------------------------|-----------------------|-------------------------------|
| 1    | GET descriptor          | present               | 6                             |
|      |                         | none                  | 2                             |
| 2    | GET init                | present               | 5: someone is initialising    |
|      |                         | none                  | 3                             |
| 3    | INFO                    | an index              | 3b                            |
|      |                         | none                  | 4                             |
| 3b   | GET init                | present               | 5: initialised meanwhile      |
|      |                         | none                  | UnmanagedIndex                |
| 3c   | CAPABILITIES            | request unsupported   | ValueError, nothing written   |
| 4    | INCR init               | 1                     | CREATE, INFO, compare,        |
|      |                         |                       | SET descriptor: done          |
|      |                         | n > 1                 | 5                             |
| 5    | GET descriptor, wait    | present               | 6                             |
|      |                         | none, no polls left   | IncompleteCollection          |
| 6    | INFO, compare           | same incarnation and  | done                          |
|      |                         | effective config      |                               |
|      |                         | otherwise             | StaleDescriptor               |
|      |                         | request differs       | ConfigMismatch                |

Name and id_kind are checked before any I/O, and the request against the
server's capabilities before the election, so a request that is already
known to be invalid changes nothing. Only the election's 1 writes. A loser never adopts a configuration: it
compares the published descriptor with its own request. Nothing here
resets the election or overwrites a descriptor.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from ._collection_keys import NameKeys
from ._descriptor import ID_KINDS, Descriptor, decode, encode
from ._id_map import Get, Incr, Machine, Set, _count
from .config import IndexConfig, check_index_name, check_supported
from .errors import (
    ConfigMismatch,
    IncompleteCollection,
    StaleDescriptor,
    UnmanagedIndex,
)
from .index import _compare
from .types import IndexInfo


@dataclass(frozen=True)
class Info:
    name: str

    def do(self, store: Any) -> object:
        return store.index(self.name).info()


@dataclass(frozen=True)
class Caps:
    def do(self, store: Any) -> object:
        return store.skeg_capabilities()


@dataclass(frozen=True)
class Create:
    name: str
    config: IndexConfig
    metric: str | None  # sent only where the server announces metrics

    def do(self, store: Any) -> object:
        c = self.config
        store.vindex_create(
            self.name,
            c.dim,
            kind=c.kind.value,
            backend=c.backend.value,
            persistence=c.persistence.value,  # type: ignore[union-attr]
            l=c.l,
            metric=self.metric,
            if_not_exists=True,
        )
        return None


@dataclass(frozen=True)
class Opened:
    descriptor: Descriptor
    digest: str  # SHA-256 of the descriptor bytes
    info: IndexInfo


def _effective(
    name: str, info: IndexInfo, config: IndexConfig, id_kind: str
) -> Descriptor:
    metric = info.extra.get("metric", b"cosine")
    if isinstance(metric, bytes):
        metric = metric.decode("utf-8", "replace")
    return Descriptor(
        collection=name,
        vindex=name,
        incarnation=info.incarnation,
        dim=info.dim,
        kind=info.kind,
        backend=info.backend,
        persistence=info.persistence,
        l=info.l,
        metric=str(metric),
        id_kind=id_kind,
        embedding_space=config.embedding_space,
    )


def _check_published(
    name: str, d: Descriptor, info: IndexInfo | None, config: IndexConfig, id_kind: str
) -> None:
    for field in ("collection", "vindex"):
        if getattr(d, field) != name:
            raise StaleDescriptor(
                f"collection {name!r}: descriptor {field} is {getattr(d, field)!r}"
            )
    if info is None:
        raise StaleDescriptor(f"collection {name!r}: its index is gone")
    if info.incarnation != d.incarnation:
        raise StaleDescriptor(
            f"collection {name!r}: descriptor names incarnation {d.incarnation}, "
            f"the index is {info.incarnation}"
        )
    live = _effective(name, info, config, id_kind)
    for field in ("dim", "kind", "backend", "persistence", "l", "metric"):
        if getattr(live, field) != getattr(d, field):
            raise StaleDescriptor(
                f"collection {name!r}: descriptor has {field} {getattr(d, field)!r}, "
                f"the index {getattr(live, field)!r}"
            )
    asked: list[tuple[str, object]] = [
        ("dim", config.dim),
        ("kind", config.kind.value),
        ("backend", config.backend.value),
        ("persistence", config.persistence.value),  # type: ignore[union-attr]
        ("metric", config.metric.value),
        ("id_kind", id_kind),
        ("embedding_space", config.embedding_space),
    ]
    if config.l is not None:
        asked.append(("l", config.l))
    for field, want in asked:
        if getattr(d, field) != want:
            raise ConfigMismatch(name, field, want, getattr(d, field))


def open_collection(
    name: str, config: IndexConfig, id_kind: str, *, polls: int
) -> Machine:
    check_index_name(name)
    if id_kind not in ID_KINDS:
        raise ValueError(f"id_kind: one of {', '.join(ID_KINDS)}, got {id_kind!r}")
    keys = NameKeys(name)
    raw = yield Get(keys.descriptor)
    if raw is None:
        if (yield Get(keys.init)) is None:
            initialising = False
            if (yield Info(name)) is not None:
                # The initialiser writes init before CREATE: an index seen
                # with init now present is one being initialised.
                if (yield Get(keys.init)) is None:
                    raise UnmanagedIndex(
                        f"index {name!r} exists, but no collection was initialised there"
                    )
                initialising = True  # someone else's: wait for it
            announced = False
            if not initialising:
                caps = yield Caps()
                check_supported(config, caps)  # type: ignore[arg-type]
                announced = isinstance(caps, dict) and b"metrics" in caps
            if (
                not initialising
                and _count((yield Incr(keys.init)), "init election") == 1
            ):
                yield Create(name, config, config.metric.value if announced else None)
                info = yield Info(name)
                if info is None:
                    raise IncompleteCollection(
                        f"collection {name!r}: created, then gone before its descriptor"
                    )
                _compare(name, config, info)  # type: ignore[arg-type]
                d = _effective(name, info, config, id_kind)  # type: ignore[arg-type]
                raw = encode(d)
                yield Set(keys.descriptor, raw)
                return Opened(d, hashlib.sha256(raw).hexdigest(), info)  # type: ignore[arg-type]
        for n in range(polls + 1):
            raw = yield Get(keys.descriptor, wait=n > 0)
            if raw is not None:
                break
        else:
            raise IncompleteCollection(
                f"collection {name!r}: initialisation started, no descriptor appeared; "
                "its initialiser may still be writing"
            )
    d = decode(raw)  # type: ignore[arg-type]
    info = yield Info(name)
    _check_published(name, d, info, config, id_kind)  # type: ignore[arg-type]
    return Opened(d, hashlib.sha256(raw).hexdigest(), info)  # type: ignore[arg-type]
