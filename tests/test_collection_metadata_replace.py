"""A write replaces the metadata with the vector, live and after a restart.

Each id first gets metadata; then it is written again without metadata,
with None and with {}, one at a time and in a batch, and the old fields
must be gone from the filter and from the payload. A control id keeps its
metadata, so a filter that matched nothing would fail the test."""

from __future__ import annotations

import pytest

import skeg
from conftest import TENANT_USER
from skeg.collection import Collection, Written
from skeg.config import IndexConfig
from skeg.filter import eq
from support.evidence import watch

CONFIG = IndexConfig(dim=8, embedding_space="meta-replace", kind="tq2", backend="disk")
OLD = {"lang": "it", "year": 2020}

# How the second write leaves out the metadata, and through which call.
CASES = [
    ("add", "omitted"),
    ("add", None),
    ("add", {}),
    ("add_many", "omitted"),
    ("add_many", None),
    ("add_many", {}),
]


def vec(i: int) -> list[float]:
    return [1.0 if j == i % 8 else 0.01 * (j + 1) for j in range(8)]


def connect(srv) -> skeg.RespClient:
    user, password = TENANT_USER
    return skeg.connect(srv.host, srv.port, user=user, password=password)


def key(id_kind: str, i: int) -> int | str:
    return i if id_kind == "u64" else f"doc-{i}"


def keys_of(matches) -> set[object]:
    return {m.key for m in matches}


def rewrite(docs: Collection, how: str, k: object, i: int, meta: object) -> None:
    if how == "add":
        out = (
            docs.add(k, vec(i))
            if meta == "omitted"
            else docs.add(k, vec(i), metadata=meta)
        )
        assert isinstance(out, Written), out
    else:
        item = (k, vec(i)) if meta == "omitted" else (k, vec(i), meta)
        batch = docs.add_many([item])
        assert batch.stopped is None and isinstance(batch.results[0], Written), batch


@pytest.mark.parametrize("id_kind", ["u64", "string"])
def test_a_write_without_metadata_removes_the_old_metadata(
    auth_server, id_kind: str
) -> None:
    with watch("live", f"metadata_replace_{id_kind}", None, auth_server):
        _replace(auth_server, id_kind)


def _replace(srv, id_kind: str) -> None:
    name = f"meta-replace-{id_kind}"
    control = key(id_kind, 100)
    rewritten = [key(id_kind, n) for n in range(1, len(CASES) + 1)]
    with connect(srv) as c:
        docs = Collection.open(c, name, CONFIG, id_kind=id_kind)
        assert isinstance(docs.add(control, vec(0), metadata=OLD), Written)
        for n, k in enumerate(rewritten, 1):
            assert isinstance(docs.add(k, vec(n), metadata=OLD), Written)
        assert keys_of(docs.search(vec(1), k=20, filter=eq("lang", "it"))) == {
            control,
            *rewritten,
        }

        for n, ((how, meta), k) in enumerate(zip(CASES, rewritten), 1):
            rewrite(docs, how, k, n, meta)
        _check(docs, control, rewritten)

    srv.restart()
    assert srv.last_stop == ("term", 0), f"not a clean SIGTERM stop: {srv.last_stop}"

    with connect(srv) as c:
        docs = Collection.open(c, name, CONFIG, id_kind=id_kind)
        _check(docs, control, rewritten)


def _check(docs: Collection, control: object, rewritten: list[object]) -> None:
    assert keys_of(docs.search(vec(1), k=20, filter=eq("lang", "it"))) == {control}
    assert keys_of(docs.search(vec(1), k=20, filter=eq("year", 2020))) == {control}
    found = {m.key: m.metadata for m in docs.search(vec(1), k=20, with_payload=True)}
    assert found[control] == OLD
    for k in rewritten:
        assert found[k] == {}, (k, found[k])
