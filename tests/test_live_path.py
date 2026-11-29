"""The 0.8 working path on a live server, through the public API: log in,
create a durable disk index, write vectors with metadata, search with a
filter, update and delete, restart the server on the same data directory,
and find the same index with its contents, metadata, filter and deletion.

The index is never created again after the restart: opening it must adopt
the one already there, or the test fails."""

from __future__ import annotations

import struct

import pytest

import skeg
from conftest import TENANT_USER
from skeg.collection import Collection, Written
from skeg.config import IndexConfig
from skeg.errors import ServerError
from skeg.filter import eq, ge
from skeg.resp import RespClient
from support.evidence import watch

CONFIG = IndexConfig(dim=8, embedding_space="live-path", kind="tq2", backend="disk")


def vec(i: int) -> list[float]:
    return [1.0 if j == i % 8 else 0.01 * (j + 1) for j in range(8)]


def f32(xs: list[float]) -> bytes:
    return struct.pack(f"<{len(xs)}f", *xs)


def connect(srv) -> skeg.RespClient:
    user, password = TENANT_USER
    return skeg.connect(srv.host, srv.port, user=user, password=password)


def ids(matches) -> set[int]:
    return {m.id for m in matches}


def test_the_durable_path_survives_a_restart(auth_server) -> None:
    with watch("live", "the_durable_path_survives_a_restart", None, auth_server):
        _durable_path(auth_server)


def _durable_path(srv) -> None:
    # A strict server answers nothing before a login: not a command on a
    # connection that never negotiated, and not connect() without credentials,
    # whose HELLO is refused.
    with RespClient.connect(srv.host, srv.port) as raw:
        with pytest.raises(ServerError) as refused:
            raw.ping()
        assert refused.value.word == "NOAUTH"
    with pytest.raises(ServerError) as refused:
        skeg.connect(srv.host, srv.port)
    assert refused.value.word == "NOAUTH"

    with connect(srv) as c:
        docs = Collection.open(c, "docs", CONFIG)
        assert docs.descriptor.persistence == "durable"
        assert docs.descriptor.backend == "disk"
        before = (docs.descriptor.incarnation, docs.digest)

        for i in range(1, 7):
            meta = {"lang": "en" if i % 2 else "it", "year": 2018 + i}
            assert docs.add(i, vec(i), metadata=meta) == Written(id=i)

        it = docs.search(vec(2), k=10, filter=eq("lang", "it"), with_payload=True)
        assert ids(it) == {2, 4, 6}
        assert all(m.metadata["lang"] == "it" for m in it)
        assert ids(docs.search(vec(5), k=10, filter=ge("year", 2023))) == {5, 6}

        # Update: 3 changes vector and metadata; delete 4.
        assert docs.add(3, vec(7), metadata={"lang": "it", "year": 2030}) == Written(
            id=3
        )
        assert docs.delete(4) == Written(existed=True, id=4)
        assert ids(docs.search(vec(2), k=10, filter=eq("lang", "it"))) == {2, 3, 6}

    srv.restart()
    assert srv.last_stop == ("term", 0), f"not a clean SIGTERM stop: {srv.last_stop}"

    with connect(srv) as c:
        # Read before any open: an open that found nothing would create it.
        assert c.vindex_info("docs").incarnation == before[0]
        docs = Collection.open(c, "docs", CONFIG)
        assert (docs.descriptor.incarnation, docs.digest) == before, (
            "adopted, not created"
        )

        assert docs.get(3) == f32(vec(7))
        assert docs.get(4) is None
        assert docs.get(1) == f32(vec(1))

        found = docs.search(vec(3), k=10, filter=eq("lang", "it"), with_payload=True)
        assert ids(found) == {2, 3, 6}
        by_id = {m.id: m.metadata for m in found}
        assert by_id[3] == {"lang": "it", "year": 2030}
        assert by_id[2] == {"lang": "it", "year": 2020}
        assert ids(docs.search(vec(1), k=10, filter=eq("lang", "en"))) == {1, 5}
        assert 4 not in ids(docs.search(vec(4), k=10))
