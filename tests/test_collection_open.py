"""The open machine against a fake server, row by row of the open table."""

from __future__ import annotations

import hashlib

import pytest

from collection_fake import FakeServer, cfg, info_for
from skeg._collection_keys import NameKeys
from skeg._descriptor import decode
from skeg._id_map import run
from skeg._open import open_collection
from skeg.errors import (
    ConfigMismatch,
    DescriptorCorrupt,
    IncompleteCollection,
    OutcomeUnknown,
    ServerError,
    StaleDescriptor,
    StaleSession,
    UnmanagedIndex,
)

K = NameKeys("docs")
NOSLEEP = {"sleep": lambda _: None}


def open_(s, config=None, id_kind="string", polls=2):  # type: ignore[no-untyped-def]
    return run(
        open_collection("docs", config or cfg(), id_kind, polls=polls), s, **NOSLEEP
    )


def writes(s: FakeServer) -> list[tuple[str, object]]:
    return [o for o in s.ops if o[0] in ("incr", "set", "create")]


# ── rows ─────────────────────────────────────────────────────────────


def test_a_fresh_name_is_elected_created_read_back_and_published() -> None:
    s = FakeServer()
    o = open_(s)
    assert [op for op, _ in s.ops] == [
        "get", "get", "info", "caps", "incr", "create", "info", "set",
    ]  # fmt: skip
    raw = s.data[K.descriptor]
    assert decode(raw) == o.descriptor
    assert o.digest == hashlib.sha256(raw).hexdigest()
    assert (o.descriptor.incarnation, o.descriptor.dim) == ("inc1", 4)
    assert s.data[K.init] == b"1"


def test_a_published_collection_opens_with_two_reads() -> None:
    s = FakeServer()
    first = open_(s)
    s.ops.clear()
    again = open_(s)
    assert [op for op, _ in s.ops] == ["get", "info"]
    assert again.digest == first.digest


@pytest.mark.parametrize(
    ("config", "id_kind", "field"),
    [
        (cfg(dim=8), "string", "dim"),
        (cfg(space="other"), "string", "embedding_space"),
        (cfg(), "u64", "id_kind"),
        (cfg(kind="int8"), "string", "kind"),
        (cfg(l=100), "string", "l"),
    ],
)
def test_a_different_request_is_a_mismatch_never_an_adoption(
    config, id_kind, field
) -> None:  # type: ignore[no-untyped-def]
    s = FakeServer()
    open_(s)
    before = dict(s.data)
    with pytest.raises(ConfigMismatch) as e:
        open_(s, config, id_kind)
    assert e.value.field == field
    assert s.data == before


def test_an_index_without_init_is_unmanaged_even_when_empty() -> None:
    s = FakeServer()
    s.indexes["docs"] = info_for("docs", 4, "raw")
    with pytest.raises(UnmanagedIndex):
        open_(s)
    assert writes(s) == []


def test_an_init_without_descriptor_is_incomplete_and_never_reset() -> None:
    s = FakeServer()
    s.data[K.init] = b"1"
    with pytest.raises(IncompleteCollection, match="may still be writing"):
        open_(s, polls=3)
    assert [op for op, _ in s.ops] == ["get", "get"] + ["get"] * 4
    assert s.data == {K.init: b"1"}


def test_a_descriptor_of_another_incarnation_is_stale_and_kept() -> None:
    s = FakeServer()
    open_(s)
    s.drop("docs")
    s.indexes["docs"] = info_for("docs", 4, "inc9")
    before = dict(s.data)
    with pytest.raises(StaleDescriptor, match="incarnation"):
        open_(s)
    assert s.data == before


def test_a_descriptor_whose_index_is_gone_is_stale() -> None:
    s = FakeServer()
    open_(s)
    s.drop("docs")
    with pytest.raises(StaleDescriptor, match="gone"):
        open_(s)


def test_a_descriptor_that_no_longer_matches_its_index_is_stale() -> None:
    s = FakeServer()
    open_(s)
    s.indexes["docs"] = info_for("docs", 8, "inc1")  # same incarnation, other dim
    with pytest.raises(StaleDescriptor, match="dim"):
        open_(s)


def test_a_corrupt_descriptor_is_refused() -> None:
    s = FakeServer()
    s.data[K.descriptor] = b'{"schema":1}'
    with pytest.raises(DescriptorCorrupt):
        open_(s)


def test_announced_metrics_put_no_metric_on_create() -> None:
    s = FakeServer(caps={b"metrics": [b"cosine", b"dot"]})
    o = open_(s, cfg())
    assert ("create", ("docs", 4, None)) in s.ops
    assert o.descriptor.metric == "cosine"


# ── a fault at each write ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("at", "mode", "then"),
    [
        (0, "before", "opens"),  # INCR init refused: nothing taken
        (0, "after", "incomplete"),  # election spent, nothing created
        (1, "before", "incomplete"),  # CREATE refused
        (1, "after", "incomplete"),  # index made, no descriptor
        (2, "before", "incomplete"),  # SET descriptor refused
        (2, "after", "opens"),  # published, reply lost
    ],
)
def test_a_fault_at_each_write(at: int, mode: str, then: str) -> None:
    s = FakeServer({at: mode})
    with pytest.raises((ServerError, OutcomeUnknown)):
        open_(s)
    s.faults = {}
    init = s.data.get(K.init)
    if then == "opens":
        assert open_(s).descriptor.incarnation == "inc1"
    else:
        with pytest.raises(IncompleteCollection):
            open_(s)
    if init is not None:
        assert s.data[K.init] >= init  # never reset


# ── two openers, stepped ─────────────────────────────────────────────


def step_both(s: FakeServer, a_cfg, b_cfg):  # type: ignore[no-untyped-def]
    """a runs to its election, b reads, a finishes, b finishes."""
    a = open_collection("docs", a_cfg, "string", polls=2)
    b = open_collection("docs", b_cfg, "string", polls=2)
    op_a, op_b = next(a), next(b)
    for _ in range(5):  # a: get desc, get init, info, caps, incr init
        op_a = a.send(op_a.do(s))
    for _ in range(3):  # b: get desc, get init (taken), first poll
        op_b = b.send(op_b.do(s))
    out = []
    for m, op in ((a, op_a), (b, op_b)):
        try:
            while True:
                op = m.send(op.do(s))
        except StopIteration as e:
            out.append(e.value)
        except Exception as e:  # noqa: BLE001
            out.append(e)
    return out


def test_one_initialiser_the_other_observes() -> None:
    s = FakeServer()
    a, b = step_both(s, cfg(), cfg())
    assert a.digest == b.digest
    assert [w for w in writes(s) if w[0] != "incr"] == [
        ("create", ("docs", 4, None)), ("set", K.descriptor),
    ]  # fmt: skip
    assert s.data[K.init] == b"1"


def test_a_concurrent_different_request_is_compared_not_adopted() -> None:
    s = FakeServer()
    a, b = step_both(s, cfg(), cfg(dim=8))
    assert a.descriptor.dim == 4
    assert isinstance(b, ConfigMismatch) and b.field == "dim"


# ── identity ─────────────────────────────────────────────────────────


def test_every_open_op_goes_through_the_bound_view() -> None:
    from test_vector_api_08 import INFO3, Peer

    not_found = b"-ERR [NOT_FOUND] vindex 'docs' not found; SKEG.VINDEX.LIST lists the indexes you can see\r\n"
    caps = b"%1\r\n+kinds\r\n*1\r\n+tq2\r\n"
    p = Peer(
        b"_\r\n", b"_\r\n", not_found, caps, b":1\r\n", b"+OK\r\n", INFO3, b"+OK\r\n"
    )
    v = p.client.bound()
    o = run(open_collection("docs", cfg(), "string", polls=1), v)
    assert o.descriptor.incarnation == "18e089aa2eb260288d62f7294c394b6d"
    assert [c[0] for c in p.sent()] == [
        b"GET", b"GET", b"SKEG.VINDEX.INFO", b"SKEG.CAPABILITIES", b"INCR",
        b"SKEG.VINDEX.CREATE", b"SKEG.VINDEX.INFO", b"SET",
    ]  # fmt: skip


def test_an_open_after_a_login_sends_nothing() -> None:
    from test_vector_api_08 import Peer

    p = Peer(b"%1\r\n+server\r\n+skeg\r\n")
    v = p.client.bound()
    p.client.hello(3, auth=("bob", "pw"))
    p.sent()
    with pytest.raises(StaleSession):
        run(open_collection("docs", cfg(), "string", polls=1), v)
    assert p.sent() == []


def test_an_index_created_by_a_concurrent_initialiser_is_not_unmanaged() -> None:
    # Read init (none); the initialiser then elects and creates; INFO sees
    # its index. Re-reading init shows it is being initialised: wait.
    s = FakeServer()
    m = open_collection("docs", cfg(), "string", polls=1)
    op = next(m)
    op = m.send(op.do(s))  # GET descriptor: none
    op = m.send(op.do(s))  # GET init: none
    s.data[K.init] = b"1"
    s.indexes["docs"] = info_for("docs", 4, "inc1")
    op = m.send(op.do(s))  # INFO: an index
    assert op.key == K.init  # re-read, not UnmanagedIndex
    with pytest.raises(IncompleteCollection):
        while True:
            op = m.send(op.do(s))
    assert writes(s) == []


# ── live: two processes ──────────────────────────────────────────────

OPENER = """
import sys, time
from skeg.resp import RespClient
from skeg.config import IndexConfig
from skeg._id_map import run
from skeg._open import open_collection
host, port, name, dim, start = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
c = RespClient.connect(host, port)
c.hello(3)
while time.time() < start:
    pass
try:
    o = run(open_collection(name, IndexConfig(dim=dim, embedding_space="m"), "string", polls=500),
            c.bound(), interval=0.01)
    print("ok", o.descriptor.incarnation, o.digest)
except Exception as e:
    print(type(e).__name__, getattr(e, "field", ""))
"""


def open_in_processes(resp_server: dict, name: str, dims: list[int]) -> list[list[str]]:  # type: ignore[type-arg]
    import os
    import subprocess
    import sys
    import time

    env = {**os.environ, "PYTHONPATH": "src"}
    start = str(time.time() + 1.0)
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                OPENER,
                str(resp_server["host"]),
                str(resp_server["port"]),
                name,
                str(d),
                start,
            ],
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )  # fmt: skip
        for d in dims
    ]
    return [p.communicate(timeout=30)[0].split() for p in procs]


def cleanup(c, name: str) -> None:  # type: ignore[no-untyped-def]
    try:
        c.vindex_drop(name)
    except ServerError:
        pass
    k = NameKeys(name)
    c.delete(k.descriptor, k.init)


@pytest.mark.parametrize("dims", [[4, 4], [4, 8]])
def test_live_two_processes_one_initialiser(resp_server: dict, dims: list[int]) -> None:  # type: ignore[type-arg]
    import uuid

    from skeg.resp import RespClient

    name = f"c2live{uuid.uuid4().hex[:8]}"
    c = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    c.hello(3)
    try:
        out = open_in_processes(resp_server, name, dims)
        # one won; the other voted too, unless it found the descriptor first
        assert c.get(NameKeys(name).init) in (b"1", b"2")
        oks = [o for o in out if o[0] == "ok"]
        if dims[0] == dims[1]:
            assert len(oks) == 2 and oks[0][1:] == oks[1][1:], out
        else:
            assert len(oks) == 1, out
            loser = next(o for o in out if o[0] != "ok")
            assert loser == ["ConfigMismatch", "dim"], out
        assert decode(c.get(NameKeys(name).descriptor)).incarnation == oks[0][1]
    finally:
        cleanup(c, name)
        c.close()


# ── the descriptor is bound to the name opened ───────────────────────


@pytest.mark.parametrize("field", ["collection", "vindex"])
def test_a_descriptor_naming_another_target_is_refused(field: str) -> None:
    from dataclasses import replace

    from skeg._descriptor import encode

    s = FakeServer()
    o = open_(s)
    s.data[K.descriptor] = encode(replace(o.descriptor, **{field: "other"}))
    before = dict(s.data)
    s.ops.clear()
    with pytest.raises(StaleDescriptor, match=field):
        open_(s)
    assert s.data == before and writes(s) == []


# ── what can be refused locally is refused before the election ───────


def test_an_unsupported_request_spends_nothing_and_a_valid_open_follows() -> None:
    s = FakeServer(caps={b"kinds": [b"tq2"]})
    with pytest.raises(ValueError, match="int8"):
        open_(s, cfg(kind="int8"))
    assert writes(s) == [] and s.data == {}
    assert open_(s).descriptor.kind == "tq2"


def test_another_metric_spends_nothing() -> None:
    s = FakeServer()
    with pytest.raises(ValueError, match="expected one of cosine"):
        open_(s, cfg(metric="dot"))
    assert writes(s) == []
    open_(s)


@pytest.mark.parametrize("bad", ["int", "", None, 1])
def test_a_bad_id_kind_sends_nothing(bad: object) -> None:
    s = FakeServer()
    with pytest.raises((ValueError, TypeError)):
        open_(s, id_kind=bad)
    assert s.ops == []


@pytest.mark.parametrize("bad", ["a b", "", "x..y"])
def test_a_bad_name_sends_nothing(bad: str) -> None:
    s = FakeServer()
    with pytest.raises(ValueError):
        run(open_collection(bad, cfg(), "string", polls=1), s, **NOSLEEP)
    assert s.ops == []
