"""Index.info and Index.ensure: scripted peer first, then the server."""

from __future__ import annotations

import threading

import pytest

from skeg.config import IndexConfig
from skeg.errors import ConfigMismatch, ServerError, SkegError
from skeg.resp import RespClient
from test_vector_api_08 import INFO3, Peer

NOT_FOUND = (
    b"-ERR vindex 'docs' not found; SKEG.VINDEX.LIST lists the indexes you can see\r\n"
)
CAPS = b"%1\r\n+kinds\r\n*2\r\n+tq2\r\n+int8\r\n"
OK = b"+OK\r\n"
# INFO3 is dim 4, tq2, disk, durable, l 64.
SAME = IndexConfig(dim=4, embedding_space="m")


def info_with(field: bytes, value: bytes) -> bytes:
    return INFO3.replace(b"%15\r\n", b"%16\r\n", 1) + b"+" + field + b"\r\n" + value


def ensure(reply: bytes, config: IndexConfig) -> None:
    p = Peer(reply)  # held: a collected peer closes its socket
    p.client.index("docs").ensure(config)


def cmds(p: Peer) -> list[bytes]:
    return [parts[0] for parts in p.sent()]


# ── info ─────────────────────────────────────────────────────────────


def test_info_of_an_absent_index_is_none() -> None:
    p = Peer(NOT_FOUND)
    assert p.client.index("docs").info() is None


@pytest.mark.parametrize(
    "reply",
    [
        b"-ERR storage error: disk unreadable\r\n",
        b"-ERR vindex 'other' not found; SKEG.VINDEX.LIST lists the indexes you can see\r\n",
        b"-ERR vindex 'docs' not found\r\n",
        b"-NOAUTH Authentication required.\r\n",
    ],
)
def test_other_errors_are_not_absence(reply: bytes) -> None:
    p = Peer(reply)
    with pytest.raises(ServerError):
        p.client.index("docs").ensure(SAME)
    assert cmds(p) == [b"SKEG.VINDEX.INFO"]


def test_bad_name_is_refused_before_sending() -> None:
    p = Peer()
    with pytest.raises(ValueError):
        p.client.index("a b")
    assert p.sent() == []


# ── ensure ───────────────────────────────────────────────────────────


def test_absent_is_created_then_read_back() -> None:
    p = Peer(NOT_FOUND, CAPS, OK, INFO3)
    info = p.client.index("docs").ensure(IndexConfig(dim=4, embedding_space="m", l=64))
    assert info.l == 64
    sent = p.sent()
    assert [s[0] for s in sent] == [
        b"SKEG.VINDEX.INFO",
        b"SKEG.CAPABILITIES",
        b"SKEG.VINDEX.CREATE",
        b"SKEG.VINDEX.INFO",
    ]
    assert sent[2] == [
        b"SKEG.VINDEX.CREATE", b"docs", b"4", b"KIND", b"tq2", b"BACKEND", b"disk",
        b"PERSISTENCE", b"durable", b"L", b"64", b"IFNOTEXISTS",
    ]  # fmt: skip


def test_present_and_equal_is_a_no_op() -> None:
    p = Peer(INFO3)
    assert p.client.index("docs").ensure(SAME).incarnation
    assert cmds(p) == [b"SKEG.VINDEX.INFO"]


@pytest.mark.parametrize(
    ("kw", "field", "expected", "found"),
    [
        ({"dim": 8}, "dim", 8, 4),
        ({"kind": "int8"}, "kind", "int8", "tq2"),
        ({"l": 100}, "l", 100, 64),
    ],
)
def test_present_and_different_names_the_field(
    kw: dict[str, object], field: str, expected: object, found: object
) -> None:
    p = Peer(INFO3)
    cfg = IndexConfig(**{"dim": 4, "embedding_space": "m", **kw})  # type: ignore[arg-type]
    with pytest.raises(ConfigMismatch) as e:
        p.client.index("docs").ensure(cfg)
    assert (e.value.field, e.value.expected, e.value.found) == (field, expected, found)
    assert cmds(p) == [b"SKEG.VINDEX.INFO"]


def test_backend_and_persistence_are_compared() -> None:
    flat = INFO3.replace(b"+disk\r\n", b"+flat\r\n").replace(b"+durable", b"+ephemeral")
    with pytest.raises(ConfigMismatch, match="backend"):
        ensure(flat, SAME)
    eph = INFO3.replace(b"+durable", b"+ephemeral")
    with pytest.raises(ConfigMismatch, match="persistence"):
        ensure(eph, SAME)


def test_l_left_to_the_server_is_not_compared() -> None:
    p = Peer(INFO3)
    assert p.client.index("docs").ensure(SAME).l == 64


def test_a_reported_metric_is_compared() -> None:
    dot = IndexConfig(dim=4, embedding_space="m", metric="dot")
    with pytest.raises(ConfigMismatch, match="metric"):
        ensure(info_with(b"metric", b"+cosine\r\n"), dot)
    ensure(info_with(b"metric", b"+dot\r\n"), dot)


def test_an_unreported_metric_is_cosine() -> None:
    dot = IndexConfig(dim=4, embedding_space="m", metric="dot")
    with pytest.raises(ConfigMismatch) as e:
        ensure(INFO3, dot)
    assert (e.value.field, e.value.expected, e.value.found) == (
        "metric",
        "dot",
        "cosine",
    )
    ensure(INFO3, IndexConfig(dim=4, embedding_space="m", metric="cosine"))


@pytest.mark.parametrize("metric", ["dot", "l2"])
def test_a_metric_the_server_does_not_announce_is_refused_before_create(
    metric: str,
) -> None:
    p = Peer(NOT_FOUND, CAPS)
    with pytest.raises(ValueError, match="announces no metric"):
        p.client.index("docs").ensure(
            IndexConfig(dim=4, embedding_space="m", metric=metric)
        )
    assert cmds(p) == [b"SKEG.VINDEX.INFO", b"SKEG.CAPABILITIES"]


# A future server: announces metrics, takes METRIC on CREATE, reports it.
CAPS_METRICS = b"%1\r\n+metrics\r\n*2\r\n+cosine\r\n+dot\r\n"


def test_an_announced_metric_is_sent_and_read_back() -> None:
    p = Peer(NOT_FOUND, CAPS_METRICS, OK, info_with(b"metric", b"+dot\r\n"))
    p.client.index("docs").ensure(IndexConfig(dim=4, embedding_space="m", metric="dot"))
    create = p.sent()[2]
    assert create[-3:] == [b"METRIC", b"dot", b"IFNOTEXISTS"]


def test_cosine_is_sent_explicitly_once_metrics_are_announced() -> None:
    p = Peer(NOT_FOUND, CAPS_METRICS, OK, info_with(b"metric", b"+cosine\r\n"))
    p.client.index("docs").ensure(SAME)
    assert p.sent()[2][-3:] == [b"METRIC", b"cosine", b"IFNOTEXISTS"]


def test_cosine_on_a_server_without_metrics_sends_no_metric() -> None:
    p = Peer(NOT_FOUND, CAPS, OK, INFO3)
    p.client.index("docs").ensure(SAME)
    assert b"METRIC" not in p.sent()[2]


def test_an_announced_metric_the_server_does_not_offer_is_refused() -> None:
    p = Peer(NOT_FOUND, CAPS_METRICS)
    with pytest.raises(ValueError, match="l2 is not offered"):
        p.client.index("docs").ensure(
            IndexConfig(dim=4, embedding_space="m", metric="l2")
        )
    assert cmds(p) == [b"SKEG.VINDEX.INFO", b"SKEG.CAPABILITIES"]


def test_an_effective_metric_other_than_requested_is_a_mismatch() -> None:
    # Announced and sent, but the index reads back cosine (or none).
    for info in (info_with(b"metric", b"+cosine\r\n"), INFO3):
        p = Peer(NOT_FOUND, CAPS_METRICS, OK, info)
        with pytest.raises(ConfigMismatch) as e:
            p.client.index("docs").ensure(
                IndexConfig(dim=4, embedding_space="m", metric="dot")
            )
        assert (e.value.field, e.value.expected, e.value.found) == (
            "metric",
            "dot",
            "cosine",
        )


def test_a_concurrent_different_create_is_a_mismatch_not_ok() -> None:
    lost = b"-ERR vindex 'docs' exists with a different l: expected 100, found 64\r\n"
    p = Peer(NOT_FOUND, CAPS, lost, INFO3)
    with pytest.raises(ConfigMismatch) as e:
        p.client.index("docs").ensure(IndexConfig(dim=4, embedding_space="m", l=100))
    assert e.value.field == "l"


def test_ok_is_not_trusted_the_index_is_read_again() -> None:
    p = Peer(NOT_FOUND, CAPS, OK, INFO3)
    with pytest.raises(ConfigMismatch, match="l"):
        p.client.index("docs").ensure(IndexConfig(dim=4, embedding_space="m", l=100))


def test_create_refused_and_still_absent_reraises() -> None:
    quota = b"-ERR quota exceeded\r\n"
    p = Peer(NOT_FOUND, CAPS, quota, NOT_FOUND)
    with pytest.raises(ServerError, match="quota"):
        p.client.index("docs").ensure(SAME)


def test_create_refused_but_equal_reraises() -> None:
    p = Peer(NOT_FOUND, CAPS, b"-ERR quota exceeded\r\n", INFO3)
    with pytest.raises(ServerError, match="quota"):
        p.client.index("docs").ensure(SAME)


def test_dropped_right_after_create_is_an_error() -> None:
    p = Peer(NOT_FOUND, CAPS, OK, NOT_FOUND)
    with pytest.raises(SkegError, match="not there"):
        p.client.index("docs").ensure(SAME)


def test_capabilities_refuse_before_create() -> None:
    p = Peer(NOT_FOUND, CAPS)
    with pytest.raises(ValueError, match="tq4"):
        p.client.index("docs").ensure(
            IndexConfig(dim=4, embedding_space="m", kind="tq4")
        )
    assert cmds(p) == [b"SKEG.VINDEX.INFO", b"SKEG.CAPABILITIES"]


# ── live ─────────────────────────────────────────────────────────────


@pytest.fixture
def connect(resp_server: dict):  # type: ignore[no-untyped-def]
    opened: list[RespClient] = []

    def make() -> RespClient:
        c = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
        c.hello(3)
        opened.append(c)
        return c

    yield make
    for c in opened:
        c.close()


def _drop(c: RespClient, name: str) -> None:
    try:
        c.vindex_drop(name)
    except ServerError:
        pass


def test_live_ensure_creates_then_is_a_no_op(connect) -> None:  # type: ignore[no-untyped-def]
    c = connect()
    _drop(c, "py03_ensure")
    idx = c.index("py03_ensure")
    assert idx.info() is None
    first = idx.ensure(IndexConfig(dim=8, embedding_space="m", l=64))
    again = idx.ensure(IndexConfig(dim=8, embedding_space="m"))
    assert (first.incarnation, first.l) == (again.incarnation, 64)
    with pytest.raises(ConfigMismatch) as e:
        idx.ensure(IndexConfig(dim=16, embedding_space="m"))
    assert (e.value.expected, e.value.found) == (16, 8)


def test_live_server_refusals_come_through(connect) -> None:  # type: ignore[no-untyped-def]
    c = connect()
    _drop(c, "py03_f32disk")
    with pytest.raises(ServerError, match="disk"):
        c.index("py03_f32disk").ensure(
            IndexConfig(dim=8, embedding_space="m", kind="f32")
        )
    with pytest.raises(ValueError, match="multiple"):
        c.index("py03_f32disk").ensure(
            IndexConfig(dim=6, embedding_space="m", kind="tq1")
        )


def test_live_scores_are_cosine_not_dot_or_l2(connect) -> None:  # type: ignore[no-untyped-def]
    # Same direction, norms 1 and 3: one cosine, two dot products, two L2
    # distances. No function of the score gives back dot or L2.
    c = connect()
    _drop(c, "py03_norms")
    c.index("py03_norms").ensure(
        IndexConfig(dim=8, embedding_space="m", kind="f32", backend="flat")
    )
    unit = [1.0] + [0.0] * 7
    c.vset("py03_norms", 1, unit)
    c.vset("py03_norms", 3, [3.0] + [0.0] * 7)
    hits = {h.id: h.score for h in c.vsearch("py03_norms", unit, k=2)}
    assert set(hits) == {1, 3}
    assert hits[1] == pytest.approx(hits[3])
    assert hits[1] == pytest.approx(1.0, abs=1e-5)
    _drop(c, "py03_norms")


def test_live_concurrent_ensure(connect) -> None:  # type: ignore[no-untyped-def]
    c = connect()
    for name in ("py03_race_same", "py03_race_diff"):
        _drop(c, name)
    clients = [connect() for _ in range(6)]
    out: list[object] = [None] * 6
    barrier = threading.Barrier(6)

    def run(i: int, name: str, dim: int) -> None:
        barrier.wait()
        try:
            out[i] = (
                clients[i].index(name).ensure(IndexConfig(dim=dim, embedding_space="m"))
            )
        except Exception as e:  # noqa: BLE001 - kept to assert on
            out[i] = e

    def race(name: str, dims: list[int]) -> None:
        ts = [
            threading.Thread(target=run, args=(i, name, d)) for i, d in enumerate(dims)
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    race("py03_race_same", [8] * 6)
    assert len({o.incarnation for o in out}) == 1, out  # type: ignore[union-attr]

    race("py03_race_diff", [8, 16] * 3)
    winner = c.index("py03_race_diff").info()
    assert winner is not None
    for o, d in zip(out, [8, 16] * 3):
        if d == winner.dim:
            assert o.incarnation == winner.incarnation, o  # type: ignore[union-attr]
        else:
            assert isinstance(o, ConfigMismatch), o
