"""The 0.8 vector wire, first against a peer that records the request and
plays a reply captured from skeg 0.8, then against the manifest's server."""

from __future__ import annotations

import socket
import struct

import pytest

from skeg.errors import ServerError
from skeg.resp import RespClient
from skeg.types import IndexInfo, WriteResult


def vec(*xs: float) -> bytes:
    return struct.pack(f"<{len(xs)}f", *xs)


class Peer:
    """Answers with fixed bytes and keeps what the client sent."""

    def __init__(self, *replies: bytes) -> None:
        ours, self.theirs = socket.socketpair()
        self.theirs.sendall(b"".join(replies))
        self.client = RespClient(ours, timeout=2.0)

    def sent(self) -> list[list[bytes]]:
        self.theirs.setblocking(False)
        data = b""
        try:
            while True:
                chunk = self.theirs.recv(65536)
                if not chunk:
                    break
                data += chunk
        except BlockingIOError:
            pass
        out = []
        while data:
            n, data = data[1:].split(b"\r\n", 1)
            parts = []
            for _ in range(int(n)):
                ln, data = data[1:].split(b"\r\n", 1)
                parts.append(data[: int(ln)])
                data = data[int(ln) + 2 :]
            out.append(parts)
        return out


INFO3 = (
    b"%15\r\n+dim\r\n:4\r\n+kind\r\n+tq2\r\n+backend\r\n+disk\r\n+persistence\r\n+durable\r\n"
    b"+r\r\n:64\r\n+l\r\n:64\r\n+count\r\n:3\r\n+bytes_disk\r\n:1864\r\n+bytes_ram\r\n:248\r\n"
    b"+bytes_mapped\r\n:0\r\n+query_cache_bytes\r\n:1835008\r\n+query_cache_budget\r\n:8388608\r\n"
    b"+created_at\r\n:1792584015714\r\n+incarnation\r\n+18e089aa2eb260288d62f7294c394b6d\r\n"
    b"+base_written\r\n:0\r\n"
)
INFO2 = (
    b"*30\r\n$3\r\ndim\r\n:4\r\n$4\r\nkind\r\n$3\r\ntq2\r\n$7\r\nbackend\r\n$4\r\ndisk\r\n"
    b"$11\r\npersistence\r\n$7\r\ndurable\r\n$1\r\nr\r\n:64\r\n$1\r\nl\r\n:64\r\n$5\r\ncount\r\n:3\r\n"
    b"$10\r\nbytes_disk\r\n:1864\r\n$9\r\nbytes_ram\r\n:248\r\n$12\r\nbytes_mapped\r\n:0\r\n"
    b"$17\r\nquery_cache_bytes\r\n:1835008\r\n$18\r\nquery_cache_budget\r\n:8388608\r\n"
    b"$10\r\ncreated_at\r\n:1792584015714\r\n$11\r\nincarnation\r\n$32\r\n18e089aa2eb260288d62f7294c394b6d\r\n"
    b"$12\r\nbase_written\r\n:0\r\n"
)


# ── CREATE ───────────────────────────────────────────────────────────


def test_create_speaks_the_keyword_form_with_a_durable_disk_default() -> None:
    p = Peer(b"+OK\r\n")
    p.client.vindex_create("docs", 768)
    assert p.sent() == [
        [
            b"SKEG.VINDEX.CREATE",
            b"docs",
            b"768",
            b"KIND",
            b"tq2",
            b"BACKEND",
            b"disk",
            b"PERSISTENCE",
            b"durable",
        ]
    ]


def test_create_sends_l_and_ifnotexists_only_when_asked() -> None:
    p = Peer(b"+OK\r\n")
    p.client.vindex_create("docs", 8, kind="int8", l=200, if_not_exists=True)
    assert p.sent() == [
        [
            b"SKEG.VINDEX.CREATE",
            b"docs",
            b"8",
            b"KIND",
            b"int8",
            b"BACKEND",
            b"disk",
            b"PERSISTENCE",
            b"durable",
            b"L",
            b"200",
            b"IFNOTEXISTS",
        ]
    ]


def test_a_flat_index_must_say_it_is_ephemeral() -> None:
    p = Peer()
    with pytest.raises(ValueError, match="persistence"):
        p.client.vindex_create("f", 4, backend="flat")
    assert p.sent() == []
    p = Peer(b"+OK\r\n")
    p.client.vindex_create("f", 4, backend="flat", persistence="ephemeral")
    assert p.sent()[0][-4:] == [b"BACKEND", b"flat", b"PERSISTENCE", b"ephemeral"]


def test_l_on_a_flat_index_is_refused_before_sending() -> None:
    p = Peer()
    with pytest.raises(ValueError, match="L"):
        p.client.vindex_create("f", 4, backend="flat", persistence="ephemeral", l=10)
    assert p.sent() == []


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5, "4"])
def test_dim_must_be_a_positive_int(bad: object) -> None:
    p = Peer()
    with pytest.raises((TypeError, ValueError)):
        p.client.vindex_create("x", bad)  # type: ignore[arg-type]
    assert p.sent() == []


# ── INFO ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("reply", [INFO3, INFO2], ids=["resp3-map", "resp2-pairs"])
def test_info_reads_the_effective_configuration(reply: bytes) -> None:
    p = Peer(reply)
    info = p.client.vindex_info("d")
    assert isinstance(info, IndexInfo)
    assert (
        info.dim,
        info.kind,
        info.backend,
        info.persistence,
        info.l,
        info.count,
    ) == (
        4,
        "tq2",
        "disk",
        "durable",
        64,
        3,
    )
    assert info.incarnation == "18e089aa2eb260288d62f7294c394b6d"
    assert info.extra["base_written"] == 0
    assert p.sent() == [[b"SKEG.VINDEX.INFO", b"d"]]


def test_info_of_a_missing_index_is_the_servers_error() -> None:
    p = Peer(
        b"-ERR [NOT_FOUND] vindex 'nope' not found; SKEG.VINDEX.LIST lists the indexes you can see\r\n"
    )
    with pytest.raises(ServerError, match="not found"):
        p.client.vindex_info("nope")


def test_info_without_a_field_it_needs_is_a_protocol_error() -> None:
    from skeg.errors import ProtocolError

    p = Peer(b"%1\r\n+dim\r\n:4\r\n")
    with pytest.raises(ProtocolError, match="kind"):
        p.client.vindex_info("d")


# ── VGET ─────────────────────────────────────────────────────────────


def test_vget_returns_the_bytes_or_none() -> None:
    p = Peer(b"$16\r\n" + vec(1, 0, 0, 0) + b"\r\n", b"_\r\n")
    assert p.client.vget("d", 1) == vec(1, 0, 0, 0)
    assert p.client.vget("d", 99) is None
    assert p.sent() == [[b"SKEG.VGET", b"d", b"1"], [b"SKEG.VGET", b"d", b"99"]]


def test_vget_refuses_bytes_that_are_not_floats_or_not_the_dim() -> None:
    from skeg.errors import ProtocolError

    p = Peer(b"$5\r\nabcde\r\n", b"$8\r\n" + vec(1, 2) + b"\r\n", b"$0\r\n\r\n")
    with pytest.raises(ProtocolError, match="multiple of 4"):
        p.client.vget("d", 1)
    with pytest.raises(ProtocolError, match="dim 4"):
        p.client.vget("d", 1, dim=4)
    with pytest.raises(ProtocolError, match="empty"):
        p.client.vget("d", 1)


# ── VMSET / VSET ─────────────────────────────────────────────────────


def test_vmset_returns_one_result_per_item_in_order() -> None:
    p = Peer(
        b"*3\r\n+OK\r\n-ERR vector dim mismatch: index 'd' expects 4, got 2\r\n+OK\r\n"
    )
    out = p.client.vmset(
        "d",
        [(1, vec(1, 0, 0, 0), b"p1"), (2, vec(1, 2), None), (3, [0, 1, 0, 0], None)],
    )
    assert out == [
        WriteResult(index=0, id=1, ok=True, error=None),
        WriteResult(
            index=1,
            id=2,
            ok=False,
            error="ERR vector dim mismatch: index 'd' expects 4, got 2",
        ),
        WriteResult(index=2, id=3, ok=True, error=None),
    ]
    assert p.sent() == [
        [
            b"SKEG.VMSET",
            b"d",
            b"1",
            vec(1, 0, 0, 0),
            b"p1",
            b"2",
            vec(1, 2),
            b"",
            b"3",
            vec(0, 1, 0, 0),
            b"",
        ]
    ]


def test_vmset_with_a_reply_of_the_wrong_length_is_a_protocol_error() -> None:
    from skeg.errors import ProtocolError

    p = Peer(b"*1\r\n+OK\r\n")
    with pytest.raises(ProtocolError, match="2 items"):
        p.client.vmset("d", [(1, vec(1), None), (2, vec(1), None)])


def test_an_empty_payload_is_refused_in_vmset_because_it_reads_as_none() -> None:
    p = Peer()
    with pytest.raises(ValueError, match="empty payload"):
        p.client.vmset("d", [(1, vec(1), b"")])
    assert p.sent() == []


def test_an_empty_vset_payload_is_sent_and_none_sends_no_payload() -> None:
    p = Peer(b"+OK\r\n+OK\r\n")
    p.client.vset("d", 1, vec(1), payload=b"")
    p.client.vset("d", 1, vec(1))
    first, second = p.sent()
    assert first[-2:] == [b"PAYLOAD", b""]
    assert b"PAYLOAD" not in second


@pytest.mark.parametrize("bad", [True, -1, 1 << 64, 1.0])
def test_ids_are_u64_ints(bad: object) -> None:
    p = Peer()
    with pytest.raises((TypeError, ValueError)):
        p.client.vmset("d", [(bad, vec(1), None)])  # type: ignore[list-item]
    assert p.sent() == []


def test_vmset_of_nothing_sends_nothing() -> None:
    p = Peer()
    assert p.client.vmset("d", []) == []
    assert p.sent() == []


# ── session ──────────────────────────────────────────────────────────


def test_a_login_moves_the_session_token_and_a_refused_one_does_not() -> None:
    p = Peer(
        b"%1\r\n+server\r\n+skeg\r\n",
        b"-WRONGPASS invalid username-password pair or user is disabled.\r\n",
        b"%1\r\n+server\r\n+skeg\r\n",
    )
    t0 = p.client.session_token
    p.client.hello(3, auth=("alice", "pw"))
    t1 = p.client.session_token
    assert t1 != t0
    with pytest.raises(ServerError) as e:
        p.client.hello(3, auth=("alice", "bad"))
    assert e.value.prefix == "WRONGPASS"
    assert p.client.session_token == t1
    p.client.hello(3)
    assert p.client.session_token == t1, "HELLO without AUTH keeps the identity"


def test_an_operator_command_refused_is_a_server_error_not_a_parse_error() -> None:
    p = Peer(b"-ERR admin privileges required\r\n", b"+PONG\r\n")
    with pytest.raises(ServerError, match="admin privileges required"):
        p.client.skeg_stats()
    assert p.client.ping() == b"PONG"


# ── live ─────────────────────────────────────────────────────────────


@pytest.fixture
def c(resp_server: dict) -> RespClient:
    client = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    client.hello(3)
    yield client
    client.close()


def _fresh(c: RespClient, name: str) -> str:
    try:
        c.vindex_drop(name)
    except ServerError:
        pass
    return name


def test_live_create_info_vmset_vget_search(c: RespClient) -> None:
    name = _fresh(c, "py08_roundtrip")
    c.vindex_create(name, 4, l=64)
    info = c.vindex_info(name)
    assert (info.dim, info.kind, info.backend, info.persistence, info.l) == (
        4,
        "tq2",
        "disk",
        "durable",
        64,
    )
    out = c.vmset(
        name,
        [(1, vec(1, 0, 0, 0), b"p1"), (2, vec(1, 2), None), (3, vec(0, 1, 0, 0), None)],
    )
    assert [r.ok for r in out] == [True, False, True]
    assert "dim" in (out[1].error or "")
    assert c.vindex_info(name).count == 2
    assert c.vget(name, 1, dim=4) == vec(1, 0, 0, 0)
    assert c.vget(name, 2) is None
    hits = c.vsearch(name, vec(1, 0, 0, 0), k=1, with_payload=True)
    assert (hits[0].id, hits[0].payload) == (1, b"p1")
    c.vindex_drop(name)


def test_live_ifnotexists_is_a_no_op_when_equal_and_names_a_divergence(
    c: RespClient,
) -> None:
    name = _fresh(c, "py08_ine")
    c.vindex_create(name, 4, if_not_exists=True)
    c.vindex_create(name, 4, if_not_exists=True)
    with pytest.raises(ServerError, match="dim"):
        c.vindex_create(name, 8, if_not_exists=True)
    c.vindex_drop(name)


def test_live_flat_ephemeral(c: RespClient) -> None:
    name = _fresh(c, "py08_flat")
    c.vindex_create(name, 4, backend="flat", persistence="ephemeral")
    info = c.vindex_info(name)
    assert (info.backend, info.persistence) == ("flat", "ephemeral")
    c.vindex_drop(name)


def test_live_operator_commands_are_refused_without_the_admin_channel(
    c: RespClient,
) -> None:
    with pytest.raises(ServerError, match="admin privileges required"):
        c.skeg_stats()
    assert c.ping() == b"PONG"


def test_live_a_wrong_password_is_a_server_error_on_a_usable_connection(
    c: RespClient,
) -> None:
    t = c.session_token
    with pytest.raises(ServerError):
        c.hello(3, auth=("nobody", "nothing"))
    assert c.session_token == t
    assert c.ping() == b"PONG"


# ── native CREATE ────────────────────────────────────────────────────


def _native(version: int):
    from skeg.binary import BinaryClient

    ours, theirs = socket.socketpair()
    return BinaryClient(ours, version=version), theirs


def test_native_v2_carries_the_persistence_byte() -> None:
    from skeg import _wire as wire

    base = wire.encode_vindex_create_payload("x", 4, 1, 1)
    assert wire.encode_vindex_create_payload("x", 4, 1, 1, 1) == base + b"\x01"
    assert wire.encode_vindex_create_payload("x", 4, 1, 0, 0) == base[:-1] + b"\x00\x00"


@pytest.mark.parametrize(
    "version,kwargs,match",
    [
        (1, {"backend": "flat"}, "v1 creates durable disk"),
        (1, {"persistence": "durable"}, "v1 creates durable disk"),
        (2, {"backend": "flat"}, "ephemeral"),
        (2, {"persistence": "forever"}, "ephemeral or durable"),
    ],
)
def test_native_create_refuses_what_its_version_cannot_say(
    version: int, kwargs: dict, match: str
) -> None:
    c, peer = _native(version)
    with pytest.raises(ValueError, match=match):
        c.vindex_create("x", 4, **kwargs)
    peer.setblocking(False)
    with pytest.raises(BlockingIOError):
        peer.recv(1)


def test_info_pairs_of_odd_length_are_a_protocol_error() -> None:
    from skeg.errors import ProtocolError

    p = Peer(INFO2.replace(b"*30\r\n", b"*31\r\n", 1) + b"$5\r\nstray\r\n")
    with pytest.raises(ProtocolError, match="odd"):
        p.client.vindex_info("d")


def test_create_takes_no_metric() -> None:
    # 0.8's CREATE has no METRIC keyword: cosine is the metric, not an option.
    p = Peer()
    with pytest.raises(TypeError, match="metric"):
        p.client.vindex_create("docs", 4, metric="cosine")  # type: ignore[call-arg]
    assert p.sent() == []
