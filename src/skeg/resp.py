"""RESP2/3 client (port 6379 by default, Redis-compat wire).

Speaks what skeg-resp3 implements: HELLO, PING, ECHO, the KV verbs
(GET/SET/APPEND/DEL/EXISTS/MGET/MSET/INCR/DECR/INCRBY/DECRBY), SELECT,
and the SKEG.* namespace - admin (STATS, SHARDS, WHOAMI, AUTH), vector
(VINDEX.*, VSET, VMSET, VDEL, VSEARCH), and the multi-tenant erasure,
quota and QoS commands.

RESP3 is the supported application protocol for skeg; the native binary
client covers a smaller surface and is documented as legacy.

Designed as a drop-in for any redis-py user who wants to point at skeg
without changing their client code. We intentionally do NOT depend on
redis-py: the wire protocol is small enough to keep inline, the install
footprint stays at zero deps.

Usage:

    from skeg import RespClient
    with RespClient.connect("127.0.0.1", 6379) as c:
        c.hello(3)                          # upgrade to RESP3
        c.set(b"hello", b"world")
        print(c.get(b"hello"))              # b"world"

Multi-tenant:

    c.hello(3, auth=("alice", "hunter2"))   # HELLO 3 AUTH ...
    c.skeg_whoami()                          # report bound tenant
"""

from __future__ import annotations

import math
import re
import socket
import struct
import threading
import time
from collections.abc import Iterable
from types import TracebackType

from ._resp_codec import (
    _DOUBLE,
    INCOMPLETE,
    Decoder,
    ErrorReply,
    Limits,
    Push,
    first_error,
)
from .binary import Hit
from .filter import Filter
from .index import Index
from .types import IndexInfo, WriteResult
from .errors import (
    NotConnected,
    OutcomeUnknown,
    PipelineStopped,
    ProtocolError,
    ServerError,
    StaleSession,
)


def _is_login(parts: list[bytes]) -> bool:
    """HELLO with AUTH, SKEG.AUTH or AUTH: a command that may move identity."""
    if not parts or not isinstance(parts[0], (bytes, bytearray)):
        return False
    name = bytes(parts[0]).upper()
    if name in (b"AUTH", b"SKEG.AUTH"):
        return True
    return name == b"HELLO" and any(
        isinstance(p, (bytes, bytearray)) and bytes(p).upper() == b"AUTH"
        for p in parts[2:]
    )


class RespClient:
    """Synchronous RESP2/3 client.

    Connections start in RESP2 mode and are upgraded with `hello(3)`.
    Wire commands accept and return `bytes` (caller decides text vs binary).

    `timeout` is the deadline for each whole reply, across every recv; None
    waits forever. A reply that is late, cut off or not RESP raises
    `OutcomeUnknown` or `ProtocolError` and closes the connection: the
    command may have been applied, and is not retried. `limits` bounds what
    one reply may declare.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        timeout: float | None = 5.0,
        limits: Limits | None = None,
    ) -> None:
        self._sock = sock
        self._decoder = Decoder(limits)
        self._timeout = timeout
        self._lock = threading.Lock()
        self._closed = False
        self.version = 2
        #: Changes on every login the server accepts, and only then, before
        #: the connection lock is released. `bound()` checks it under that
        #: lock, so a bound command never goes out under a newer identity.
        self.session_token = 0

    @classmethod
    def connect(
        cls,
        host: str = "127.0.0.1",
        port: int = 6379,
        *,
        timeout: float | None = 5.0,
        limits: Limits | None = None,
    ) -> RespClient:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return cls(sock, timeout=timeout, limits=limits)

    def __enter__(self) -> RespClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass

    # ── high-level commands ─────────────────────────────────────────

    def hello(
        self,
        version: int = 3,
        *,
        auth: tuple[str, str] | None = None,
        client_name: str | None = None,
        setname: str | None = None,
    ) -> object:
        """`HELLO [version [AUTH user pass] [SETNAME name]]`.

        Returns the server's map/array of fields as a raw object
        (bytes/int leaves, list/dict containers).
        """
        parts = [b"HELLO", str(version).encode()]
        if auth is not None:
            user, password = auth
            parts += [b"AUTH", user.encode(), password.encode()]
        name = client_name if client_name is not None else setname
        if name is not None:
            parts += [b"SETNAME", name.encode()]
        reply = self._cmd(parts)
        # Track the negotiated version so future calls know how to
        # interpret replies that differ between RESP2/3 (e.g. Map vs
        # flat-Array). The client behaves identically in this minimal
        # implementation; the field is exposed for diagnostics.
        self.version = version
        return reply

    def ping(self, message: bytes | None = None) -> bytes:
        """PING [message]. Returns +PONG or the echoed message."""
        if message is None:
            return _as_bytes(self._cmd([b"PING"]))
        return _as_bytes(self._cmd([b"PING", message]))

    def echo(self, message: bytes) -> bytes:
        return _as_bytes(self._cmd([b"ECHO", message]))

    def get(self, key: bytes) -> bytes | None:
        reply = self._cmd([b"GET", key])
        if reply is None:
            return None
        return _as_bytes(reply)

    def set(self, key: bytes, value: bytes) -> None:
        reply = self._cmd([b"SET", key, value])
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected SET reply: {reply!r}")

    def delete(self, *keys: bytes) -> int:
        """DEL key [key ...]. Returns the number of keys actually deleted."""
        if not keys:
            raise ValueError("delete requires at least one key")
        parts: list[bytes] = [b"DEL"]
        parts.extend(keys)
        return int(self._cmd(parts))  # type: ignore[arg-type]

    def exists(self, *keys: bytes) -> int:
        if not keys:
            raise ValueError("exists requires at least one key")
        parts: list[bytes] = [b"EXISTS"]
        parts.extend(keys)
        return int(self._cmd(parts))  # type: ignore[arg-type]

    def mget(self, keys: Iterable[bytes]) -> list[bytes | None]:
        parts: list[bytes] = [b"MGET"]
        parts.extend(keys)
        reply = self._cmd(parts)
        if not isinstance(reply, list):
            raise ProtocolError(f"MGET reply not an array: {reply!r}")
        out: list[bytes | None] = []
        for item in reply:
            if item is None:
                out.append(None)
            else:
                out.append(_as_bytes(item))
        return out

    def append(self, key: bytes, value: bytes) -> int:
        """APPEND key value. Returns the value's new length in bytes."""
        return int(self._cmd([b"APPEND", key, value]))  # type: ignore[arg-type]

    def mset(self, pairs: dict[bytes, bytes]) -> None:
        parts: list[bytes] = [b"MSET"]
        for k, v in pairs.items():
            parts.append(k)
            parts.append(v)
        reply = self._cmd(parts)
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected MSET reply: {reply!r}")

    def incr(self, key: bytes) -> int:
        return int(self._cmd([b"INCR", key]))  # type: ignore[arg-type]

    def decr(self, key: bytes) -> int:
        return int(self._cmd([b"DECR", key]))  # type: ignore[arg-type]

    def incrby(self, key: bytes, delta: int) -> int:
        return int(self._cmd([b"INCRBY", key, str(delta).encode()]))  # type: ignore[arg-type]

    def decrby(self, key: bytes, delta: int) -> int:
        return int(self._cmd([b"DECRBY", key, str(delta).encode()]))  # type: ignore[arg-type]

    def select(self, db: int) -> None:
        """SELECT db. skeg only has DB 0; anything else is a server error."""
        reply = self._cmd([b"SELECT", str(db).encode()])
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected SELECT reply: {reply!r}")

    # ── SKEG.* namespace ────────────────────────────────────────────

    def skeg_stats(self) -> str:
        """Return the server's cache/stats summary as a UTF-8 string."""
        return _as_bytes(self._cmd([b"SKEG.STATS"])).decode("utf-8")

    def skeg_capabilities(self) -> dict[bytes, object]:
        """`SKEG.CAPABILITIES`: what this server offers (kinds and their
        constraints, wire versions, defaults), as the server's map."""
        reply = self._cmd([b"SKEG.CAPABILITIES"])
        if isinstance(reply, list):
            reply = dict(zip(reply[::2], reply[1::2]))
        if not isinstance(reply, dict):
            raise ProtocolError(f"SKEG.CAPABILITIES reply not a map: {reply!r}")
        return reply

    def skeg_whoami(self) -> str:
        """Return `tenant=<hex> mode=<single-tenant|tenant-aware>`."""
        return _as_bytes(self._cmd([b"SKEG.WHOAMI"])).decode("utf-8")

    def skeg_shards(self) -> str:
        """Per-shard breakdown, one `shard=N ...` line per shard."""
        return _as_bytes(self._cmd([b"SKEG.SHARDS"])).decode("utf-8")

    def skeg_auth(self, user: str, password: str) -> str:
        """SKEG.AUTH. Reserved by the server; use `hello(3, auth=...)`."""
        return _as_bytes(
            self._cmd([b"SKEG.AUTH", user.encode(), password.encode()])
        ).decode("utf-8")

    # ── vector ──────────────────────────────────────────────────────

    def index(self, name: str) -> Index:
        """A handle on index `name`: `info()` and `ensure(config)`."""
        return Index(self, name)

    def vindex_create(
        self,
        name: str,
        dim: int,
        *,
        kind: str = "tq2",
        backend: str = "disk",
        persistence: str | None = None,
        l: int | None = None,  # noqa: E741 - the server's keyword
        if_not_exists: bool = False,
    ) -> None:
        """`SKEG.VINDEX.CREATE name dim KIND k BACKEND b PERSISTENCE p [L n]
        [IFNOTEXISTS]`.

        A disk index is durable; `persistence` defaults to that. A flat index
        must say `persistence="ephemeral"`. `l` (disk only) is the search-list
        size; None takes the server's. The index scores cosine. With `if_not_exists`, an existing index
        with the same configuration is a no-op and a different one is a
        server error naming the first field that differs.
        """
        _check_count("dim", dim)
        if backend == "flat":
            if persistence is None:
                raise ValueError(
                    'a flat index needs persistence="ephemeral": it does not survive a restart'
                )
            if l is not None:
                raise ValueError(
                    "L applies to a disk index: a flat index walks no graph"
                )
        elif persistence is None:
            persistence = "durable"
        parts = [
            b"SKEG.VINDEX.CREATE",
            name.encode(),
            str(dim).encode(),
            b"KIND",
            kind.encode(),
            b"BACKEND",
            backend.encode(),
            b"PERSISTENCE",
            persistence.encode(),
        ]
        if l is not None:
            _check_count("l", l)
            parts += [b"L", str(l).encode()]
        if if_not_exists:
            parts.append(b"IFNOTEXISTS")
        reply = self._cmd(parts)
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected VINDEX.CREATE reply: {reply!r}")

    def vindex_info(self, name: str) -> IndexInfo:
        """`SKEG.VINDEX.INFO name`: the effective configuration, RESP2 or 3."""
        reply = self._cmd([b"SKEG.VINDEX.INFO", name.encode()])
        if isinstance(reply, list):
            if len(reply) % 2:
                raise ProtocolError(f"VINDEX.INFO pairs of odd length {len(reply)}")
            reply = dict(zip(reply[::2], reply[1::2]))
        if not isinstance(reply, dict):
            raise ProtocolError(f"VINDEX.INFO reply not a map: {reply!r}")
        fields = {_as_bytes(k).decode("utf-8", "replace"): v for k, v in reply.items()}

        def take(key: str, typ: type) -> object:
            if key not in fields:
                raise ProtocolError(f"VINDEX.INFO without {key!r}")
            v = fields.pop(key)
            if typ is str and isinstance(v, (bytes, bytearray)):
                return bytes(v).decode("utf-8", "replace")
            if typ is int and isinstance(v, int) and not isinstance(v, bool):
                return v
            raise ProtocolError(f"VINDEX.INFO {key!r} is not a {typ.__name__}: {v!r}")

        return IndexInfo(
            dim=take("dim", int),  # type: ignore[arg-type]
            kind=take("kind", str),  # type: ignore[arg-type]
            backend=take("backend", str),  # type: ignore[arg-type]
            persistence=take("persistence", str),  # type: ignore[arg-type]
            l=take("l", int),  # type: ignore[arg-type]
            count=take("count", int),  # type: ignore[arg-type]
            incarnation=take("incarnation", str),  # type: ignore[arg-type]
            extra=fields,
        )

    def vindex_drop(self, name: str) -> None:
        reply = self._cmd([b"SKEG.VINDEX.DROP", name.encode()])
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected VINDEX.DROP reply: {reply!r}")

    def vindex_consolidate(self, name: str) -> None:
        """Fold a disk index's streaming delta into its graph. No-op on flat."""
        reply = self._cmd([b"SKEG.VINDEX.CONSOLIDATE", name.encode()])
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected VINDEX.CONSOLIDATE reply: {reply!r}")

    def vindex_list(self) -> list[dict[str, str]]:
        """One dict per index: name, dim, kind, backend, n_vectors."""
        body = _as_bytes(self._cmd([b"SKEG.VINDEX.LIST"])).decode("utf-8")
        rows = []
        for line in body.splitlines():
            if not line.strip():
                continue
            rows.append(
                dict(field.split("=", 1) for field in line.split(" ") if "=" in field)
            )
        return rows

    def vset(
        self,
        name: str,
        vec_id: int,
        vector: bytes | Iterable[float],
        *,
        payload: bytes | None = None,
    ) -> None:
        """`SKEG.VSET name id vector [PAYLOAD blob]`.

        `payload` None sends no PAYLOAD, and the server keeps the payload the
        id already had. `b""` stores an empty payload, replacing the old one:
        the id then has no metadata fields, and a payload read answers an
        empty blob, not "none"."""
        _check_id(vec_id)
        parts = [
            b"SKEG.VSET",
            name.encode(),
            str(vec_id).encode(),
            _pack_vector(vector),
        ]
        if payload is not None:
            parts += [b"PAYLOAD", payload]
        reply = self._cmd(parts)
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected VSET reply: {reply!r}")

    def vget(self, name: str, vec_id: int, *, dim: int | None = None) -> bytes | None:
        """`SKEG.VGET name id`: the stored vector as little-endian f32 bytes,
        or None when the id is absent. The payload is not returned."""
        _check_id(vec_id)
        return _vector(
            self._cmd([b"SKEG.VGET", name.encode(), str(vec_id).encode()]), dim
        )

    def vget_row(
        self, name: str, vec_id: int
    ) -> tuple[bytes | None, bytes | None, int | None, str | None]:
        """`SKEG.VGET name id WITHPAYLOAD`: (vector, payload, version,
        incarnation) from one observation. Without a live row the first
        three are None; the payload is None when none is stored and b""
        when an empty one is. Send it only to a server that announces the
        feature `vget.withpayload`."""
        _check_id(vec_id)
        return _row(
            self._cmd(
                [b"SKEG.VGET", name.encode(), str(vec_id).encode(), b"WITHPAYLOAD"]
            )
        )

    def vmset(
        self,
        name: str,
        items: Iterable[tuple[int, bytes | Iterable[float], bytes | None]],
    ) -> list[WriteResult]:
        """`SKEG.VMSET`: one `(id, vector, payload)` per item, payload None for
        none. Returns one result per item, in order; a refused item does not
        refuse the others.

        An empty payload is refused before sending: on the 0.8 wire an empty
        payload in VMSET means "no payload", so it could not be told apart.
        """
        parts = [b"SKEG.VMSET", name.encode()]
        ids = []
        for vec_id, vector, payload in items:
            _check_id(vec_id)
            if payload is not None:
                _check_payload(payload)
            ids.append(vec_id)
            parts += [str(vec_id).encode(), _pack_vector(vector), payload or b""]
        if not ids:
            return []
        reply = self._call(parts)
        if isinstance(reply, ErrorReply):
            raise ServerError(reply.message)
        if not isinstance(reply, list) or len(reply) != len(ids):
            raise ProtocolError(f"VMSET of {len(ids)} items answered {reply!r}")
        out = []
        for i, (vec_id, r) in enumerate(zip(ids, reply)):
            if isinstance(r, ErrorReply):
                out.append(WriteResult(index=i, id=vec_id, ok=False, error=r.message))
            elif _as_bytes(r) == b"OK":
                out.append(WriteResult(index=i, id=vec_id, ok=True, error=None))
            else:
                raise ProtocolError(f"VMSET item {i} answered {r!r}")
        return out

    def vdel(self, name: str, vec_id: int) -> int:
        """Returns 1 when the id was present, 0 otherwise. Any other reply
        raises `ProtocolError`: the delete was sent, its outcome is unknown."""
        _check_id(vec_id)
        reply = self._cmd([b"SKEG.VDEL", name.encode(), str(vec_id).encode()])
        if type(reply) is not int or reply not in (0, 1):
            raise ProtocolError(f"VDEL answered {reply!r}, not the integer 0 or 1")
        return reply

    def vsearch(
        self,
        name: str,
        query: bytes | Iterable[float],
        *,
        k: int = 10,
        l_search: int = 0,
        with_payload: bool = False,
        filter: str | Filter | None = None,
    ) -> list[Hit]:
        """`SKEG.VSEARCH name k l_search vector [WITHPAYLOAD] [FILTER expr]`.

        `l_search=0` means "use the index default". Returns hits ordered
        best-first; `hit.payload` is set only when `with_payload` is true.
        """
        parts = _vsearch_parts(name, query, k, l_search, with_payload, filter)
        return _hits(self._cmd(parts), with_payload)

    # ── erasure, quota, QoS (multi-tenant deployments) ──────────────

    def subject_erase(self, prefix: bytes) -> int:
        """Erase every key of the calling tenant under `prefix`. Logical
        delete; the bytes leave disk on a later `reclaim()`."""
        return int(self._cmd([b"SKEG.SUBJECT.ERASE", prefix]))  # type: ignore[arg-type]

    def tenant_erase(self, tenant: str) -> tuple[int, int]:
        """Admin. Erase a tenant's data. Returns (vindexes, keys)."""
        reply = self._cmd([b"SKEG.TENANT.ERASE", tenant.encode()])
        return _int_tuple(reply, 2, "TENANT.ERASE")  # type: ignore[return-value]

    def tenant_delete(self, tenant: str) -> tuple[int, int, int]:
        """Admin. Erase data *and* remove the identity. Returns
        (vindexes, keys, logins_removed)."""
        reply = self._cmd([b"SKEG.TENANT.DELETE", tenant.encode()])
        return _int_tuple(reply, 3, "TENANT.DELETE")  # type: ignore[return-value]

    def reclaim(self) -> int:
        """Admin. Physically reclaim dead bytes. Returns bytes freed."""
        return int(self._cmd([b"SKEG.RECLAIM"]))  # type: ignore[arg-type]

    def quota_set(
        self, tenant: str, max_vectors: int | None, max_disk_bytes: int | None
    ) -> None:
        """Admin. `None` means unlimited."""
        reply = self._cmd(
            [
                b"SKEG.QUOTA.SET",
                tenant.encode(),
                _limit(max_vectors),
                _limit(max_disk_bytes),
            ]
        )
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected QUOTA.SET reply: {reply!r}")

    def quota_get(self, tenant: str) -> tuple[int | None, int | None]:
        """Admin. Returns (max_vectors, max_disk_bytes); None = unlimited."""
        reply = self._cmd([b"SKEG.QUOTA.GET", tenant.encode()])
        return _limit_tuple(reply, 2, "QUOTA.GET")  # type: ignore[return-value]

    def qos_set(
        self,
        tenant: str,
        rate: int | None,
        burst: int | None,
        max_concurrent: int | None,
    ) -> None:
        """Admin. `None` means unlimited."""
        reply = self._cmd(
            [
                b"SKEG.QOS.SET",
                tenant.encode(),
                _limit(rate),
                _limit(burst),
                _limit(max_concurrent),
            ]
        )
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected QOS.SET reply: {reply!r}")

    def qos_get(self, tenant: str) -> tuple[int | None, int | None, int | None]:
        """Admin. Returns (rate, burst, max_concurrent); None = unlimited."""
        reply = self._cmd([b"SKEG.QOS.GET", tenant.encode()])
        return _limit_tuple(reply, 3, "QOS.GET")  # type: ignore[return-value]

    # ── transport ───────────────────────────────────────────────────

    def bound(self, token: int | None = None) -> Bound:
        """A view of this client that sends only while the session token is
        `token` (default: the current one), and raises `StaleSession`
        otherwise. The check and the send share the connection lock."""
        return Bound(self, self.session_token if token is None else token)

    def _cmd(self, parts: list[bytes], expect: int | None = None) -> object:
        """Send one command, read its whole reply, raise its first error."""
        reply = self._call(parts, expect)
        err = first_error(reply)
        if err is not None:
            raise ServerError(err.message)
        return reply

    def _call(self, parts: list[bytes], expect: int | None = None) -> object:
        """Send one command and return its whole reply, errors as values."""
        what = parts[0].decode("ascii", "replace") if parts else "command"
        data = self._encode(parts)
        with self._lock:
            self._check_token(expect)
            try:
                self._send(data, what)
                reply = self._read_reply(what)
            except BaseException:
                self.close()  # a reply may be left half read
                raise
            if _is_login(parts) and first_error(reply) is None:
                self.session_token += 1
            return reply

    def _check_token(self, expect: int | None) -> None:
        if expect is not None and expect != self.session_token:
            raise StaleSession(
                f"session token is {self.session_token}, this view holds {expect}: "
                "the connection logged in as someone else since"
            )

    def pipeline(
        self,
        commands: Iterable[list[bytes]],
        *,
        max_commands: int = 128,
        max_bytes: int = 4 * 1024 * 1024,
        expect: int | None = None,
    ) -> list[object]:
        """Send commands in windows and return one outcome per command, in
        order: the reply, or a `ServerError` value for a refused command.

        A window holds at most `max_commands` commands and `max_bytes`
        encoded bytes (always at least one command); the next window is sent
        only once every reply of the last has been read. Not atomic: each
        command stands alone. A late, cut-off or malformed reply raises
        `OutcomeUnknown` with the outcomes completed so far, sends nothing
        more, and closes the connection. A command that does not encode, or
        an iterable that raises, ends it with `PipelineStopped` once the
        commands admitted before it are answered; the connection stays usable.
        """
        _check_count("max_commands", max_commands)
        _check_count("max_bytes", max_bytes)
        out: list[object] = []
        pending: bytes | None = None
        stop: Exception | None = None
        it = iter(commands)
        with self._lock:
            self._check_token(expect)
            while True:
                window: list[bytes] = []
                size = 0
                if pending is not None:
                    window.append(pending)
                    size = len(pending)
                    pending = None
                try:
                    for parts in it:
                        if _is_login(parts):
                            raise ValueError(
                                "a login cannot go in a pipeline: the commands "
                                "after it would run under the new identity"
                            )
                        data = self._encode(parts)
                        if window and (
                            len(window) >= max_commands or size + len(data) > max_bytes
                        ):
                            pending = data
                            break
                        window.append(data)
                        size += len(data)
                except Exception as e:
                    stop = e  # the window admitted so far still goes out
                if not window and stop is None:
                    return out
                try:
                    self._send(b"".join(window), "pipeline")
                    for _ in window:
                        reply = self._read_reply("pipeline")
                        err = first_error(reply)
                        out.append(
                            ServerError(err.message) if err is not None else reply
                        )
                except ProtocolError as e:
                    raise OutcomeUnknown(
                        str(e), completed=out, unknown_from=len(out)
                    ) from e
                except BaseException:
                    self.close()  # a reply may be left half read
                    raise
                if stop is not None:
                    raise PipelineStopped(
                        f"pipeline stopped at command {len(out)}: {stop}",
                        completed=out,
                        stopped_at=len(out),
                    ) from stop

    def get_many(
        self,
        name: str,
        ids: Iterable[int],
        *,
        dim: int | None = None,
        window: int = 128,
    ) -> list[bytes | None | ServerError]:
        """`vget` for each id, pipelined: one outcome per id, in order."""
        ids = list(ids)
        for vec_id in ids:
            _check_id(vec_id)
        cmds = ([b"SKEG.VGET", name.encode(), str(i).encode()] for i in ids)
        return [
            r if isinstance(r, ServerError) else _vector(r, dim)
            for r in self.pipeline(cmds, max_commands=window)
        ]

    def search_many(
        self,
        name: str,
        queries: Iterable[bytes | Iterable[float]],
        *,
        k: int = 10,
        l_search: int = 0,
        with_payload: bool = False,
        filter: str | Filter | None = None,
        window: int = 32,
    ) -> list[list[Hit] | ServerError]:
        """`vsearch` for each query, pipelined: one outcome per query, in order."""
        cmds = [
            _vsearch_parts(name, q, k, l_search, with_payload, filter) for q in queries
        ]
        return [
            r if isinstance(r, ServerError) else _hits(r, with_payload)
            for r in self.pipeline(cmds, max_commands=window)
        ]

    def _send(self, data: bytes, what: str) -> None:
        if self._closed:
            raise NotConnected("client is closed")
        try:
            self._sock.settimeout(self._timeout)
            self._sock.sendall(data)
        except OSError as e:
            self.close()
            raise OutcomeUnknown(
                f"{what}: send failed, may have been applied: {e}"
            ) from e

    def _read_reply(self, what: str) -> object:
        """One whole reply, within one deadline across every recv."""
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            try:
                reply = self._decoder.decode_one()
            except ProtocolError as e:
                self.close()
                raise OutcomeUnknown(f"{what}: malformed reply: {e}") from e
            if isinstance(reply, Push):
                continue  # out of band: not this command's reply
            if reply is not INCOMPLETE:
                return reply
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0:
                    self.close()
                    raise OutcomeUnknown(
                        f"{what}: no complete reply within {self._timeout}s"
                    )
                self._sock.settimeout(left)
            try:
                chunk = self._sock.recv(65536)
            except TimeoutError:
                self.close()
                raise OutcomeUnknown(
                    f"{what}: no complete reply within {self._timeout}s"
                ) from None
            except OSError as e:
                self.close()
                raise OutcomeUnknown(f"{what}: recv failed: {e}") from e
            if not chunk:
                self.close()
                raise OutcomeUnknown(
                    f"{what}: connection closed before the reply was complete"
                )
            self._decoder.feed(chunk)

    @staticmethod
    def _encode(parts: list[bytes]) -> bytes:
        # Inline array encoding to avoid building a bytes object per part.
        head = f"*{len(parts)}\r\n".encode()
        body = bytearray()
        for p in parts:
            body += f"${len(p)}\r\n".encode()
            body += p
            body += b"\r\n"
        return head + bytes(body)


def _vector(reply: object, dim: int | None) -> bytes | None:
    """A VGET reply: little-endian f32 bytes, or None for an absent id."""
    if reply is None:
        return None
    if not isinstance(reply, (bytes, bytearray)):
        raise ProtocolError(f"VGET reply not a bulk string: {reply!r}")
    data = bytes(reply)
    if not data:
        raise ProtocolError("VGET returned an empty vector")
    if len(data) % 4:
        raise ProtocolError(f"VGET returned {len(data)} bytes, not a multiple of 4")
    if dim is not None and len(data) != 4 * dim:
        raise ProtocolError(
            f"VGET returned {len(data) // 4} floats, index has dim {dim}"
        )
    return data


_INCARNATION = re.compile(rb"[0-9a-f]{32}")


def _row(
    reply: object,
) -> tuple[bytes | None, bytes | None, int | None, str | None]:
    """A VGET WITHPAYLOAD reply, checked field by field: a bulk or Null
    each, a vector with its version or neither, no payload without a row,
    the version a decimal u64, the incarnation 32 lowercase hex digits."""
    if not isinstance(reply, list) or len(reply) != 4:
        raise ProtocolError(f"VGET WITHPAYLOAD reply not an array of 4: {reply!r}")
    for x in reply:
        if x is not None and not isinstance(x, (bytes, bytearray)):
            raise ProtocolError(f"VGET WITHPAYLOAD field not a bulk: {x!r}")
    vector = _vector(reply[0], None)
    payload = None if reply[1] is None else bytes(reply[1])
    v, inc = reply[2], reply[3]
    if (vector is None) != (v is None) or (vector is None and payload is not None):
        raise ProtocolError(f"VGET WITHPAYLOAD fields do not make one row: {reply!r}")
    version = None
    if v is not None:
        if not _U64_TEXT.fullmatch(v) or int(v) >= 1 << 64:
            raise ProtocolError(f"VGET WITHPAYLOAD version not a u64: {v!r}")
        version = int(v)
    if inc is not None and not _INCARNATION.fullmatch(inc):
        raise ProtocolError(f"VGET WITHPAYLOAD incarnation not 32 hex digits: {inc!r}")
    return vector, payload, version, None if inc is None else bytes(inc).decode()


def _vsearch_parts(
    name: str,
    query: bytes | Iterable[float],
    k: int,
    l_search: int,
    with_payload: bool,
    filter: str | Filter | None,
) -> list[bytes]:
    parts = [
        b"SKEG.VSEARCH",
        name.encode(),
        str(k).encode(),
        str(l_search).encode(),
        _pack_vector(query),
    ]
    if with_payload:
        parts.append(b"WITHPAYLOAD")
    if filter is not None:
        parts += [b"FILTER", str(filter).encode()]
    return parts


def _hits(reply: object, with_payload: bool) -> list[Hit]:
    """A VSEARCH reply: flat [id, score, ...] pairs, or triples with payload."""
    if not isinstance(reply, list):
        raise ProtocolError(f"VSEARCH reply not an array: {reply!r}")
    stride = 3 if with_payload else 2
    if len(reply) % stride:
        raise ProtocolError(
            f"VSEARCH reply of {len(reply)} items, not a multiple of {stride}"
        )
    hits = []
    for i in range(0, len(reply), stride):
        payload = reply[i + 2] if with_payload else None
        if payload is not None and not isinstance(payload, (bytes, bytearray)):
            raise ProtocolError(f"VSEARCH hit payload not bulk or null: {payload!r}")
        hits.append(
            Hit(
                id=_hit_id(reply[i]),
                score=_hit_score(reply[i + 1]),
                payload=None if payload is None else bytes(payload),
            )
        )
    return hits


_U64_TEXT = re.compile(rb"0|[1-9][0-9]{0,19}")


def _hit_id(v: object) -> int:
    """A bulk of decimal digits in u64, parsed as int: exact, no float."""
    if isinstance(v, (bytes, bytearray)) and _U64_TEXT.fullmatch(v):
        i = int(v)
        if i < 1 << 64:
            return i
    raise ProtocolError(f"VSEARCH hit id not a u64 bulk: {v!r}")


def _hit_score(v: object) -> float:
    """A finite double: RESP3 sends a double, RESP2 its text."""
    if isinstance(v, (bytes, bytearray)) and _DOUBLE.fullmatch(v):
        v = float(v)
    if type(v) is float and math.isfinite(v):
        return v
    raise ProtocolError(f"VSEARCH hit score not a finite double: {v!r}")


def _pack_vector(v: bytes | Iterable[float]) -> bytes:
    """Vectors go on the wire as raw little-endian f32. Bytes pass through,
    so a caller holding a numpy buffer pays no conversion."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    values = [float(x) for x in v]
    return struct.pack(f"<{len(values)}f", *values)


def _check_count(what: str, v: object) -> None:
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"{what} must be an int, not {type(v).__name__}")
    if v < 1:
        raise ValueError(f"{what} must be at least 1, got {v}")


def _check_id(v: object) -> None:
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"vector id must be an int, not {type(v).__name__}")
    if not 0 <= v < 1 << 64:
        raise ValueError(f"vector id {v} is outside u64")


def _check_payload(p: bytes) -> None:
    if not p:
        raise ValueError(
            "empty payload: VMSET reads it as no payload; pass None for none"
        )


def _limit(v: int | None) -> bytes:
    """Quota/QoS fields: `*` is the wire spelling of "unlimited"."""
    return b"*" if v is None else str(v).encode()


def _int_tuple(reply: object, n: int, cmd: str) -> tuple[int, ...]:
    if not isinstance(reply, list) or len(reply) != n:
        raise ProtocolError(f"{cmd} reply not a {n}-element array: {reply!r}")
    return tuple(int(_as_bytes(x)) for x in reply)


def _limit_tuple(reply: object, n: int, cmd: str) -> tuple[int | None, ...]:
    if not isinstance(reply, list) or len(reply) != n:
        raise ProtocolError(f"{cmd} reply not a {n}-element array: {reply!r}")
    return tuple(None if _as_bytes(x) == b"*" else int(_as_bytes(x)) for x in reply)


def _as_bytes(obj: object) -> bytes:
    """Coerce a RESP reply leaf to bytes. Integers/floats become decimal."""
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    if isinstance(obj, str):
        return obj.encode("utf-8")
    if isinstance(obj, (int, float)):
        return str(obj).encode()
    if obj is None:
        return b""
    raise TypeError(f"cannot coerce {type(obj).__name__} to bytes")


class Bound:
    """A `RespClient` view whose every command carries the session token it
    was made with. Same methods as the client; `close` is the client's."""

    def __init__(self, client: RespClient, token: int) -> None:
        self._client = client
        self.token = token

    def _cmd(self, parts: list[bytes], expect: int | None = None) -> object:
        return self._client._cmd(parts, self.token)

    def _call(self, parts: list[bytes], expect: int | None = None) -> object:
        return self._client._call(parts, self.token)

    def pipeline(self, commands: Iterable[list[bytes]], **kw: object) -> list[object]:
        kw["expect"] = self.token
        return self._client.pipeline(commands, **kw)  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> object:
        # Client methods run with self as the view, so their _cmd and
        # pipeline calls carry the token; plain attributes are the client's.
        attr = getattr(RespClient, name, None)
        if callable(attr) and not isinstance(attr, (staticmethod, classmethod)):
            return attr.__get__(self)
        return getattr(self._client, name)
