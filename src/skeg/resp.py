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

import socket
import struct
import threading
from collections.abc import Iterable
from types import TracebackType

from .binary import Hit
from .errors import NotConnected, ProtocolError, ServerError


class RespClient:
    """Synchronous RESP2/3 client.

    Connections start in RESP2 mode and are upgraded with `hello(3)`.
    Wire commands accept and return `bytes` (caller decides text vs binary).
    """

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._buf = b""
        self._lock = threading.Lock()
        self._closed = False
        self.version = 2

    @classmethod
    def connect(
        cls, host: str = "127.0.0.1", port: int = 6379, *, timeout: float = 5.0
    ) -> RespClient:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return cls(sock)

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

    def vindex_create(
        self, name: str, dim: int, *, backend: str = "flat", kind: str | None = None
    ) -> None:
        """`SKEG.VINDEX.CREATE name dim [kind] backend`.

        `kind` is one of f32 | int8 | binary | tq1 | tq2 | tq4. Omit it to
        take the server's default tier (tq2). `backend` is flat | disk.
        """
        parts = [b"SKEG.VINDEX.CREATE", name.encode(), str(dim).encode()]
        if kind is not None:
            parts.append(kind.encode())
        parts.append(backend.encode())
        reply = self._cmd(parts)
        if _as_bytes(reply) != b"OK":
            raise ProtocolError(f"unexpected VINDEX.CREATE reply: {reply!r}")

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
        """`SKEG.VSET name id vector [PAYLOAD blob]`."""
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

    def vmset(
        self,
        name: str,
        items: Iterable[tuple[int, bytes | Iterable[float], bytes | None]],
    ) -> int:
        """Bulk insert. Each item is `(id, vector, payload)`; payload may be
        None or empty for "no payload". Returns the number inserted."""
        parts = [b"SKEG.VMSET", name.encode()]
        for vec_id, vector, payload in items:
            parts += [str(vec_id).encode(), _pack_vector(vector), payload or b""]
        return int(self._cmd(parts))  # type: ignore[arg-type]

    def vdel(self, name: str, vec_id: int) -> int:
        """Returns 1 when the id was present, 0 otherwise."""
        return int(self._cmd([b"SKEG.VDEL", name.encode(), str(vec_id).encode()]))  # type: ignore[arg-type]

    def vsearch(
        self,
        name: str,
        query: bytes | Iterable[float],
        *,
        k: int = 10,
        l_search: int = 0,
        with_payload: bool = False,
        filter: str | None = None,
    ) -> list[Hit]:
        """`SKEG.VSEARCH name k l_search vector [WITHPAYLOAD] [FILTER expr]`.

        `l_search=0` means "use the index default". Returns hits ordered
        best-first; `hit.payload` is set only when `with_payload` is true.
        """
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
            parts += [b"FILTER", filter.encode()]
        reply = self._cmd(parts)
        if not isinstance(reply, list):
            raise ProtocolError(f"VSEARCH reply not an array: {reply!r}")
        # Flat [id, score, ...] pairs, or [id, score, payload, ...] triples.
        stride = 3 if with_payload else 2
        hits = []
        for i in range(0, len(reply), stride):
            payload = reply[i + 2] if with_payload else None
            hits.append(
                Hit(
                    id=int(_as_bytes(reply[i])),
                    score=float(_as_bytes(reply[i + 1])),
                    payload=bytes(payload)
                    if isinstance(payload, (bytes, bytearray))
                    else None,
                )
            )
        return hits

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

    def _cmd(self, parts: list[bytes]) -> object:
        if self._closed:
            raise NotConnected("client is closed")
        with self._lock:
            msg = self._encode(parts)
            try:
                self._sock.sendall(msg)
            except (OSError, ConnectionError) as e:
                raise ProtocolError(f"send failed: {e}") from e
            return self._read_reply()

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

    def _read_reply(self) -> object:
        line = self._readline()
        if not line:
            raise ProtocolError("empty reply line")
        kind, body = line[:1], line[1:]
        if kind == b"+":  # Simple string
            return body
        if kind == b":":  # Integer
            return int(body)
        if kind == b",":  # RESP3 Double
            return float(body)
        if kind == b"#":  # RESP3 Bool
            return body == b"t"
        if kind == b"-":  # Error
            raise ServerError(body.decode("utf-8", errors="replace"))
        if kind == b"$" or kind == b"=":  # Bulk / verbatim
            n = int(body)
            if n < 0:
                return None
            data = self._readexact(n)
            self._readexact(2)  # \r\n trailer
            return data
        if kind == b"_":  # RESP3 Null
            return None
        if kind == b"*":  # Array
            n = int(body)
            if n < 0:
                return None
            return [self._read_reply() for _ in range(n)]
        if kind == b"%":  # RESP3 Map - flatten to dict
            n = int(body)
            out: dict[bytes, object] = {}
            for _ in range(n):
                k = self._read_reply()
                v = self._read_reply()
                if isinstance(k, (bytes, bytearray)):
                    out[bytes(k)] = v
                else:
                    out[str(k).encode()] = v  # type: ignore[arg-type]
            return out
        if kind == b"~":  # RESP3 Set - return as list
            n = int(body)
            return [self._read_reply() for _ in range(n)]
        if kind == b">":  # RESP3 Push - read + return as list
            n = int(body)
            return [self._read_reply() for _ in range(n)]
        raise ProtocolError(f"unknown RESP prefix: {kind!r}")

    def _readline(self) -> bytes:
        while b"\r\n" not in self._buf:
            try:
                chunk = self._sock.recv(4096)
            except (OSError, ConnectionError) as e:
                raise ProtocolError(f"recv failed: {e}") from e
            if not chunk:
                raise ProtocolError("peer closed")
            self._buf += chunk
        line, _, rest = self._buf.partition(b"\r\n")
        self._buf = rest
        return line

    def _readexact(self, n: int) -> bytes:
        while len(self._buf) < n:
            try:
                chunk = self._sock.recv(max(4096, n - len(self._buf)))
            except (OSError, ConnectionError) as e:
                raise ProtocolError(f"recv failed: {e}") from e
            if not chunk:
                raise ProtocolError("peer closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out


def _pack_vector(v: bytes | Iterable[float]) -> bytes:
    """Vectors go on the wire as raw little-endian f32. Bytes pass through,
    so a caller holding a numpy buffer pays no conversion."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    values = [float(x) for x in v]
    return struct.pack(f"<{len(values)}f", *values)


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
