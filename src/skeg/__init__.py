"""skeg-py: Python client for skeg.

Start here:

    import skeg
    with skeg.connect() as c:            # RESP3, port 6379
        c.set(b"hello", b"world")
        c.vindex_create("notes", dim=1024)   # kind defaults to tq2
        c.vset("notes", 1, embedding, payload=b"chapter-3")
        for hit in c.vsearch("notes", query, k=10, with_payload=True):
            print(hit.id, hit.score, hit.payload)

RESP3 carries the full command surface. The native binary protocol is a
smaller set on port 7379, reachable when you want its lower framing
overhead:

    from skeg import RespClient      # RESP2/3 wire (port 6379), what connect() returns
    from skeg import BinaryClient    # native binary protocol (port 7379)
    from skeg import client          # binary protocol, PyO3 backend if installed

Wire formats (skeg binary protocol v1 and the RESP3 subset) are frozen
on the server side. The package is pure Python; the PyO3 backend
(`skeg._native`) is built separately and is not part of 0.8.
"""

from __future__ import annotations

import errno
import os
import stat

from . import _wire
from .binary import BinaryClient, Hit, VectorBackend, VectorKind, VectorKindV2
from .config import Backend, IndexConfig, Kind, Metric, Persistence
from .errors import (
    ConfigMismatch,
    DescriptorCorrupt,
    IdSpaceExhausted,
    IncompleteCollection,
    MappingCorrupt,
    MappingIncomplete,
    NotConnected,
    NotSent,
    OutcomeUnknown,
    PipelineStopped,
    ProtocolError,
    ServerError,
    SkegError,
    StaleDescriptor,
    StaleSession,
    UnmanagedIndex,
    Unresolved,
    Unsupported,
)
from .collection import Batch, Collection, Match, Refused, Row, Unknown, Written
from .index import Index
from .resp import RespClient

# Backend selection for `client`: PyO3 if a build of it is installed and
# `prefer_native` holds, else pure Python.
try:
    from ._native import BinaryClient as _NativeBinary  # type: ignore

    _HAS_NATIVE = True
except ImportError:
    _HAS_NATIVE = False


def connect(
    host: str = "127.0.0.1",
    port: int = 6379,
    *,
    timeout: float = 5.0,
    protocol: int = 3,
    user: str | None = None,
    password: str | None = None,
    password_file: str | os.PathLike[str] | None = None,
) -> RespClient:
    """Open a RESP3 connection. **The recommended way into skeg.**

    RESP3 carries the whole command surface - KV, vectors with payloads
    and filters, bulk VMSET, tenancy, quotas, QoS. The native binary
    protocol behind `client()` is a smaller set on a different port.

    The connection is negotiated before it is handed back, so callers do
    not have to remember to send HELLO. Pass `protocol=2` to stay on
    RESP2, where RESP3-only reply types (doubles, maps) arrive in their
    downgraded form.

    Credentials log in with HELLO AUTH: `user` with `password` or
    `password_file`. Without arguments, the CLI's `SKEG_CLIENT__USER` and
    `SKEG_CLIENT__PASSWORD_FILE` are read. A password file follows the
    CLI's rules: a regular file, not a symlink, no group or other
    permission, at most 64 KiB, one trailing newline dropped, not empty.
    A refused login closes the connection; no message carries the password.
    """
    if protocol not in (2, 3):
        raise ValueError(f"protocol must be 2 or 3, got {protocol!r}")
    auth = _credentials(user, password, password_file)
    c = RespClient.connect(host, port, timeout=timeout)
    try:
        c.hello(protocol, auth=auth)
    except BaseException:
        c.close()
        raise
    return c


_SECRET_MAX = 64 * 1024


def _credentials(
    user: str | None, password: str | None, password_file: object
) -> tuple[str, str] | None:
    if user is None and password is None and password_file is None:
        user = os.environ.get("SKEG_CLIENT__USER")
        password_file = os.environ.get("SKEG_CLIENT__PASSWORD_FILE")
    if password is not None and password_file is not None:
        raise ValueError("pass password or password_file, not both")
    if password_file is not None:
        password = _read_secret(os.fspath(password_file))  # type: ignore[arg-type]
    if user is None and password is None:
        return None
    if not user:
        raise ValueError("a password needs a user")
    if not password:
        raise ValueError(f"user {user!r} needs a password or a password_file")
    return user, password


def _read_secret(path: str) -> str:
    """The CLI's password file rules, checked on the opened descriptor."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ValueError(f"password file {path}: a symlink") from None
        raise ValueError(f"password file {path}: {e.strerror}") from None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"password file {path}: not a regular file")
        if st.st_mode & 0o077:
            raise ValueError(
                f"password file {path}: readable by group or others "
                f"(mode {stat.S_IMODE(st.st_mode):o}); chmod 600"
            )
        raw = f.read(_SECRET_MAX + 1)
    if len(raw) > _SECRET_MAX:
        raise ValueError(f"password file {path}: over 64 KiB")
    if raw.endswith(b"\n"):
        raw = raw[:-1]
    if not raw:
        raise ValueError(f"password file {path}: empty")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"password file {path}: not UTF-8") from None


def client(
    addr: str = "127.0.0.1",
    port: int = 7379,
    *,
    prefer_native: bool = True,
    version: int = _wire.VERSION_V1,
) -> BinaryClient:
    """Open a **binary-protocol** connection with the best available backend.

    This is the narrower door: the native wire has no payloads, no search
    filters and no tenancy commands. For those - and for anything new -
    use `skeg.connect()`, which speaks RESP3.

    Reach for this one when you want the native wire specifically, e.g.
    for its lower framing overhead on a hot KV path.

    `prefer_native=False` forces the pure-Python implementation even when
    the PyO3 backend is available (useful for benchmarks and to compare
    the two paths under the same workload).

    `version` picks the native frame version; both backends support v1
    (the default) and v2. v2 is required for the TurboQuant kinds and for
    `native_hello()`.
    """
    if prefer_native and _HAS_NATIVE:
        return _NativeBinary.connect(addr, port, version=version)  # type: ignore[no-any-return]
    return BinaryClient.connect(addr, port, version=version)


__all__ = [
    "Backend",
    "Batch",
    "BinaryClient",
    "Collection",
    "ConfigMismatch",
    "DescriptorCorrupt",
    "Hit",
    "IdSpaceExhausted",
    "IncompleteCollection",
    "Index",
    "IndexConfig",
    "Kind",
    "MappingCorrupt",
    "MappingIncomplete",
    "Match",
    "Metric",
    "Persistence",
    "NotConnected",
    "NotSent",
    "OutcomeUnknown",
    "PipelineStopped",
    "Refused",
    "ProtocolError",
    "RespClient",
    "Row",
    "ServerError",
    "SkegError",
    "StaleDescriptor",
    "StaleSession",
    "Unknown",
    "UnmanagedIndex",
    "Unresolved",
    "Unsupported",
    "Written",
    "VectorBackend",
    "VectorKind",
    "VectorKindV2",
    "client",
    "connect",
]

__version__ = "0.3.0"
