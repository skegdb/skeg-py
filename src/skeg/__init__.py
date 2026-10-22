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
on the server side. See README.md for the install paths (pure-Python
default, or `pip install 'skeg[fast]'` for the PyO3-backed binary
wheels).
"""

from __future__ import annotations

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
)
from .collection import Batch, Collection, Match, Refused, Unknown, Written
from .index import Index
from .resp import RespClient

# Backend selection: PyO3 if available (and not explicitly disabled),
# else pure-Python. Importing skeg.fast forces the native backend;
# importing skeg.pure forces the pure-Python backend.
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
) -> RespClient:
    """Open a RESP3 connection. **The recommended way into skeg.**

    RESP3 carries the whole command surface - KV, vectors with payloads
    and filters, bulk VMSET, tenancy, quotas, QoS. The native binary
    protocol behind `client()` is a smaller set on a different port.

    The connection is negotiated before it is handed back, so callers do
    not have to remember to send HELLO. Pass `protocol=2` to stay on
    RESP2, where RESP3-only reply types (doubles, maps) arrive in their
    downgraded form.
    """
    if protocol not in (2, 3):
        raise ValueError(f"protocol must be 2 or 3, got {protocol!r}")
    c = RespClient.connect(host, port, timeout=timeout)
    c.hello(protocol)
    return c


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
    "ServerError",
    "SkegError",
    "StaleDescriptor",
    "StaleSession",
    "Unknown",
    "UnmanagedIndex",
    "Unresolved",
    "Written",
    "VectorBackend",
    "VectorKind",
    "VectorKindV2",
    "client",
    "connect",
]

__version__ = "0.2.0"
