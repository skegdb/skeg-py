# skeg-py

Python client for [skeg](https://github.com/skegdb/skeg), an
SSD-primary KV+vector store designed for Personal AI Inference machines.

```sh
pip install skeg              # pure Python, no dependencies
```

**RESP3 is the supported protocol.** It carries the whole command
surface, and it is the one to reach for unless you have a specific
reason not to. The native binary client covers a smaller set of
operations and is kept for existing callers.

```python
import skeg

with skeg.connect() as c:  # RESP3 on 6379, HELLO already negotiated
    c.set(b"hello", b"world")
```

Two entry points, and they are not interchangeable:

| Call | Wire | Port | Surface |
| --- | --- | --- | --- |
| `skeg.connect()` | RESP3 | 6379 | Everything |
| `skeg.client()` | native binary | 7379 | KV + basic vectors |

## What's in the package

Two synchronous clients sharing one error hierarchy:

| Module | Wire | Server binary | Default port | Use case |
| --- | --- | --- | --- | --- |
| `skeg.RespClient` | RESP2/3 (Redis) | `skeg` (`--protocol resp3`) | 6379 | **Recommended.** Full surface: KV, vectors, tenancy, quotas. Also a drop-in for redis-cli / redis-py |
| `skeg.BinaryClient` | skeg-proto (native) | `skeg --protocol native` | 7379 | Lower framing overhead, smaller surface. No payloads, filters or tenancy |

What only RESP3 can do: vector payloads (`WITHPAYLOAD`), search filters,
`VMSET` bulk insert, index consolidation, and every tenancy, quota and
QoS command. The native protocol has no equivalent for any of them.

Two backends behind one selector (`skeg.client(...)`):

- **Pure Python**, the one the package ships.
- **PyO3 / Rust** (`skeg._native`, faster framing). It is not part of the
  0.8 package: the module lives in `rust/` and is built separately with
  maturin. When it is absent, `skeg.client` uses the pure backend.

The PyO3 path mirrors `BinaryClient`'s public API, so you can swap with
no code changes:

```python
import skeg

c = skeg.client(prefer_native=True)  # uses PyO3 if available
c = skeg.client(prefer_native=False)  # forces pure-Python
```

Both backends speak native protocol v1 and v2, including
`native_hello()`, `supports_kind()` and the TurboQuant kinds:

```python
import skeg
from skeg import _wire as wire

c = skeg.client(prefer_native=True, version=wire.VERSION_V2)
if c.supports_kind("tq2"):
    c.vindex_create("notes", dim=1024, kind="tq2", backend="disk")
```

`tests/test_backend_parity.py` compares the two surfaces and fails both
ways: when the compiled backend loses a method, and when a method listed
as missing comes back. So the two cannot drift apart quietly.

## Install

```sh
pip install skeg              # pure Python, no dependencies, Python 3.10+
```

The package and its source distribution are pure Python: installing
needs no Rust toolchain.

## Quick start

### KV

```python
import skeg

with skeg.connect("127.0.0.1", 6379) as c:
    c.set(b"hello", b"world")
    print(c.get(b"hello"))  # b"world"
    print(c.mget([b"hello", b"nope"]))  # [b"world", None]
    print(c.append(b"hello", b"!"))  # 6 - the new length
    print(c.incr(b"counter"))  # 1
    c.delete(b"hello")
```

### Vectors

```python
import skeg

with skeg.connect() as c:
    # A durable disk index with the default kind, tq2. A flat index
    # (f32 is flat only) must say it is ephemeral:
    #   c.vindex_create("scratch", dim=1024, kind="f32", backend="flat",
    #                   persistence="ephemeral")
    c.vindex_create("notes", dim=1024, if_not_exists=True)
    info = c.vindex_info("notes")  # effective dim, kind, backend, persistence, l, count
    c.vset("notes", 1, my_embedding_1024d)
    c.vset("notes", 2, another_embedding, payload=b"chapter-3")

    for hit in c.vsearch("notes", query_embedding, k=10):
        print(hit.id, hit.score)

    # Payloads come back only when asked for, and can be filtered on.
    for hit in c.vsearch(
        "notes", query_embedding, k=10, with_payload=True, filter="tenant=alice"
    ):
        print(hit.id, hit.score, hit.payload)
```

Bulk insert in one round trip, with one result per item:

```python
results = c.vmset("notes", [(1, vec_a, b"payload-a"), (2, vec_b, None)])
failed = [r for r in results if not r.ok]  # r.index, r.id, r.error
c.vindex_consolidate("notes")  # fold the disk delta into the graph
```

Many reads in pipelined windows, one outcome per request, in order (a
refused one is a `ServerError` value, an absent id `None`):

```python
vectors = c.get_many("notes", [1, 2, 3], dim=1024)
results = c.search_many("notes", [q1, q2], k=10)
outcomes = c.pipeline([[b"INCR", b"a"], [b"GET", b"b"]], max_commands=128)
```

A pipeline is not atomic. A window is sent only after every reply of the
previous one has been read; if a reply is lost, `OutcomeUnknown.completed`
holds the outcomes so far and nothing more is sent.

### Vectors (on-disk Vamana)

Build the index offline (one-shot), then point the client at the served
copy:

```sh
skeg-cli build --input embeddings.npy --output ./data --name notes
skeg --mode serve --data-dir ./data --tier pq:128:256
```

```python
# Same client code as above; the server handles the disk-backed index.
hits = c.vsearch("notes", query, k=10)
```

### Multi-tenant

```python
c.hello(3, auth=("alice", "hunter2"))
print(c.skeg_whoami())  # "tenant=<hex> mode=tenant-aware"
# All subsequent GET/SET are auto-scoped to alice's namespace.

c.subject_erase(b"user:42:")  # erase one data subject, returns a count
c.quota_set("alice", max_vectors=1_000_000, max_disk_bytes=None)  # None = unlimited
c.qos_set("alice", rate=500, burst=1000, max_concurrent=8)
c.reclaim()  # admin: physically free erased bytes
```

Erasure is logical: the bytes leave the disk on a later `reclaim()`.

### Native binary protocol

Smaller surface, less framing overhead. Two wire versions:

```python
from skeg import BinaryClient, VectorKindV2
from skeg import _wire as wire

# v1 (default): durable disk indexes of the int8 and binary kinds.
with BinaryClient.connect("127.0.0.1", 7379) as c:
    c.vindex_create("notes", dim=1024, kind="int8")

# v2: adds the TurboQuant kinds and capability negotiation.
with BinaryClient.connect("127.0.0.1", 7379, version=wire.VERSION_V2) as c:
    protocol_version, kind_mask = c.native_hello()
    if c.supports_kind("tq2"):
        c.vindex_create("notes", dim=1024, kind="tq2")
```

**Kind byte 3 means different things in the two versions**: PQ in v1,
TQ1 in v2. That collision is why v2 exists, and why `VectorKindV2` is a
separate enum from `VectorKind` rather than extra variants on it. A v1
connection asking for byte 3 is refused by the server rather than
silently given the wrong index.

## Testing

```sh
git clone https://github.com/skegdb/skeg-py
cd skeg-py
pip install -e '.[test]'
SKEG_SERVER_MANIFEST=/path/manifest.json pytest
```

The live tests run against one `skeg` binary, named by a manifest:

```json
{"schema": 1, "source_commit": "<40 hex>", "binary_path": "/abs/path/skeg",
 "binary_sha256": "<64 hex>", "source_dirty": false, "features": [],
 "platform": "aarch64-apple-darwin"}
```

A binary whose SHA-256 differs from the manifest's is refused. The same
binary is started under `--protocol resp3` and `--protocol native`, each on
a private directory and a free loopback port, and is ready only once it has
answered the protocol. The operator's `SKEG_*` environment is not passed to
it. Without a manifest the live tests skip; with `SKEG_REQUIRE_SERVER=1` a
missing manifest, a skipped live test, or a run in which no live test
passed is a failure. `SKEG_BIN` and `SKEG_RESP3_BIN` are no longer read.

### Conformance suite

Command coverage is not asserted by hand here. `tests/test_conformance_resp3.py`
and `tests/test_conformance_native.py` run the shared case files that
every skeg client is checked against, driving this SDK's public methods:

```sh
SKEG_CONFORMANCE_DIR=<skeg>/conformance \
SKEG_SERVER_MANIFEST=/path/manifest.json pytest
```

Without `SKEG_CONFORMANCE_DIR` those tests skip. Cases marked `wire_only`
are skipped by design: they are things a typed SDK cannot express - a
`GET` with no key, an unknown command - and the case files ship
standalone validators that cover them against the raw wire.

### Test-suite safety vs your data

**The pytest suite is designed for a server it owns.** It writes keys
under names like `doc:N`, `counter:N`, `sk-N`, and creates/drops
VINDEX entries prefixed with `pytst-`. If you ever override the
default fixture to point the suite at a server that already holds
real data:

- KV: keys with the names above will be overwritten or deleted.
- VINDEX: only entries that match the `pytst-` prefix are touched
  by the cleanup loop. Unrelated VINDEX are left alone.

In short: never point `pytest` at a server you can't afford to lose
KV state on. The pytest-spawned fixture is the safe default.

## Compatibility

- Python 3.10+; one pure-Python wheel (`py3-none-any`) for every
  platform.
- RESP2 and RESP3, and native protocol versions 1 and 2. All stable.

### Changes for skeg 0.8

- `RespClient.vindex_create` speaks the keyword form and defaults to a
  durable disk index; it used to default to flat. A flat index needs
  `persistence="ephemeral"`. `BinaryClient.vindex_create` defaults to disk
  too; v1 creates disk indexes only, v2 sends the persistence.
- `vmset` returns one `WriteResult` per item instead of a count.
- `vset` without a payload keeps the payload the id already had; an empty
  payload (`b""`) replaces it, leaving no metadata fields. `vmset` refuses
  an empty payload before sending, since VMSET reads it as none. A
  `Collection` write always replaces the metadata: without metadata the
  vector has none.
- `Collection.get(key, with_payload=True)` reads a row whole (`SKEG.VGET
  name id WITHPAYLOAD`): a `Row` with vector, payload, version and
  metadata from one observation, or None. It needs a server that
  announces `vget.withpayload` (`Unsupported` otherwise, nothing sent);
  an answer from another incarnation of the index raises
  `StaleDescriptor`. With a `deadline`, a `BACKPRESSURE [BUSY]` reply is
  read again until the deadline. `RespClient.vget_row` is the wire form.
- `MSET` across shards is refused by the server with `CROSSSLOT`, before
  any key is written.
- A reply that is late, cut off or malformed closes the connection and
  raises `OutcomeUnknown` (a `ProtocolError`): the command may have been
  applied, and is not retried. An error inside a reply no longer leaves
  the rest of it to be read by the next command.
- The PyO3 backend (`skeg._native`) is built against skeg-proto 0.1 and
  does not send 0.8's CREATE persistence. It is not shipped with 0.8;
  use the pure-Python clients (`skeg.client(prefer_native=False)` if a
  build of it is installed) until it is rebuilt on the 0.8 crates.
- `STATS` and `SHARDS` answer only an operator: `--admin-channel loopback`
  without `--tenant-auth`, the admin tenant with it.

## License

Apache-2.0. See [LICENSE](LICENSE).
