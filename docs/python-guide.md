# Skeg Python client guide

Synchronous Python client for [Skeg](https://github.com/skegdb/skeg), a
vector database and key-value store. Use `skeg.connect()` for RESP3 access
to keys, vectors, payloads and filters.

## Install

The examples use Python 3.10 or later, the `skeg` Python package 0.3.0 and
a Skeg 0.8 server. The Python package has no runtime dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install skeg==0.3.0
```

## Run a vector search

In one terminal, start a local RESP server on a fresh store. This example
uses loopback access and requires no login. Use a different port if 6379
is already in use, and pass that port to `skeg.connect()` below.

```sh
data_dir=$(mktemp -d "${TMPDIR:-/tmp}/skeg-python.XXXXXX")
printf 'Example store: %s\n' "$data_dir"
SKEG_SHARDS=1 skeg --data-dir "$data_dir" --addr 127.0.0.1:6379 --protocol resp3
```

In a second terminal, activate the virtual environment and run the
following Python code. It creates a durable index, stores two vectors
with payloads and searches for the closest vector.

```python
import skeg

with skeg.connect("127.0.0.1", 6379) as client:
    client.vindex_create("notes", dim=8, if_not_exists=True)
    client.vset("notes", 1, [1.0, 0.0] + [0.0] * 6, payload=b"installation")
    client.vset("notes", 2, [0.0, 1.0] + [0.0] * 6, payload=b"configuration")

    hits = client.vsearch("notes", [1.0, 0.0] + [0.0] * 6, k=1, with_payload=True)
    print(hits[0].id, hits[0].payload)
```

The output is `1 b'installation'`. Stop the server with Ctrl+C when you
are done. The scratch directory holds the example store and can be removed
after the server exits.

## Choose a client

| Entry point | Wire | Server command | Default port | Use case |
| --- | --- | --- | --- | --- |
| `skeg.connect()` | RESP3 by default | `skeg --protocol resp3` | 6379 | Keys, vectors, payloads, filters and tenant operations |
| `skeg.client()` | Native binary | `skeg --protocol native` | 7379 | Keys and basic vector operations |

Use the RESP client for bulk vector writes (`VMSET`), index consolidation,
quotas and QoS.

## More examples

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

### Batch writes and reads

These snippets use an open RESP connection `c` and the eight-dimensional
`notes` index from the quickstart.

Bulk insert in one round trip, with one result per item:

```python
vec_a = [0.0, 0.0, 1.0] + [0.0] * 5
vec_b = [0.0, 0.0, 0.0, 1.0] + [0.0] * 4
results = c.vmset("notes", [(3, vec_a, b"payload-a"), (4, vec_b, None)])
failed = [r for r in results if not r.ok]  # r.index, r.id, r.error
c.vindex_consolidate("notes")  # fold the disk delta into the graph
```

Many reads in pipelined windows, one outcome per request, in order (a
refused one is a `ServerError` value, an absent id `None`):

```python
vectors = c.get_many("notes", [3, 4, 5], dim=8)
results = c.search_many("notes", [vec_a, vec_b], k=1)
outcomes = c.pipeline([[b"INCR", b"batch-counter"], [b"GET", b"missing"]])
```

On the fresh exercise store, `outcomes` is `[1, None]`.
A pipeline is not atomic. A window is sent only after every reply of the
previous one has been read; if a reply is lost, `OutcomeUnknown.completed`
holds the outcomes so far and nothing more is sent.

### Vectors (on-disk Vamana)

Build the index offline (one-shot), then point the client at the served
copy:

```sh
skeg-cli build --input embeddings.npy --output ./data --name notes
skeg --mode serve --data-dir ./data --addr 127.0.0.1:6379
```

```python
# Same client code as above; the server handles the disk-backed index.
hits = c.vsearch("notes", query, k=10)
```

### Multi-tenant

```python
with skeg.connect(user="alice", password_file="alice.pw") as c:
    print(c.skeg_whoami())
    c.set(b"hello", b"world")  # Written in Alice's tenant namespace.
```

Create the login on the server before connecting. Restrict the password
file to its owner with mode `0600`. The following operations require an
appropriate tenant or administrator login:

```python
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
- The 0.3.0 package ships the pure-Python clients. If you installed the
  separately built PyO3 extension, pass `prefer_native=False` to
  `skeg.client()` for Skeg 0.8. The extension still uses the older index
  creation format.
- `STATS` and `SHARDS` answer only an operator: `--admin-channel loopback`
  without `--tenant-auth`, the admin tenant with it.

## License

Apache-2.0. See [LICENSE](../LICENSE).
