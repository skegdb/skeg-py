"""Native-protocol conformance: drive the binary SDK through the shared cases.

Cases live in skeg-internal/conformance/native-cases.jsonl; point
`SKEG_CONFORMANCE_DIR` at that directory. Same contract as the RESP3 runner:
every case goes through a public SDK method, so a missing method is a
failure, not a skip.

Each case names the frame version it needs, and a client speaks exactly one
version, so cases are grouped by version onto their own connection.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pytest

from skeg import BinaryClient
from skeg import _wire as wire
from skeg.errors import ServerError

CASES_ENV = "SKEG_CONFORMANCE_DIR"


def _load_cases() -> list[dict]:
    root = os.environ.get(CASES_ENV)
    if not root:
        return []
    p = Path(root) / "native-cases.jsonl"
    if not p.exists():
        return []
    cases = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    # Hand-built payloads and raw-wire cases are validate_native.py's: a typed
    # SDK cannot send them, and a skip here would be no evidence at all.
    return [
        c
        for c in cases
        if not ({"unvalidated", "raw_payload", "wire_only"} & c.keys())
        and c.get("version", 1) in (wire.VERSION_V1, wire.VERSION_V2)
    ]


CASES = _load_cases()

# The case file asks for what the server refuses: v1 f32 and binary indexes
# on disk, which 0.8 does not offer (f32 and binary are flat-only, and v1
# creates disk only), and two cases built on such an index. The engine's own
# validate_native.py fails the same five; strict, so a fixed file flips them.
CASE_FILE_DRIFT = {
    "vindex.create.v1.f32",
    "vindex.create.v1.binary",
    "vindex.drop",
    "admission.setup.index",
    "admission.dim.mismatch.is.permanent",
}
PERSISTENCE = {0: "ephemeral", 1: "durable"}


def decode_arg(v: str) -> bytes:
    return base64.b64decode(v[4:]) if v.startswith("b64:") else v.encode()


def drive(c: BinaryClient, case: dict) -> object:
    """Map one case onto the SDK method that implements it."""
    op, a = case["op"], case.get("args", {})
    if op == "ping":
        return c.ping()
    if op == "native_hello":
        return c.native_hello()
    if op == "stats":
        return c.stats()
    if op == "shards":
        return c.shards()
    if op == "get":
        return c.get(decode_arg(a["key"]))
    if op == "set":
        return c.set(decode_arg(a["key"]), decode_arg(a["value"]))
    if op == "del":
        return c.delete(decode_arg(a["key"]))
    if op == "mget":
        return c.mget([decode_arg(k) for k in a["keys"]])
    if op == "vindex_create":
        persistence = a.get("persistence")
        return c.vindex_create(
            a["name"],
            a["dim"],
            kind=a["kind"],
            backend=a["backend"],
            persistence=PERSISTENCE.get(persistence, persistence),
        )
    if op == "vindex_drop":
        return c.vindex_drop(a["name"])
    if op == "vindex_list":
        return c.vindex_list()
    if op == "vset":
        return c.vset(a["name"], a["id"], a["vector"])
    if op == "vget":
        return c.vget(a["name"], a["id"])
    if op == "vdel":
        return c.vdel(a["name"], a["id"])
    if op == "vsearch":
        return c.vsearch(a["name"], a["query"], k=a["k"])
    raise KeyError(f"no SDK method drives op {op!r}")


def check(got: object, want: dict, c: BinaryClient) -> None:
    if want.get("error_code") == wire.ERR_NOT_FOUND and got is None:
        # The SDK turns NotFound into None - the idiomatic Python reading of
        # "no such key" - instead of raising. That is the contract being met.
        return
    if "error_contains" in want or "error_code" in want:
        pytest.fail(f"expected a server error, got {got!r}")
    if "version" in want:
        # The SDK asserts the reply version matches what it sent, and would
        # have raised ProtocolError otherwise; assert what it sent.
        assert c.version == want["version"]
    if "op" in want and want["op"] == "ok":
        pass  # returning without raising is the success signal
    if "value" in want:
        assert got == decode_arg(want["value"])
    if "bool" in want:
        assert bool(got) == want["bool"]
    if "mget" in want:
        assert got == [None if v is None else decode_arg(v) for v in want["mget"]]
    if "capabilities" in want:
        assert isinstance(got, tuple), (
            f"native_hello should return a tuple, got {got!r}"
        )
        version, mask = got
        assert version == want["capabilities"]["protocol_version"]
        assert mask == want["capabilities"]["vector_kind_mask"]
    if "rows_contain" in want:
        names = {row["name"] if isinstance(row, dict) else row.name for row in got}  # type: ignore[union-attr]
        for n in want["rows_contain"]:
            assert n in names, f"{n!r} missing from {sorted(names)}"
    if "hits_len" in want:
        assert len(got) == want["hits_len"]  # type: ignore[arg-type]
    if "hits_top_id" in want:
        assert got[0].id == want["hits_top_id"]  # type: ignore[index]


@pytest.fixture(scope="module")
def native_clients(binary_admin_server: dict) -> dict[int, BinaryClient]:
    """One client per frame version: a client speaks a single version."""
    if not CASES:
        pytest.skip(f"set {CASES_ENV} to skeg-internal/conformance")
    clients = {
        v: BinaryClient.connect(
            str(binary_admin_server["host"]),
            int(binary_admin_server["port"]),
            version=v,
        )
        for v in (wire.VERSION_V1, wire.VERSION_V2)
    }
    yield clients
    for c in clients.values():
        c.close()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            c,
            marks=pytest.mark.xfail(
                strict=True, reason="case file drift, see CASE_FILE_DRIFT"
            )
            if c["id"] in CASE_FILE_DRIFT
            else (),
        )
        for c in CASES
    ],
    ids=[c["id"] for c in CASES],
)
def test_native_conformance_case(case: dict, native_clients: dict) -> None:
    c = native_clients[case.get("version", 1)]
    want = case["want"]
    try:
        got = drive(c, case)
    except ValueError as e:
        # The SDK refused before sending; the case must expect a refusal.
        assert "error_contains" in want or "error_code" in want, (
            f"SDK refused a valid case: {e}"
        )
        return
    except ServerError as e:
        if "error_contains" in want:
            assert want["error_contains"] in str(e), (
                f"{e!r} lacks {want['error_contains']!r}"
            )
            return
        if "error_code" in want:
            assert e.code == want["error_code"], (
                f"code {e.code} != {want['error_code']}"
            )
            return
        raise
    check(got, want, c)
