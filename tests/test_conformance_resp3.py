"""RESP3 conformance: drive the SDK through the shared case files.

The cases live in skeg-internal/conformance/resp3-cases.jsonl and are the
contract for every skeg client, not just this one. Point
`SKEG_CONFORMANCE_DIR` at that directory; without it these tests skip.

Each case is driven through a *public SDK method*, never through the raw
`_cmd` transport: the point is to prove the client surface speaks the
server's language. A case whose command has no SDK method fails loudly —
that is the gap the case exists to close.
"""

from __future__ import annotations

import base64
import json
import os
import struct
from pathlib import Path

import pytest

from skeg import RespClient
from skeg.errors import ServerError

CASES_ENV = "SKEG_CONFORMANCE_DIR"


def _cases_path() -> Path | None:
    root = os.environ.get(CASES_ENV)
    if not root:
        return None
    p = Path(root) / "resp3-cases.jsonl"
    return p if p.exists() else None


def _load_cases() -> list[dict]:
    p = _cases_path()
    if p is None:
        return []
    cases = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    # Only the profile this fixture can serve: a plain single-tenant server.
    return [c for c in cases if c.get("profile", "anon") == "anon"]


CASES = _load_cases()


def decode_arg(a: str) -> bytes:
    """Case args are text, with two escapes: `b64:` and `f32:[..]`."""
    if a.startswith("b64:"):
        return base64.b64decode(a[4:])
    if a.startswith("f32:"):
        vals = json.loads(a[4:])
        return struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])
    return a.encode()


def drive(c: RespClient, cmd: list[str]) -> object:
    """Map one case command onto the SDK method that implements it.

    Deliberately explicit: a KeyError here means the SDK is missing a
    command the server supports, which is exactly what the suite is for.
    """
    verb = cmd[0].upper()
    a = [decode_arg(x) for x in cmd[1:]]
    # Raw case strings, for the args that are genuinely text (names, numbers,
    # keywords). Decoding `a` eagerly would blow up on vectors and blobs.
    text = list(cmd[1:])

    if verb == "HELLO":
        return c.hello(int(text[0]), setname=text[2] if len(text) > 2 else None)
    if verb == "PING":
        return c.ping(a[0] if a else None)
    if verb == "ECHO":
        return c.echo(*a)
    if verb == "GET":
        return c.get(*a)
    if verb == "SET":
        return c.set(*a)
    if verb == "APPEND":
        return c.append(*a)
    if verb == "DEL":
        return c.delete(*a)
    if verb == "EXISTS":
        return c.exists(*a)
    if verb == "MGET":
        return c.mget(a)
    if verb == "MSET":
        return c.mset(dict(zip(a[::2], a[1::2])))
    if verb == "INCR":
        return c.incr(*a)
    if verb == "DECR":
        return c.decr(*a)
    if verb == "INCRBY":
        return c.incrby(a[0], int(text[1]))
    if verb == "DECRBY":
        return c.decrby(a[0], int(text[1]))
    if verb == "SELECT":
        return c.select(int(text[0]))
    if verb == "SKEG.STATS":
        return c.skeg_stats()
    if verb == "SKEG.WHOAMI":
        return c.skeg_whoami()
    if verb == "SKEG.SHARDS":
        return c.skeg_shards()
    if verb == "SKEG.AUTH":
        return c.skeg_auth(*text)
    if verb == "SKEG.VINDEX.LIST":
        rows = c.vindex_list()
        # The SDK parses each line into a dict; recompose the server's text so
        # the case matcher applies — and so a dropped field shows up here.
        return "\n".join(
            " ".join(f"{k}={v}" for k, v in row.items()) for row in rows
        ).encode()
    if verb == "SKEG.VINDEX.CREATE":
        kind = text[2] if len(text) == 4 else None
        return c.vindex_create(text[0], int(text[1]), backend=text[-1], kind=kind)
    if verb == "SKEG.VINDEX.DROP":
        return c.vindex_drop(*text)
    if verb == "SKEG.VINDEX.CONSOLIDATE":
        return c.vindex_consolidate(*text)
    if verb == "SKEG.VSET":
        payload = a[4] if len(a) > 4 else None
        return c.vset(text[0], int(text[1]), a[2], payload=payload)
    if verb == "SKEG.VMSET":
        items = [(int(text[i]), a[i + 1], a[i + 2]) for i in range(1, len(a), 3)]
        return c.vmset(text[0], items)
    if verb == "SKEG.VDEL":
        return c.vdel(text[0], int(text[1]))
    if verb == "SKEG.VSEARCH":
        tail = [x.upper() for x in text[4:]]
        with_payload = "WITHPAYLOAD" in tail
        flt = text[text.index("FILTER") + 1] if "FILTER" in tail else None
        hits = c.vsearch(
            text[0],
            a[3],
            k=int(text[1]),
            l_search=int(text[2]),
            with_payload=with_payload,
            filter=flt,
        )
        # Cases describe the wire array; the SDK returns Hit objects. Flatten
        # back so both describe the same thing, fields included.
        flat: list[object] = []
        for h in hits:
            flat += [str(h.id).encode(), h.score]
            if with_payload:
                flat.append(h.payload)
        return flat
    if verb == "SKEG.SUBJECT.ERASE":
        return c.subject_erase(*a)
    if verb == "SKEG.TENANT.ERASE":
        return c.tenant_erase(*text)
    if verb == "SKEG.TENANT.DELETE":
        return c.tenant_delete(*text)
    if verb == "SKEG.RECLAIM":
        return c.reclaim()
    if verb == "SKEG.QUOTA.SET":
        return c.quota_set(text[0], _limit_arg(text[1]), _limit_arg(text[2]))
    if verb == "SKEG.QUOTA.GET":
        return c.quota_get(*text)
    if verb == "SKEG.QOS.SET":
        return c.qos_set(
            text[0], _limit_arg(text[1]), _limit_arg(text[2]), _limit_arg(text[3])
        )
    if verb == "SKEG.QOS.GET":
        return c.qos_get(*text)
    raise KeyError(f"no SDK method drives {verb!r}")


def _limit_arg(v: str) -> int | None:
    """`*` is the wire spelling of unlimited; the SDK takes None."""
    return None if v == "*" else int(v)


def as_bytes(v: object) -> bytes:
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if isinstance(v, str):
        return v.encode()
    return str(v).encode()


def check(got: object, want: dict) -> None:
    """Assert the SDK's return value satisfies the case matcher.

    Wire-level markers (simple vs bulk) are validate.py's job; here the
    value is what matters, because the value is what an SDK caller sees.
    """
    if "error_contains" in want:
        pytest.fail(
            f"expected ServerError containing {want['error_contains']!r}, got {got!r}"
        )
    if "simple" in want:
        # Mutating SDK methods signal success by returning None and raising
        # ServerError otherwise; reaching here already proves the +OK.
        if got is None and want["simple"] == "OK":
            return
        assert as_bytes(got) == want["simple"].encode()
    elif "bulk" in want:
        assert as_bytes(got) == decode_arg(want["bulk"])
    elif "bulk_contains" in want:
        text = as_bytes(got).decode(errors="replace")
        for fragment in want["bulk_contains"]:
            assert fragment in text, f"{fragment!r} missing from {text!r}"
    elif "integer" in want:
        assert int(got) == want["integer"]  # type: ignore[arg-type]
    elif "integer_min" in want:
        assert int(got) >= want["integer_min"]  # type: ignore[arg-type]
    elif "null" in want:
        assert got is None
    elif "double" in want:
        assert isinstance(got, float)
    elif "array_len" in want or "items" in want:
        assert isinstance(got, list), f"expected a list, got {got!r}"
        if "array_len" in want:
            assert len(got) == want["array_len"]
        for i, item in enumerate(want.get("items", [])):
            check(got[i], item)
    elif "map_has" in want or "map_field" in want:
        assert isinstance(got, dict), f"expected a dict, got {got!r}"
        keys = {as_bytes(k).decode() for k in got}
        for k in want.get("map_has", []):
            assert k in keys, f"{k!r} missing from {sorted(keys)}"
        for k, v in want.get("map_field", {}).items():
            actual = got.get(k.encode(), got.get(k))  # type: ignore[union-attr]
            assert (
                int(as_bytes(actual)) == v
                if isinstance(v, int)
                else as_bytes(actual) == as_bytes(v)
            )
    elif "any" in want:
        pass


@pytest.fixture(scope="module")
def conformance_client(resp_server: dict) -> RespClient:
    if not CASES:
        pytest.skip(f"set {CASES_ENV} to skeg-internal/conformance")
    c = RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
    c.hello(3)  # cases assume RESP3 typing unless they renegotiate themselves
    yield c
    c.close()


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_conformance_case(
    case: dict, conformance_client: RespClient, resp_server: dict
) -> None:
    if "unvalidated" in case:
        pytest.skip(case["unvalidated"])
    if "wire_only" in case:
        pytest.skip(case["wire_only"])
    want = case["want"]
    # HELLO renegotiates the protocol version, so it gets its own connection
    # rather than stranding the shared one.
    fresh = case["cmd"][0].upper() == "HELLO"
    c = (
        RespClient.connect(str(resp_server["host"]), int(resp_server["port"]))
        if fresh
        else conformance_client
    )
    try:
        try:
            got = drive(c, case["cmd"])
        except ServerError as e:
            assert "error_contains" in want, f"unexpected server error: {e}"
            assert want["error_contains"] in str(e), (
                f"{e!r} lacks {want['error_contains']!r}"
            )
            return
        check(got, want)
    finally:
        if fresh:
            c.close()
