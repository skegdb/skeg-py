"""RESP3 conformance: drive the SDK through the shared case files.

The cases are the server's conformance/resp3-cases.jsonl, copied from one
server commit by scripts/sync_conformance.py into tests/conformance/ (or read
from `SKEG_CONFORMANCE_DIR`), and checked against PROVENANCE.json before any
case runs: a differing copy fails, it is not run.

Each case is driven through a *public SDK method*, never through the raw
`_cmd` transport: the point is to prove the client surface speaks the
server's language. A case whose command has no SDK method fails loudly —
that is the gap the case exists to close.
"""

from __future__ import annotations

import base64
import json
import struct

import pytest

import dataclasses
import re

from skeg import RespClient
from skeg._resp_codec import ErrorReply
from skeg.errors import ServerError

from conformance_source import load
from support.evidence import watch


def _profiles(c: dict) -> list[str]:
    p = c.get("profile", "anon")
    return [p] if isinstance(p, str) else p


def _load_cases() -> list[dict]:
    cases = load("resp3-cases.jsonl")
    # Only the profile this fixture can serve: a single-tenant server whose
    # loopback peer is the operator, as validate.py starts it. Cases about the
    # raw wire, or that the SDK by design cannot express, are not collected:
    # validate.py covers them, and a skip here would be no evidence at all.
    return [
        c
        for c in cases
        if "anon" in _profiles(c)
        and "wire_only" not in c
        and "unvalidated" not in c
        and c["id"] not in SDK_INEXPRESSIBLE
    ]


# A typed SDK has no way to send these; the server's answer to them is
# validate.py's to check.
SDK_INEXPRESSIBLE = {
    "vindex.create.unknown.keyword.is.refused": "an unknown CREATE keyword",
    "vindex.create.l.twice.is.refused": "L given twice",
    "admission.unknown.command.is.permanent": "an unknown command",
    "vindex.info.arity": "INFO without a name",
}

CASES = _load_cases()


def decode_arg(a: str) -> bytes:
    """Case args are text, with three escapes: `b64:`, `f32:[..]` and
    `rep:<n>:<text>`."""
    if a.startswith("rep:"):
        n, text = a[4:].split(":", 1)
        return text.encode() * int(n)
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
        up = [x.upper() for x in text]
        auth = None
        if "AUTH" in up:
            i = up.index("AUTH")
            auth = (text[i + 1], text[i + 2])
        name = text[up.index("SETNAME") + 1] if "SETNAME" in up else None
        return c.hello(int(text[0]), auth=auth, setname=name)
    if verb == "SKEG.CAPABILITIES":
        return c.skeg_capabilities()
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
        return c.vindex_create(text[0], int(text[1]), **_create_kwargs(text[2:]))
    if verb == "SKEG.VINDEX.INFO":
        info = c.vindex_info(*text)
        fields = {k: v for k, v in dataclasses.asdict(info).items() if k != "extra"}
        return {**fields, **info.extra}
    if verb == "SKEG.VGET":
        return c.vget(text[0], int(text[1]))
    if verb == "SKEG.VINDEX.DROP":
        return c.vindex_drop(*text)
    if verb == "SKEG.VINDEX.CONSOLIDATE":
        return c.vindex_consolidate(*text)
    if verb == "SKEG.VSET":
        payload = a[4] if len(a) > 4 else None
        return c.vset(text[0], int(text[1]), a[2], payload=payload)
    if verb == "SKEG.VMSET":
        # An empty payload on the wire means none, which the SDK spells None.
        items = [
            (int(text[i]), a[i + 1], a[i + 2] or None) for i in range(1, len(a), 3)
        ]
        return [
            b"OK" if r.ok else ErrorReply(r.error or "")
            for r in c.vmset(text[0], items)
        ]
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


def _create_kwargs(rest: list[str]) -> dict[str, object]:
    """Both CREATE forms, as the SDK's keyword arguments."""
    up = [x.upper() for x in rest]
    if len(rest) <= 2 and not (up and up[0] in ("KIND", "BACKEND")):
        kw: dict[str, object] = {"backend": rest[-1]}
        if len(rest) == 2:
            kw["kind"] = rest[0]
        return kw
    kw = {}
    i = 0
    while i < len(rest):
        word = up[i]
        if word == "IFNOTEXISTS":
            kw["if_not_exists"] = True
            i += 1
            continue
        value = rest[i + 1]
        kw[
            {
                "KIND": "kind",
                "BACKEND": "backend",
                "PERSISTENCE": "persistence",
                "L": "l",
            }[word]
        ] = int(value) if word == "L" else value
        i += 2
    return kw


def _limit_arg(v: str) -> int | None:
    """`*` is the wire spelling of unlimited; the SDK takes None."""
    return None if v == "*" else int(v)


def as_bytes(v: object) -> bytes:
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if isinstance(v, str):
        return v.encode()
    return str(v).encode()


ERROR_MATCHERS = {"error_contains", "error_word", "error_code_tag"}


def check_error(e: ServerError, want: dict) -> None:
    """An error reply against the case: its word and code as the SDK reads
    them, and the reason's fragment when the case names one."""
    assert ERROR_MATCHERS & want.keys(), f"unexpected server error: {e.message}"
    if "error_word" in want:
        assert e.word == want["error_word"], f"word {e.word!r} in {e.message!r}"
    if "error_code_tag" in want:
        assert e.error_code == want["error_code_tag"], (
            f"code {e.error_code!r} in {e.message!r}"
        )
    if "error_contains" in want:
        assert want["error_contains"] in e.message, (
            f"{e.message!r} lacks {want['error_contains']!r}"
        )


def check(got: object, want: dict) -> None:
    """Assert the SDK's return value satisfies the case matcher.

    Wire-level markers (simple vs bulk) are validate.py's job; here the
    value is what matters, because the value is what an SDK caller sees.
    """
    if isinstance(got, (ErrorReply, ServerError)):
        check_error(ServerError(got.message), want)
        return
    if ERROR_MATCHERS & want.keys():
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
    elif "map_at" in want:
        assert isinstance(got, dict), f"expected a dict, got {got!r}"
        for k, inner in want["map_at"].items():
            actual = got.get(k.encode(), got.get(k))  # type: ignore[union-attr]
            assert actual is not None, f"{k!r} missing from the map"
            check(actual, inner)
    elif "map_has" in want or "map_field" in want or "map_field_matches" in want:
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
            ), f"{k}: {actual!r} != {v!r}"
        for k, pattern in want.get("map_field_matches", {}).items():
            actual = got.get(k.encode(), got.get(k))  # type: ignore[union-attr]
            assert re.fullmatch(pattern, as_bytes(actual).decode()), f"{k}: {actual!r}"
    elif "any" in want:
        pass
    else:
        pytest.fail(f"no matcher in {sorted(want)}: the runner cannot judge this case")


@pytest.fixture(scope="module")
def conformance_client(resp_admin_server: dict) -> RespClient:
    c = RespClient.connect(
        str(resp_admin_server["host"]), int(resp_admin_server["port"])
    )
    c.hello(3)  # cases assume RESP3 typing unless they renegotiate themselves
    yield c
    c.close()


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_conformance_case(
    case: dict, conformance_client: RespClient, resp_admin_server: dict
) -> None:
    want = case["want"]
    # HELLO renegotiates the protocol version, so it gets its own connection
    # rather than stranding the shared one.
    fresh = case["cmd"][0].upper() == "HELLO"
    with watch("resp3", case["id"], case["cmd"], resp_admin_server) as row:
        c = (
            RespClient.connect(
                str(resp_admin_server["host"]), int(resp_admin_server["port"])
            )
            if fresh
            else conformance_client
        )
        try:
            try:
                got = drive(c, case["cmd"])
            except ValueError as e:
                # The SDK refused before sending; the case must expect a refusal.
                assert ERROR_MATCHERS & want.keys(), f"SDK refused a valid case: {e}"
                row["outcome"] = "passed: refused by the SDK"
                return
            except ServerError as e:
                check_error(e, want)
                row["outcome"] = f"passed: {e.word} {e.error_code}"
                return
            check(got, want)
        finally:
            if fresh:
                c.close()
