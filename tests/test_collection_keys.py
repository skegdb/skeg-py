"""The collection key layout and its records, offline."""

from __future__ import annotations

import hashlib

import pytest
from hypothesis import given
from hypothesis import strategies as st

from skeg._collection_keys import (
    ID_MAX,
    PREFIX,
    Keys,
    check_ext,
    decode_forward,
    decode_reverse,
    encode_forward,
    encode_reverse,
    parse_key,
)
from skeg.errors import MappingCorrupt

names = st.text(min_size=1, max_size=20)
incs = st.text(min_size=1, max_size=20)
exts = st.binary(min_size=1, max_size=64)
ids = st.integers(1, ID_MAX)


def every_key(k: Keys, ext: bytes, i: int) -> list[bytes]:
    return [
        k.descriptor,
        k.init,
        k.counter,
        k.election(ext),
        k.forward(ext),
        k.reverse(i),
    ]


# ── layout ───────────────────────────────────────────────────────────


def test_no_key_lies_in_the_reserved_payload_namespace() -> None:
    # The server refuses a user key whose bytes 0..3 are \x00vp or \x00vq.
    k = Keys("docs", "inc-1")
    for key in every_key(k, b"a", 1):
        assert key.startswith(PREFIX)
        assert key[:3] not in (b"\x00vp", b"\x00vq")


def test_the_name_is_hashed_in_full_never_truncated() -> None:
    k = Keys("docs", "inc-1")
    assert hashlib.sha256(b"docs").hexdigest().encode() in k.counter
    assert hashlib.sha256(b"a").hexdigest().encode() in k.forward(b"a")


def test_the_id_namespace_is_bound_to_the_incarnation() -> None:
    a, b = Keys("docs", "inc-1"), Keys("docs", "inc-2")
    assert a.descriptor == b.descriptor and a.init == b.init
    assert a.counter != b.counter
    assert a.forward(b"x") != b.forward(b"x")
    assert a.reverse(1) != b.reverse(1)


def test_every_collection_shares_one_cleanup_prefix() -> None:
    k = Keys("docs", "inc-1")
    for key in every_key(k, b"x", 7):
        assert key.startswith(k.prefix)
    assert not Keys("docs2", "inc-1").counter.startswith(k.prefix)


@given(names, incs, exts, ids, names, incs, exts, ids)
def test_keys_parse_back_so_two_inputs_never_share_a_key(
    n1: str, i1: str, e1: bytes, d1: int, n2: str, i2: str, e2: bytes, d2: int
) -> None:
    keys = every_key(Keys(n1, i1), e1, d1) + every_key(Keys(n2, i2), e2, d2)
    for ka in keys:
        for kb in keys:
            assert (ka == kb) == (parse_key(ka) == parse_key(kb))


def test_parse_key_names_each_part() -> None:
    k = Keys("docs", "inc-1")
    h = hashlib.sha256
    name, inc = h(b"docs").hexdigest(), h(b"inc-1").hexdigest()
    assert parse_key(k.descriptor) == ("descriptor", name, None, None)
    assert parse_key(k.init) == ("init", name, None, None)
    assert parse_key(k.counter) == ("counter", name, inc, None)
    assert parse_key(k.election(b"a")) == ("election", name, inc, h(b"a").hexdigest())
    assert parse_key(k.forward(b"a")) == ("forward", name, inc, h(b"a").hexdigest())
    assert parse_key(k.reverse(42)) == ("reverse", name, inc, "42")
    with pytest.raises(ValueError):
        parse_key(b"user-key")


# ── external ids ─────────────────────────────────────────────────────


def test_an_external_id_is_a_nonempty_utf8_string() -> None:
    assert check_ext("doc-1") == b"doc-1"
    assert check_ext("é") == "é".encode()
    assert len(check_ext("x" * 1024)) == 1024
    for bad in ["", "x" * 1025, "\ud800"]:
        with pytest.raises(ValueError):
            check_ext(bad)
    for bad in [b"doc", 1, None]:
        with pytest.raises(TypeError):
            check_ext(bad)  # type: ignore[arg-type]


# ── records ──────────────────────────────────────────────────────────


@given(
    ids,
    st.text(min_size=1, max_size=256).map(lambda s: s.encode("utf-8", "surrogatepass")),
)
def test_records_round_trip(i: int, ext: bytes) -> None:
    assert decode_forward(encode_forward(i, ext), ext) == i
    try:
        ext.decode("utf-8")
    except UnicodeDecodeError:  # a lone surrogate: check_ext never yields it
        with pytest.raises(MappingCorrupt, match="UTF-8"):
            decode_reverse(encode_reverse(ext))
        return
    assert decode_reverse(encode_reverse(ext)) == ext


@pytest.mark.parametrize("ext", [b"\xff", b"\xed\xa0\x80", b"x" * 1025])
def test_a_reverse_record_holding_no_valid_external_id_is_corrupt(ext: bytes) -> None:
    with pytest.raises(MappingCorrupt):
        decode_reverse(encode_reverse(ext))


def test_a_forward_record_for_another_ext_is_corrupt() -> None:
    # Same key would mean a SHA-256 collision; the content is compared anyway.
    with pytest.raises(MappingCorrupt, match="another"):
        decode_forward(encode_forward(5, b"a"), b"b")


@pytest.mark.parametrize("i", [0, -1, ID_MAX + 1, True])
def test_a_forward_record_outside_the_id_domain_is_refused(i: int) -> None:
    with pytest.raises((ValueError, TypeError)):
        encode_forward(i, b"a")


def test_a_reverse_record_with_a_wrong_digest_is_corrupt() -> None:
    raw = bytearray(encode_reverse(b"abc"))
    raw[-1] ^= 1
    with pytest.raises(MappingCorrupt, match="digest"):
        decode_reverse(bytes(raw))


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"F1",
        b"X1" + (5).to_bytes(8, "big") + b"a",
        b"F1" + (0).to_bytes(8, "big") + b"a",
        b"F1" + (2**63).to_bytes(8, "big") + b"a",
    ],
)
def test_malformed_forward_records_are_corrupt(raw: bytes) -> None:
    with pytest.raises(MappingCorrupt):
        decode_forward(raw, b"a")


@pytest.mark.parametrize(
    "raw", [b"", b"R1", b"X1" + b"\x00" * 33, b"R1" + b"\x00" * 32]
)
def test_malformed_reverse_records_are_corrupt(raw: bytes) -> None:
    with pytest.raises(MappingCorrupt):
        decode_reverse(raw)
