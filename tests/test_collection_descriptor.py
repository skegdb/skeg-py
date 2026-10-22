"""The descriptor codec: canonical JSON, schema 1, strict."""

from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from skeg._descriptor import MAX_BYTES, Descriptor, decode, encode
from skeg.errors import DescriptorCorrupt

D = Descriptor(
    collection="docs",
    vindex="docs",
    incarnation="18e089aa2eb260288d62f7294c394b6d",
    dim=384,
    kind="tq2",
    backend="disk",
    persistence="durable",
    l=64,
    metric="cosine",
    id_kind="string",
    embedding_space="openai/te3-small",
)


def fields(**kw: object) -> dict[str, object]:
    d = json.loads(encode(D))
    d.update(kw)
    return d


def raw(d: dict[str, object]) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def test_round_trip_and_canonical_form() -> None:
    b = encode(D)
    assert decode(b) == D
    assert b == raw(json.loads(b))
    assert b.startswith(b'{"backend":"disk",')
    assert json.loads(b)["schema"] == 1


@given(
    st.integers(1, 65536),
    st.integers(0, 8192),
    st.sampled_from(["string", "u64"]),
    st.text(
        st.characters(min_codepoint=0x21, max_codepoint=0x7E), min_size=1, max_size=255
    ),
)
def test_any_valid_descriptor_round_trips(
    dim: int, lsize: int, id_kind: str, space: str
) -> None:
    d = Descriptor(
        **{
            **D.__dict__,
            "dim": dim,
            "l": lsize,
            "id_kind": id_kind,
            "embedding_space": space,
        }
    )
    assert decode(encode(d)) == d


def test_the_size_is_checked_before_parsing() -> None:
    big = b"[" * (MAX_BYTES + 1)  # would be a deep parse if it got that far
    with pytest.raises(DescriptorCorrupt, match="bytes"):
        decode(big)


def test_duplicate_keys_are_refused() -> None:
    b = encode(D)
    dup = b[:-1] + b',"dim":8}'
    with pytest.raises(DescriptorCorrupt, match="duplicate"):
        decode(dup)


@pytest.mark.parametrize("schema", [0, 2, True, "1", None])
def test_an_unknown_schema_is_refused(schema: object) -> None:
    with pytest.raises(DescriptorCorrupt, match="schema"):
        decode(raw(fields(schema=schema)))


def test_unknown_and_missing_fields_are_refused() -> None:
    with pytest.raises(DescriptorCorrupt, match="unknown field"):
        decode(raw(fields(extra=1)))
    d = fields()
    del d["metric"]
    with pytest.raises(DescriptorCorrupt, match="missing field"):
        decode(raw(d))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dim", 0),
        ("dim", True),
        ("dim", "8"),
        ("dim", 2**31),
        ("l", -1),
        ("l", None),
        ("kind", "tq3"),
        ("backend", "ram"),
        ("persistence", "maybe"),
        ("metric", "hamming"),
        ("id_kind", "int"),
        ("embedding_space", ""),
        ("embedding_space", "has space"),
        ("collection", "a b"),
        ("vindex", ".."),
        ("incarnation", ""),
        ("incarnation", "x y"),
    ],
)
def test_types_and_ranges_are_exact(field: str, value: object) -> None:
    with pytest.raises(DescriptorCorrupt, match=field):
        decode(raw(fields(**{field: value})))


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"[]",
        b"null",
        b'{"dim":NaN}',
        b"\xff\xfe",
        b" " + encode(D),  # not canonical
        encode(D).replace(b":", b": ", 1),
    ],
)
def test_anything_else_is_corrupt(bad: bytes) -> None:
    with pytest.raises(DescriptorCorrupt):
        decode(bad)


@pytest.mark.parametrize("field", ["schema", "dim"])
def test_floats_are_refused_while_parsing(field: str) -> None:
    b = raw(fields(**{field: 1})).replace(
        f'"{field}":1'.encode(), f'"{field}":1.0'.encode()
    )
    with pytest.raises(DescriptorCorrupt, match="float"):
        decode(b)


def test_encode_refuses_what_decode_would() -> None:
    with pytest.raises(DescriptorCorrupt, match="dim"):
        encode(Descriptor(**{**D.__dict__, "dim": 0}))
