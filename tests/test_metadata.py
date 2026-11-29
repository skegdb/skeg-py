"""Metadata: a flat mapping of field names to keyword strings or i64
integers, encoded as the server's `field=value` payload tokens. The domain
is what the server's payload parser and filter grammar read back unchanged."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from skeg.metadata import _WHITE_SPACE, I64_MAX, I64_MIN, decode, encode

# ── encoding ─────────────────────────────────────────────────────────


def test_fields_are_sorted_and_joined_by_one_space() -> None:
    assert encode({"lang": "en", "chapter": 3, "year": -2024}) == (
        b"chapter=3 lang=en year=-2024"
    )


def test_order_is_by_utf8_bytes() -> None:
    assert encode({"é": "x", "z": "y"}) == "z=y é=x".encode()


def test_utf8_throughout() -> None:
    assert encode({"titolo": "città"}) == "titolo=città".encode()


@pytest.mark.parametrize("n", [I64_MIN, -1, 0, 1, I64_MAX])
def test_integers_at_the_i64_bounds(n: int) -> None:
    assert encode({"n": n}) == f"n={n}".encode()
    assert decode(encode({"n": n})) == {"n": n}


@pytest.mark.parametrize("n", [I64_MIN - 1, I64_MAX + 1, 2**64])
def test_integers_outside_i64_are_refused(n: int) -> None:
    with pytest.raises(ValueError, match="i64"):
        encode({"n": n})


@pytest.mark.parametrize("v", [True, False, 1.5, None, [1], {"a": 1}, b"x", (1,)])
def test_other_types_are_refused(v: object) -> None:
    with pytest.raises(TypeError, match="keyword string or an int"):
        encode({"f": v})  # type: ignore[dict-item]


def test_a_field_name_must_be_a_string() -> None:
    with pytest.raises(TypeError, match="field name"):
        encode({1: "x"})  # type: ignore[dict-item]


def test_not_a_mapping_is_refused() -> None:
    with pytest.raises(TypeError, match="mapping"):
        encode([("a", "b")])  # type: ignore[arg-type]


# ── tokens the grammar cannot carry ──────────────────────────────────

UNSAFE = [
    "",
    "a b",
    "a\tb",
    "a\nb",
    "a b",  # no-break space
    "a b",  # line separator
    "a　b",  # ideographic space
    "a\u0085b",  # next line
    "a(b",
    "a)b",
    "a,b",
    "a=b",
    "a<b",
    "a>b",
    "and",
    "AND",
    "Or",
    "not",
    "in",
    "between",
    "EXISTS",
]


@pytest.mark.parametrize("bad", UNSAFE)
def test_an_unsafe_keyword_is_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="value"):
        encode({"f": bad})


@pytest.mark.parametrize("bad", UNSAFE)
def test_an_unsafe_field_name_is_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="field name"):
        encode({bad: "x"})


@pytest.mark.parametrize("c", sorted(_WHITE_SPACE))
def test_every_character_the_server_splits_on_is_refused(c: str) -> None:
    with pytest.raises(ValueError, match="cannot be carried"):
        encode({"f": f"a{c}b"})


def test_a_lone_surrogate_is_refused() -> None:
    with pytest.raises(ValueError, match="UTF-8"):
        encode({"f": "\ud800"})


@pytest.mark.parametrize(
    "ok", ["android", "index", "nothing", "x-y", "a.b", "_", "-", "+"]
)
def test_reserved_words_only_as_whole_tokens(ok: str) -> None:
    assert encode({"f": ok}) == f"f={ok}".encode()


# ── strings the server would read as integers ────────────────────────


@pytest.mark.parametrize(
    "s", ["0", "7", "-7", "+7", "007", "-0", str(I64_MAX), str(I64_MIN)]
)
def test_a_string_the_server_reads_as_i64_is_ambiguous(s: str) -> None:
    with pytest.raises(ValueError, match="pass an int"):
        encode({"f": s})


@pytest.mark.parametrize(
    "s",
    [
        str(I64_MAX + 1),
        str(I64_MIN - 1),
        "1_000",
        "1e3",
        "0x10",
        "1.0",
        "١",
        "--1",
        "+-1",
    ],
)
def test_strings_the_server_keeps_as_keywords_are_keywords(s: str) -> None:
    assert decode(encode({"f": s})) == {"f": s}


# ── decoding what the server would index ─────────────────────────────


def test_decode_follows_the_server() -> None:
    # Tokens without '=' or with an empty key are skipped; the first '='
    # splits; an i64 token is an int.
    assert decode(b"a=1 b=x junk =v c=d=e") == {"a": 1, "b": "x", "c": "d=e"}


def test_decode_splits_only_where_the_server_does() -> None:
    # U+001C is str.isspace but not Unicode White_Space: the server keeps it.
    assert decode(b"a=1\x1cb=2 c=3") == {"a": "1\x1cb=2", "c": 3}


def test_decode_of_non_utf8_is_empty() -> None:
    assert decode(b"\xff a=1") == {}


def test_decode_keeps_the_last_of_a_repeated_field() -> None:
    assert decode(b"a=1 a=2") == {"a": 2}


token = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=12
)


@given(
    st.dictionaries(token, st.one_of(token, st.integers(I64_MIN, I64_MAX)), max_size=6)
)
def test_whatever_encodes_decodes_to_itself(m: dict[str, str | int]) -> None:
    try:
        blob = encode(m)
    except ValueError:
        return
    assert decode(blob) == m


# ── long digit strings: bounded, whatever the interpreter's limit ────


def test_a_long_digit_string_past_i64_is_a_keyword() -> None:
    v = "1" * 5000
    assert encode({"f": v}) == f"f={v}".encode()
    assert decode(f"f={v}".encode()) == {"f": v}
    assert decode(f"f=-{v}".encode()) == {"f": "-" + v}


def test_leading_zeros_do_not_hide_an_i64() -> None:
    # Rust's i64 parse takes leading zeros: the server reads this as 7.
    v = "0" * 4999 + "7"
    with pytest.raises(ValueError, match="pass an int"):
        encode({"f": v})
    assert decode(f"f={v}".encode()) == {"f": 7}
    assert decode(f"f=-{'0' * 5000}".encode()) == {"f": 0}
