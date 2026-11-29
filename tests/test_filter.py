"""Typed filters: the server's FILTER grammar, built from the same tokens
metadata uses, so a value written as metadata can always be selected."""

from __future__ import annotations

import pytest

from skeg.filter import Filter, between, eq, exists, ge, gt, in_, le, lt
from skeg.metadata import I64_MAX
from test_vector_api_08 import Peer


def test_predicates() -> None:
    assert str(eq("lang", "en")) == "lang = en"
    assert str(eq("year", 2024)) == "year = 2024"
    assert str(in_("lang", ["en", "it"])) == "lang IN (en, it)"
    assert str(between("year", 2000, 2024)) == "year BETWEEN 2000 AND 2024"
    assert str(gt("n", -1)) == "n > -1"
    assert str(ge("n", 0)) == "n >= 0"
    assert str(lt("n", I64_MAX)) == f"n < {I64_MAX}"
    assert str(le("n", 5)) == "n <= 5"
    assert str(exists("lang")) == "lang EXISTS"


def test_combinators_parenthesise_every_operand() -> None:
    f = (eq("a", 1) & eq("b", "x")) | ~exists("c")
    assert str(f) == "((a = 1) AND (b = x)) OR (NOT (c EXISTS))"


@pytest.mark.parametrize(
    "call",
    [
        lambda: eq("lang", "a b"),
        lambda: eq("lang", "12"),
        lambda: eq("lang", "AND"),
        lambda: eq("a b", "x"),
        lambda: eq("", "x"),
        lambda: in_("lang", []),
        lambda: in_("lang", ["en", "x)"]),
        lambda: gt("n", 2**63),
    ],
)
def test_the_metadata_domain_applies(call) -> None:
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("bad", [True, 1.5, None, b"x"])
def test_values_of_other_types_are_refused(bad: object) -> None:
    with pytest.raises(TypeError):
        eq("f", bad)  # type: ignore[arg-type]


def test_combining_with_a_string_is_refused() -> None:
    with pytest.raises(TypeError):
        eq("a", 1) & "b = 2"  # type: ignore[operator]


def test_search_sends_a_typed_filter_as_its_text() -> None:
    p = Peer(b"*0\r\n")
    p.client.vsearch(
        "docs", [1.0, 0.0], k=3, filter=eq("lang", "en") & ge("year", 2020)
    )
    sent = p.sent()[0]
    assert sent[sent.index(b"FILTER") + 1] == b"(lang = en) AND (year >= 2020)"


def test_a_raw_string_filter_still_goes_out_as_written() -> None:
    p = Peer(b"*0\r\n")
    p.client.vsearch("docs", [1.0, 0.0], k=3, filter="lang=en")
    sent = p.sent()[0]
    assert sent[sent.index(b"FILTER") + 1] == b"lang=en"


def test_a_filter_is_a_value() -> None:
    assert eq("a", 1) == Filter("a = 1")
    assert hash(eq("a", 1)) == hash(Filter("a = 1"))
