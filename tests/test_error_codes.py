"""RESP3 error lines: `WORD [CODE] reason`. The client reads the word and
the code, keeps the raw line, and never reads the reason."""

from __future__ import annotations

import pytest

from skeg.errors import ServerError


@pytest.mark.parametrize(
    ("line", "word", "code", "retryable"),
    [
        ("ERR [NOT_FOUND] vindex 'x' not found", "ERR", "NOT_FOUND", False),
        ("BACKPRESSURE [BUSY] vsearch queue is full", "BACKPRESSURE", "BUSY", True),
        ("BACKPRESSURE ingress budget full", "BACKPRESSURE", None, True),
        ("RATELIMITED tenant request rate exceeded", "RATELIMITED", None, True),
        ("ERR wrong number of arguments", "ERR", None, False),
        ("NOAUTH authentication required", "NOAUTH", None, False),
        ("ERR [lower] x", "ERR", None, False),
        ("ERR [NOT_FOUND]x", "ERR", None, False),
        ("ERR x [NOT_FOUND] y", "ERR", None, False),
        ("ERR [A_CODE_NOBODY_KNOWS_YET] x", "ERR", "A_CODE_NOBODY_KNOWS_YET", False),
        ("SOMEWORD [BUSY] a word this client never met", "SOMEWORD", "BUSY", False),
        ("ERR", "ERR", None, False),
    ],
)
def test_word_code_and_retry(
    line: str, word: str, code: str | None, retryable: bool
) -> None:
    e = ServerError(line)
    assert (e.word, e.error_code, e.retryable) == (word, code, retryable)
    assert e.message == line, "the raw line is kept"
    assert e.prefix == word


def test_a_code_longer_than_the_grammar_is_none() -> None:
    assert ServerError("ERR [" + "A" * 33 + "] x").error_code is None
    assert ServerError("ERR [" + "A" * 32 + "] x").error_code == "A" * 32
