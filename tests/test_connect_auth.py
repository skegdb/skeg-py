"""connect(): credentials go in HELLO AUTH, from arguments or the CLI's
environment names, and the password reaches no message."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import skeg
from skeg.errors import ServerError
from skeg.resp import RespClient
from test_vector_api_08 import Peer

HELLO_OK = b"%1\r\n+server\r\n+skeg\r\n"
SECRET = "s3cret-è-pw"


@pytest.fixture
def peer(monkeypatch: pytest.MonkeyPatch):
    for k in list(os.environ):
        if k.startswith("SKEG_CLIENT__"):
            monkeypatch.delenv(k)

    def make(*replies: bytes) -> Peer:
        p = Peer(*replies)
        monkeypatch.setattr(
            RespClient, "connect", classmethod(lambda cls, *a, **kw: p.client)
        )
        return p

    return make


def secret_file(tmp_path: Path, text: str, mode: int = 0o600) -> Path:
    f = tmp_path / "pw"
    f.write_text(text)
    f.chmod(mode)
    return f


def test_no_credentials_no_auth(peer) -> None:
    p = peer(HELLO_OK)
    skeg.connect()
    assert p.sent()[0] == [b"HELLO", b"3"]


def test_user_and_password_go_in_hello(peer) -> None:
    p = peer(HELLO_OK)
    skeg.connect(user="ana", password=SECRET)
    assert p.sent()[0] == [b"HELLO", b"3", b"AUTH", b"ana", SECRET.encode()]


def test_a_password_file_loses_one_trailing_newline(peer, tmp_path: Path) -> None:
    p = peer(HELLO_OK)
    skeg.connect(user="ana", password_file=secret_file(tmp_path, SECRET + "\n"))
    assert p.sent()[0][-1] == SECRET.encode()


def test_the_cli_environment_names_are_read(peer, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SKEG_CLIENT__USER", "ana")
    monkeypatch.setenv("SKEG_CLIENT__PASSWORD_FILE", str(secret_file(tmp_path, SECRET)))
    p = peer(HELLO_OK)
    skeg.connect()
    assert p.sent()[0][2:] == [b"AUTH", b"ana", SECRET.encode()]


def test_arguments_win_over_the_environment(peer, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SKEG_CLIENT__USER", "env-user")
    monkeypatch.setenv("SKEG_CLIENT__PASSWORD_FILE", str(tmp_path / "absent"))
    p = peer(HELLO_OK)
    skeg.connect(user="ana", password=SECRET)
    assert p.sent()[0][2:] == [b"AUTH", b"ana", SECRET.encode()]


@pytest.mark.parametrize(
    "kw",
    [
        {"user": "ana"},
        {"password": SECRET},
        {"user": "ana", "password": SECRET, "password_file": "/x"},
        {"user": "", "password": SECRET},
        {"user": "ana", "password": ""},
    ],
)
def test_incomplete_or_doubled_credentials_send_nothing(peer, kw: dict) -> None:
    p = peer()
    with pytest.raises(ValueError) as e:
        skeg.connect(**kw)
    assert SECRET not in str(e.value)
    assert p.sent() == []


@pytest.mark.parametrize(
    ("text", "mode", "match"),
    [
        (SECRET, 0o640, "group or others"),
        (SECRET, 0o604, "group or others"),
        ("\n", 0o600, "empty"),
        ("x" * (64 * 1024 + 1), 0o600, "64 KiB"),
    ],
)
def test_a_password_file_the_cli_would_refuse_is_refused(
    peer, tmp_path: Path, text: str, mode: int, match: str
) -> None:
    p = peer()
    with pytest.raises(ValueError, match=match) as e:
        skeg.connect(user="ana", password_file=secret_file(tmp_path, text, mode))
    assert SECRET not in str(e.value)
    assert p.sent() == []


def test_a_symlinked_password_file_is_refused(peer, tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to(secret_file(tmp_path, SECRET))
    p = peer()
    with pytest.raises(ValueError, match="symlink"):
        skeg.connect(user="ana", password_file=link)
    assert p.sent() == []


def test_a_refused_login_names_no_password_and_closes(peer) -> None:
    p = peer(b"-WRONGPASS invalid username-password pair or user is disabled.\r\n")
    with pytest.raises(ServerError) as e:
        skeg.connect(user="ana", password=SECRET)
    for text in (str(e.value), repr(e.value), str(e.value.args)):
        assert SECRET not in text
    assert p.client._sock.fileno() == -1, "the connection is closed"
