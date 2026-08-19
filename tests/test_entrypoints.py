"""The package's two entry points, and which protocol each one opens.

`skeg.connect()` is the recommended way in: RESP3, the protocol carrying
the full command surface. `skeg.client()` selects a *binary-protocol*
backend and is the narrower door. Getting these mixed up silently sends a
caller to the wrong port with 16 fewer methods, so both are pinned here.
"""
from __future__ import annotations

import pytest

import skeg
from skeg import BinaryClient, RespClient


def test_connect_opens_resp3(resp_server: dict) -> None:
    c = skeg.connect(str(resp_server["host"]), int(resp_server["port"]))
    try:
        assert isinstance(c, RespClient)
        # Already negotiated: a caller should not have to send HELLO itself.
        assert c.version == 3
        c.set(b"entrypoint", b"resp3")
        assert c.get(b"entrypoint") == b"resp3"
    finally:
        c.close()


def test_connect_can_stay_on_resp2(resp_server: dict) -> None:
    c = skeg.connect(str(resp_server["host"]), int(resp_server["port"]), protocol=2)
    try:
        assert c.version == 2
        c.set(b"entrypoint2", b"resp2")
        assert c.get(b"entrypoint2") == b"resp2"
    finally:
        c.close()


def test_connect_defaults_to_the_resp3_port() -> None:
    """Wrong default port is the failure mode this guards: 6379, not 7379."""
    import inspect

    sig = inspect.signature(skeg.connect)
    assert sig.parameters["port"].default == 6379


def test_client_opens_the_binary_protocol(binary_server: dict) -> None:
    c = skeg.client(str(binary_server["host"]), int(binary_server["port"]),
                    prefer_native=False)
    try:
        assert isinstance(c, BinaryClient)
        c.set(b"entrypoint", b"binary")
        assert c.get(b"entrypoint") == b"binary"
    finally:
        c.close()


def test_client_defaults_to_the_binary_port() -> None:
    import inspect

    sig = inspect.signature(skeg.client)
    assert sig.parameters["port"].default == 7379


def test_the_two_entry_points_are_not_interchangeable() -> None:
    """They speak different wires on different ports; the names must not
    suggest otherwise to anyone reading dir(skeg)."""
    assert skeg.connect is not skeg.client
    assert "RESP3" in (skeg.connect.__doc__ or "")
    assert "binary" in (skeg.client.__doc__ or "").lower()
