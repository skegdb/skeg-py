"""Pytest fixtures.

The live tests run against one skeg binary, named by a manifest:

    SKEG_SERVER_MANIFEST=/path/manifest.json pytest

The manifest (schema 1) gives the binary's absolute path and SHA-256 and
the source commit it was built from; a binary whose hash differs is refused.
The same binary serves both fixtures, under `--protocol resp3` and
`--protocol native`.

Without a manifest the live tests skip. With `SKEG_REQUIRE_SERVER=1` they
cannot: a missing manifest fails their setup, a skipped live test is
reported as a failure, and a run in which no live test passed fails.

`SKEG_BIN` and `SKEG_RESP3_BIN` named two binaries before 0.8; they are
refused rather than guessed into a manifest.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from support.server import Manifest, Server, start

LIVE_FIXTURES = {
    "resp_server",
    "binary_server",
    "resp_admin_server",
    "binary_admin_server",
}


def _require() -> bool:
    return os.environ.get("SKEG_REQUIRE_SERVER") == "1"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "live: needs the skeg server named by SKEG_SERVER_MANIFEST"
    )
    legacy = [k for k in ("SKEG_BIN", "SKEG_RESP3_BIN") if k in os.environ]
    if legacy:
        raise pytest.UsageError(
            f"{', '.join(legacy)}: replaced by SKEG_SERVER_MANIFEST (one skeg binary, by path and sha256)"
        )
    config._skeg_live_passed = 0  # type: ignore[attr-defined]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if LIVE_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker("live")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo
) -> Iterator[None]:
    outcome = yield
    report = outcome.get_result()
    if item.get_closest_marker("live") is None:
        return
    # An expected failure (xfail, strict or not) is reported as skipped too;
    # it ran, so it is not the skip this gate refuses.
    if report.skipped and _require() and not hasattr(report, "wasxfail"):
        report.outcome = "failed"
        report.longrepr = f"SKEG_REQUIRE_SERVER=1: live test skipped: {report.longrepr}"
    if report.when == "call" and report.passed:
        item.config._skeg_live_passed += 1  # type: ignore[attr-defined]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _require() and session.config._skeg_live_passed == 0:  # type: ignore[attr-defined]
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print("\nSKEG_REQUIRE_SERVER=1: no live test passed")


@pytest.fixture(scope="session")
def server_manifest() -> Manifest:
    path = os.environ.get("SKEG_SERVER_MANIFEST")
    if not path:
        msg = "set SKEG_SERVER_MANIFEST to a server manifest (schema 1)"
        if _require():
            pytest.fail(msg)
        pytest.skip(msg)
    return Manifest.load(Path(path))


# Pinned, not the host's core count: the conformance cases' same-shard keys
# assume four shards, and the other tests should not vary with the machine.
SERVER_ENV = {"SKEG_SHARDS": "4"}


def _as_dict(srv: Server) -> dict[str, object]:
    return {
        "host": srv.host,
        "port": srv.port,
        "data_dir": srv.data_dir,
        "proc": srv.proc,
    }


@pytest.fixture(scope="session")
def resp_server(server_manifest: Manifest) -> Iterator[dict[str, object]]:
    with start(server_manifest, "resp3", env=SERVER_ENV) as srv:
        yield _as_dict(srv)


@pytest.fixture(scope="session")
def binary_server(server_manifest: Manifest) -> Iterator[dict[str, object]]:
    with start(server_manifest, "native", env=SERVER_ENV) as srv:
        yield _as_dict(srv)


# The operator commands (STATS, SHARDS, ...) answer only an admin. Without
# --tenant-auth that is a loopback peer under --admin-channel loopback.
ADMIN = ["--admin-channel", "loopback"]


@pytest.fixture(scope="session")
def resp_admin_server(server_manifest: Manifest) -> Iterator[dict[str, object]]:
    with start(server_manifest, "resp3", args=ADMIN, env=SERVER_ENV) as srv:
        yield _as_dict(srv)


@pytest.fixture(scope="session")
def binary_admin_server(server_manifest: Manifest) -> Iterator[dict[str, object]]:
    with start(server_manifest, "native", args=ADMIN, env=SERVER_ENV) as srv:
        yield _as_dict(srv)
