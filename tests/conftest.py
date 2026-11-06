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
    "auth_server",
}


# Live modules allowed to skip whole under SKEG_REQUIRE_SERVER=1, and why.
EXCLUDED = {"test_native_backend.py": "the PyO3 backend is excluded from 0.8"}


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
    config._skeg_live_deselected = 0  # type: ignore[attr-defined]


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
    # An xfail that never reached its body hides a fixture that failed.
    if report.when == "setup" and hasattr(report, "wasxfail") and _require():
        del report.wasxfail  # else pytest does not count the failure
        report.outcome = "failed"
        report.longrepr = (
            f"SKEG_REQUIRE_SERVER=1: live setup failed under xfail: {call.excinfo}"
        )
    if report.when == "call" and report.passed:
        item.config._skeg_live_passed += 1  # type: ignore[attr-defined]


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Iterator[None]:
    outcome = yield
    report = outcome.get_result()
    path = Path(str(collector.path))
    if not (_require() and report.skipped and path.is_file()):
        return
    if path.name in EXCLUDED or not any(f in path.read_text() for f in LIVE_FIXTURES):
        return
    report.outcome = "failed"
    report.longrepr = (
        f"SKEG_REQUIRE_SERVER=1: {path.name} skipped at collection: {report.longrepr}"
    )


def pytest_deselected(items: list[pytest.Item]) -> None:
    if items and _require():
        live = [i for i in items if LIVE_FIXTURES & set(getattr(i, "fixturenames", ()))]
        items[0].config._skeg_live_deselected += len(live)  # type: ignore[attr-defined]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not _require():
        return
    config = session.config
    if config._skeg_live_passed == 0:  # type: ignore[attr-defined]
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print("\nSKEG_REQUIRE_SERVER=1: no live test passed")
    if n := config._skeg_live_deselected:  # type: ignore[attr-defined]
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print(f"\nSKEG_REQUIRE_SERVER=1: {n} live test deselected")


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


@pytest.fixture(scope="session")
def cli_manifest() -> Manifest:
    """The skeg-cli binary that writes the auth store (`auth init`, `auth user
    create`): the store's format is the CLI's and the server's to agree on."""
    path = os.environ.get("SKEG_CLI_MANIFEST")
    if not path:
        msg = "set SKEG_CLI_MANIFEST to a skeg-cli manifest (schema 1)"
        if _require():
            pytest.fail(msg)
        pytest.skip(msg)
    return Manifest.load(Path(path))


# The tenant the live path logs in as, and its password.
TENANT_USER = ("ana", "live-path-pw-0")


@pytest.fixture
def auth_server(
    server_manifest: Manifest, cli_manifest: Manifest, tmp_path: Path
) -> Iterator[Server]:
    """A strict multi-tenant server with one tenant user, `TENANT_USER`, on a
    store the CLI wrote. Function scoped: the test owns it, restarts included."""
    import subprocess

    cli_manifest.verify()
    store = tmp_path / "auth.kdb"
    for who, pw in (("root", "live-root-pw-0"), TENANT_USER):
        f = tmp_path / f"{who}.pw"
        f.write_text(pw)
        f.chmod(0o600)
    cli = [str(cli_manifest.binary), "auth"]
    for cmd in (
        ["init", "--store", str(store), "--admin-user", "root", "--admin-tenant", "ops",
         "--password-file", str(tmp_path / "root.pw")],
        ["user", "create", "--store", str(store), "--user", TENANT_USER[0], "--tenant", "acme",
         "--password-file", str(tmp_path / f"{TENANT_USER[0]}.pw")],
    ):  # fmt: skip
        done = subprocess.run(cli + cmd, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, (cmd[:2], done.stdout, done.stderr)
    with start(
        server_manifest,
        "resp3",
        login=TENANT_USER,
        args=["--tenant-auth", str(store), "--tenant-strict"],
        env=SERVER_ENV,
    ) as srv:
        yield srv
