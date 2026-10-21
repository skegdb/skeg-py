"""SKEG_REQUIRE_SERVER=1 turns every way of not running the live tests into
a failure; without it they skip."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

HERE = Path(__file__).resolve().parent

LIVE = """
def test_live(resp_server):
    assert resp_server["port"]
"""
OFFLINE = """
def test_offline():
    pass
"""


@pytest.fixture
def suite(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> pytest.Pytester:
    for k in (
        "SKEG_SERVER_MANIFEST",
        "SKEG_REQUIRE_SERVER",
        "SKEG_BIN",
        "SKEG_RESP3_BIN",
    ):
        monkeypatch.delenv(k, raising=False)
    pytester.makeconftest((HERE / "conftest.py").read_text())
    shutil.copytree(HERE / "support", pytester.path / "support")
    pytester.syspathinsert()
    return pytester


def test_without_a_manifest_live_tests_skip(suite: pytest.Pytester) -> None:
    suite.makepyfile(test_a=LIVE)
    suite.runpytest().assert_outcomes(skipped=1)


def test_required_without_a_manifest_fails(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_REQUIRE_SERVER", "1")
    suite.makepyfile(test_a=LIVE)
    r = suite.runpytest()
    assert r.ret == pytest.ExitCode.TESTS_FAILED
    assert r.parseoutcomes().get("skipped", 0) == 0


def test_required_and_a_skip_inside_a_live_test_fails(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_REQUIRE_SERVER", "1")
    suite.makeconftest(
        (HERE / "conftest.py").read_text()
        + '\n\n@pytest.fixture(scope="session")\ndef server_manifest():\n    return None\n'
        + '\n\n@pytest.fixture(scope="session")\ndef resp_server(server_manifest):\n    pytest.skip("no")\n'
    )
    suite.makepyfile(test_a=LIVE)
    r = suite.runpytest()
    assert r.ret == pytest.ExitCode.TESTS_FAILED
    assert r.parseoutcomes().get("skipped", 0) == 0


def test_required_and_no_live_test_at_all_fails(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_REQUIRE_SERVER", "1")
    suite.makepyfile(test_a=OFFLINE)
    r = suite.runpytest()
    r.assert_outcomes(passed=1)
    assert r.ret == pytest.ExitCode.TESTS_FAILED
    r.stdout.fnmatch_lines(["*no live test passed*"])


def test_offline_tests_alone_pass_when_not_required(suite: pytest.Pytester) -> None:
    suite.makepyfile(test_a=OFFLINE)
    assert suite.runpytest().ret == pytest.ExitCode.OK


@pytest.mark.parametrize("legacy", ["SKEG_BIN", "SKEG_RESP3_BIN"])
def test_the_two_binary_variables_are_refused(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, legacy: str
) -> None:
    monkeypatch.setenv(legacy, "/usr/bin/true")
    suite.makepyfile(test_a=OFFLINE)
    r = suite.runpytest()
    assert r.ret == pytest.ExitCode.USAGE_ERROR
    r.stderr.fnmatch_lines([f"*{legacy}: replaced by SKEG_SERVER_MANIFEST*"])


def test_required_and_an_expected_failure_is_not_a_skip(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_REQUIRE_SERVER", "1")
    suite.makeconftest(
        (HERE / "conftest.py").read_text()
        + '\n\n@pytest.fixture(scope="session")\ndef server_manifest():\n    return None\n'
        + '\n\n@pytest.fixture(scope="session")\ndef resp_server(server_manifest):\n    return {"port": 1}\n'
    )
    suite.makepyfile(
        test_a=LIVE
        + """
import pytest

@pytest.mark.xfail(strict=True, reason="known")
def test_known(resp_server):
    assert False
"""
    )
    r = suite.runpytest()
    r.assert_outcomes(passed=1, xfailed=1)
    assert r.ret == pytest.ExitCode.OK


FAKE_SERVER = (
    '\n\n@pytest.fixture(scope="session")\ndef server_manifest():\n    return None\n'
    '\n\n@pytest.fixture(scope="session")\ndef resp_server(server_manifest):\n    return {"port": 1}\n'
)


def test_required_and_a_live_module_skipped_at_import_fails(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_REQUIRE_SERVER", "1")
    suite.makeconftest((HERE / "conftest.py").read_text() + FAKE_SERVER)
    suite.makepyfile(
        test_a=LIVE,
        test_b='import pytest\npytest.importorskip("no_such_module")\n'
        + LIVE.replace("test_live", "test_live_b"),
    )
    r = suite.runpytest()
    assert r.ret != pytest.ExitCode.OK
    r.stdout.fnmatch_lines(["*test_b.py skipped at collection*"])


def test_required_and_a_live_fixture_failing_under_xfail_fails(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_REQUIRE_SERVER", "1")
    suite.makeconftest(
        (HERE / "conftest.py").read_text()
        + FAKE_SERVER
        + '\n\n@pytest.fixture(scope="session")\ndef binary_server(server_manifest):\n    raise RuntimeError("crashed")\n'
    )
    suite.makepyfile(
        test_a=LIVE
        + """
import pytest

@pytest.mark.xfail(reason="known")
def test_known(binary_server):
    assert False
"""
    )
    r = suite.runpytest()
    assert r.ret == pytest.ExitCode.TESTS_FAILED


def test_required_and_live_tests_deselected_fails(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKEG_REQUIRE_SERVER", "1")
    suite.makeconftest((HERE / "conftest.py").read_text() + FAKE_SERVER)
    suite.makepyfile(test_a=LIVE + LIVE.replace("test_live", "test_live_2"))
    r = suite.runpytest("-k", "not test_live_2")
    assert r.ret == pytest.ExitCode.TESTS_FAILED
    r.stdout.fnmatch_lines(["*1 live test deselected*"])
