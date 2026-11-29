"""The case files come from one server commit, and a copy that differs from
what PROVENANCE.json records is refused, not run."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import conformance_source as src


def test_the_vendored_files_are_the_recorded_ones() -> None:
    for name in src.PROVENANCE["files"]:
        assert src.case_file(name).parent == src.HERE
    assert len(src.PROVENANCE["server_commit"]) == 40


def test_a_differing_copy_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in src.PROVENANCE["files"]:
        shutil.copy(src.HERE / name, tmp_path / name)
    monkeypatch.setenv("SKEG_CONFORMANCE_DIR", str(tmp_path))
    assert src.case_file("resp3-cases.jsonl").parent == tmp_path
    with open(tmp_path / "resp3-cases.jsonl", "a") as f:
        f.write('{"id": "an.edit", "cmd": ["PING"], "want": {"simple": "PONG"}}\n')
    with pytest.raises(src.CaseFileDiffers, match="run scripts/sync_conformance.py"):
        src.case_file("resp3-cases.jsonl")
