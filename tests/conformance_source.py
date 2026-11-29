"""Where the runners read the case files: tests/conformance/, written by
scripts/sync_conformance.py from one server commit, or SKEG_CONFORMANCE_DIR.
Either way each file must hash to PROVENANCE.json; a differing copy fails the
collection instead of being run."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent / "conformance"
PROVENANCE = json.loads((HERE / "PROVENANCE.json").read_text())


class CaseFileDiffers(Exception):
    """A case file that is not the one PROVENANCE.json records."""


def case_file(name: str) -> Path:
    root = Path(os.environ.get("SKEG_CONFORMANCE_DIR") or HERE)
    p = root / name
    want = PROVENANCE["files"][name]
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != want:
        raise CaseFileDiffers(
            f"{p}: sha256 {got}, PROVENANCE.json records {want} "
            f"(server {PROVENANCE['server_commit']}); run scripts/sync_conformance.py"
        )
    return p


def load(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in case_file(name).read_text().splitlines()
        if line.strip()
    ]
