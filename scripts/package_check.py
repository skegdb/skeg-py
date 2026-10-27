"""Checks on the built package. Standard library only.

python scripts/package_check.py artifacts WHEEL SDIST
    the file lists and metadata of both artifacts, against the files
    git tracks under src/skeg.

python -I scripts/package_check.py installed VERSION CHECKOUT
    run with the venv's interpreter, outside the checkout: the import
    comes from site-packages, never from CHECKOUT.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import subprocess
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ("__pycache__", ".pyc", ".so", ".dylib", ".pyd", "tests/", "rust/")


def tracked() -> set[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "src/skeg"],
        check=True, capture_output=True, text=True,
    ).stdout.split()  # fmt: skip
    assert out, "no tracked files under src/skeg"
    return {f.removeprefix("src/") for f in out}


def version() -> str:
    import tomllib

    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def clean(names: list[str]) -> None:
    bad = [n for n in names if any(f in n for f in FORBIDDEN)]
    assert not bad, f"unexpected files: {bad}"


def artifacts(wheel: Path, sdist: Path) -> None:
    v, pkg = version(), tracked()
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        clean(names)
        info = f"skeg-{v}.dist-info/"
        assert {n for n in names if not n.startswith(info)} == pkg, sorted(
            set(names) ^ pkg
        )
        assert {n for n in names if n.startswith(info)} == {
            info + x for x in ("METADATA", "WHEEL", "RECORD", "licenses/LICENSE")
        }, names
        assert len(set(names)) == len(names), "duplicate archive members"
        rows = list(csv.reader(z.read(info + "RECORD").decode().splitlines()))
        listed = [r[0] for r in rows]
        assert len(set(listed)) == len(listed), "duplicate RECORD rows"
        assert set(listed) == set(names), (
            f"RECORD does not cover the wheel: {sorted(set(listed) ^ set(names))}"
        )
        for name, digest, size in rows:
            if name == info + "RECORD":
                assert (digest, size) == ("", ""), "RECORD hashes itself"
                continue
            data = z.read(name)
            algo, want = digest.split("=", 1)
            got = base64.urlsafe_b64encode(hashlib.new(algo, data).digest())
            assert (algo, got.rstrip(b"=").decode(), int(size)) == (
                "sha256", want, len(data)
            ), name  # fmt: skip
        whl = Parser().parsestr(z.read(info + "WHEEL").decode())
        assert whl.get_all("Tag") == ["py3-none-any"], whl.get_all("Tag")
        assert whl["Root-Is-Purelib"] == "true"
        meta = Parser().parsestr(z.read(info + "METADATA").decode())
    assert (meta["Name"], meta["Version"]) == ("skeg", v), (
        meta["Name"],
        meta["Version"],
    )
    assert meta["Requires-Python"] == ">=3.10", meta["Requires-Python"]
    assert meta["License-Expression"] == "Apache-2.0", meta["License-Expression"]
    base = [r for r in meta.get_all("Requires-Dist") or [] if "extra ==" not in r]
    assert not base, f"base dependencies: {base}"

    top = f"skeg-{v}/"
    with tarfile.open(sdist) as t:
        members = t.getmembers()
    names = [m.name for m in members if m.isfile()]
    clean(names)
    assert all(m.isfile() or m.isdir() for m in members), "links in the sdist"
    want = {top + "src/" + f for f in pkg} | {
        top + f
        for f in (
            "README.md",
            "LICENSE",
            "SECURITY.md",
            "pyproject.toml",
            "PKG-INFO",
            ".gitignore",
        )  # hatchling always adds it, for the wheel's build
    }
    assert set(names) == want, sorted(set(names) ^ want)
    print(f"artifacts ok: wheel {len(pkg)} package files, sdist {len(names)} files")


def installed(v: str, checkout: Path) -> None:
    import importlib
    import importlib.metadata
    import importlib.util
    import pkgutil

    co = checkout.resolve()
    assert not any(Path(p or ".").resolve().is_relative_to(co) for p in sys.path), (
        f"checkout on sys.path: {sys.path}"
    )
    import skeg

    here = Path(skeg.__file__).resolve()
    assert "site-packages" in here.parts and not here.is_relative_to(co), here
    assert importlib.metadata.version("skeg") == v
    assert (here.parent / "py.typed").is_file()
    missing = [n for n in skeg.__all__ if not hasattr(skeg, n)]
    assert not missing, f"__all__ names missing: {missing}"
    mods = [m.name for m in pkgutil.walk_packages(skeg.__path__, "skeg.")]
    for m in mods:
        importlib.import_module(m)
    assert importlib.util.find_spec("skeg._native") is None
    assert skeg._HAS_NATIVE is False  # type: ignore[attr-defined]
    for m in list(sys.modules):
        f = getattr(sys.modules[m], "__file__", None)
        assert not f or not Path(f).resolve().is_relative_to(co), (m, f)
    print(
        f"installed ok: {here.parent} ({len(skeg.__all__)} public names, "
        f"{len(mods)} modules, Python {sys.version.split()[0]})"
    )


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "artifacts":
        artifacts(Path(args[0]), Path(args[1]))
    elif cmd == "installed":
        installed(args[0], Path(args[1]))
    else:
        raise SystemExit(__doc__)
