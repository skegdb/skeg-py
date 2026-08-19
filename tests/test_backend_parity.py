"""The PyO3 backend must not silently drift from the pure-Python one.

`skeg.client(prefer_native=True)` hands back the PyO3 `BinaryClient` when
the compiled extension is installed, so any method the pure-Python client
has and the native one lacks is a hole a caller falls into at runtime.

This test names the known gap explicitly. When the native backend catches
up, the assertion below starts failing and tells you to shrink the list.
"""
from __future__ import annotations

import pytest

from skeg.binary import BinaryClient


# Methods the native backend does not implement yet. It wraps the published
# skeg-client 0.1.x, and these arrived in 0.2 (native protocol v2); the gap
# closes when the crate is published and this crate's dependency is bumped.
KNOWN_GAP = frozenset({
    "stats",
    "native_hello",
    "supports_kind",
})


def public_methods(obj: type) -> set[str]:
    return {
        name for name in dir(obj)
        if not name.startswith("_") and callable(getattr(obj, name, None))
    }


def undocumented_gap(pure: set[str], native: set[str],
                     known: frozenset[str] = KNOWN_GAP) -> set[str]:
    """Methods the native backend lacks without a documented reason."""
    return pure - native - known


def stale_gap_entries(native: set[str],
                      known: frozenset[str] = KNOWN_GAP) -> set[str]:
    """KNOWN_GAP entries the native backend has since implemented."""
    return known & native


# ── the comparison itself, checked without the compiled extension ──────────


class _Pure:
    def get(self): ...
    def stats(self): ...
    def _private(self): ...
    attribute = 3


class _NativeMissingOne:
    def get(self): ...
    # no stats(): that is the documented gap


class _NativeCaughtUp:
    def get(self): ...
    def stats(self): ...


def test_public_methods_ignores_privates_and_attributes() -> None:
    assert public_methods(_Pure) == {"get", "stats"}


def test_documented_gap_is_not_reported() -> None:
    gap = undocumented_gap(
        public_methods(_Pure), public_methods(_NativeMissingOne),
        known=frozenset({"stats"}),
    )
    assert gap == set()


def test_undocumented_gap_is_reported() -> None:
    gap = undocumented_gap(
        public_methods(_Pure), public_methods(_NativeMissingOne),
        known=frozenset(),
    )
    assert gap == {"stats"}


def test_a_closed_gap_is_reported_as_stale() -> None:
    stale = stale_gap_entries(
        public_methods(_NativeCaughtUp), known=frozenset({"stats"})
    )
    assert stale == {"stats"}


# ── the real comparison, when the extension is installed ───────────────────


def _native_client() -> type:
    native = pytest.importorskip("skeg._native", reason="PyO3 backend not installed")
    return native.BinaryClient


def test_native_backend_covers_the_pure_python_surface() -> None:
    missing = undocumented_gap(
        public_methods(BinaryClient), public_methods(_native_client())
    )
    assert not missing, (
        f"the PyO3 backend is missing {sorted(missing)}; either implement them "
        f"in rust/src/lib.rs or add them to KNOWN_GAP with a reason"
    )


def test_known_gap_is_still_a_gap() -> None:
    """Stops KNOWN_GAP from outliving the gap it documents."""
    stale = stale_gap_entries(public_methods(_native_client()))
    assert not stale, (
        f"{sorted(stale)} now exist in the PyO3 backend; remove them from "
        f"KNOWN_GAP"
    )
