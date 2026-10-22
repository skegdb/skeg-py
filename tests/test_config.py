"""IndexConfig validation, offline."""

from __future__ import annotations

from pathlib import Path

import pytest

import skeg
from skeg.config import (
    Backend,
    IndexConfig,
    Kind,
    Metric,
    Persistence,
    check_index_name,
    check_supported,
)


def cfg(**kw: object) -> IndexConfig:
    base: dict[str, object] = {"dim": 8, "embedding_space": "openai/te3-small"}
    base.update(kw)
    return IndexConfig(**base)  # type: ignore[arg-type]


# ── defaults and coercion ────────────────────────────────────────────


def test_defaults_are_a_durable_tq2_disk_index() -> None:
    c = cfg()
    assert (c.kind, c.backend, c.persistence, c.l, c.metric) == (
        Kind.TQ2,
        Backend.DISK,
        Persistence.DURABLE,
        None,
        Metric.COSINE,
    )


def test_flat_defaults_to_ephemeral() -> None:
    assert cfg(backend="flat", kind="f32").persistence is Persistence.EPHEMERAL


def test_strings_become_enums() -> None:
    c = cfg(kind="int8", backend="disk", persistence="durable", metric="dot")
    assert (c.kind, c.metric) == (Kind.INT8, Metric.DOT)


@pytest.mark.parametrize("field", ["kind", "backend", "persistence", "metric"])
def test_unknown_enum_value_is_refused(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        cfg(**{field: "nope"})


def test_embedding_space_has_no_default() -> None:
    with pytest.raises(TypeError):
        IndexConfig(dim=8)  # type: ignore[call-arg]


# ── integers ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [True, False, 8.0, "8", None])
def test_dim_must_be_a_real_int(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        cfg(dim=bad)


@pytest.mark.parametrize("dim", [0, -4])
def test_dim_must_be_positive(dim: int) -> None:
    with pytest.raises(ValueError, match="dim"):
        cfg(dim=dim)


@pytest.mark.parametrize("bad", [True, 0, 64.0])
def test_l_type_and_sign(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        cfg(l=bad)


def test_flat_takes_no_l() -> None:
    with pytest.raises(ValueError, match="L"):
        cfg(backend="flat", l=64)


# ── the server's matrix ──────────────────────────────────────────────

# SKEG.CAPABILITIES of skeg 0.8.0, as the client decodes it.
CAPS_08: dict[bytes, object] = {
    b"kinds": [b"f32", b"int8", b"binary", b"tq1", b"tq2", b"tq4"],
    b"kind_constraints": [
        b"f32",
        [b"dim_multiple", 1],
        b"int8",
        [b"dim_multiple", 1],
        b"binary",
        [b"dim_multiple", 1],
        b"tq1",
        [b"dim_multiple", 8],
        b"tq2",
        [b"dim_multiple", 4],
        b"tq4",
        [b"dim_multiple", 2],
    ],
    b"backends": [b"flat", b"disk"],
    b"persistence": [b"ephemeral", b"durable"],
    b"limits": [b"max_dim", 65536, b"max_k", 4096, b"max_l", 8192],
}


def test_08_matrix_accepts_bounds() -> None:
    check_supported(cfg(dim=65536), CAPS_08)
    check_supported(cfg(l=8192), CAPS_08)
    check_supported(cfg(l=1), CAPS_08)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"dim": 65540}, "max_dim"),
        ({"l": 8193}, "max_l"),
        ({"kind": "tq1", "dim": 12}, "multiple"),
        ({"kind": "tq2", "dim": 6}, "multiple"),
        ({"kind": "tq4", "dim": 5}, "multiple"),
    ],
)
def test_08_matrix_refuses(kw: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        check_supported(cfg(**kw), CAPS_08)


def test_a_kind_the_server_does_not_list_is_refused() -> None:
    caps = {**CAPS_08, b"kinds": [b"tq2"]}
    with pytest.raises(ValueError, match="int8"):
        check_supported(cfg(kind="int8"), caps)


def test_a_newer_server_is_not_held_to_the_08_limits() -> None:
    caps = {**CAPS_08, b"limits": [b"max_dim", 131072, b"max_l", 8192]}
    check_supported(cfg(dim=100000), caps)


def test_a_server_without_a_matrix_is_left_to_refuse_itself() -> None:
    check_supported(cfg(dim=100000, kind="tq1"), {})


# ── metrics: requested, announced, effective ─────────────────────────


@pytest.mark.parametrize("metric", ["dot", "l2"])
def test_without_announced_metrics_only_cosine_can_be_created(metric: str) -> None:
    # 0.8 announces none, and its CREATE cannot express one.
    check_supported(cfg(), CAPS_08)
    with pytest.raises(ValueError, match="announces no metric"):
        check_supported(cfg(metric=metric), CAPS_08)


def test_an_announced_metric_is_accepted_and_others_refused() -> None:
    caps = {**CAPS_08, b"metrics": [b"cosine", b"dot"]}
    check_supported(cfg(metric="dot"), caps)
    check_supported(cfg(metric="cosine"), caps)
    with pytest.raises(ValueError, match="l2 is not offered"):
        check_supported(cfg(metric="l2"), caps)


# ── embedding_space ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad", ["", "a b", "tab\there", "x" * 256, "caffè", "nl\n", "\x7f", b"bytes"]
)
def test_embedding_space_rejects(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        cfg(embedding_space=bad)


def test_embedding_space_bounds() -> None:
    cfg(embedding_space="x")
    cfg(embedding_space="~" * 255)
    cfg(embedding_space="!")


# ── index names ──────────────────────────────────────────────────────


@pytest.mark.parametrize("good", ["a", "docs.v2", "A-b_c", "x" * 240])
def test_index_name_accepts(good: str) -> None:
    check_index_name(good)


@pytest.mark.parametrize("bad", ["", "a b", "a/b", "a..b", "x" * 241, "è", 3])
def test_index_name_rejects(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        check_index_name(bad)  # type: ignore[arg-type]


# ── packaging ────────────────────────────────────────────────────────


def test_package_is_typed() -> None:
    assert (Path(skeg.__file__).parent / "py.typed").is_file()


def test_public_names() -> None:
    for name in [
        "IndexConfig",
        "Kind",
        "Backend",
        "Persistence",
        "Metric",
        "Index",
        "ConfigMismatch",
    ]:
        assert hasattr(skeg, name), name
    assert skeg.VectorKind is not skeg.Kind
