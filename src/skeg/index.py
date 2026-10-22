"""Low-level index handle: INFO and ensure. No provenance."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import IndexConfig, Metric, check_index_name, check_supported
from .errors import ConfigMismatch, ServerError, SkegError
from .types import IndexInfo

if TYPE_CHECKING:
    from .resp import RespClient


class Index:
    def __init__(self, client: RespClient, name: str) -> None:
        check_index_name(name)
        self._client = client
        self.name = name

    def info(self) -> IndexInfo | None:
        """The effective configuration, or None when the index is absent.

        Only the server's own not-found reply for this name is absence;
        any other error is raised.
        """
        try:
            return self._client.vindex_info(self.name)
        except ServerError as e:
            if e.message.startswith(f"ERR vindex '{self.name}' not found;"):
                return None
            raise

    def ensure(self, config: IndexConfig) -> IndexInfo:
        """Create the index if absent, then check it matches `config`.

        The result is always read back with INFO: a CREATE's OK proves
        nothing when another client created the index first.
        """
        info = self.info()
        if info is None:
            if config.metric is not Metric.COSINE:
                raise ValueError(
                    f"metric {config.metric.value}: CREATE takes no metric, "
                    "and an index created now scores cosine"
                )
            check_supported(config, self._client.skeg_capabilities())
            try:
                self._client.vindex_create(
                    self.name,
                    config.dim,
                    kind=config.kind.value,
                    backend=config.backend.value,
                    persistence=config.persistence.value,  # type: ignore[union-attr]
                    l=config.l,
                    if_not_exists=True,
                )
            except ServerError:
                info = self.info()
                if info is not None:
                    _compare(self.name, config, info)
                raise
            info = self.info()
            if info is None:
                raise SkegError(
                    f"vindex {self.name!r} created but not there: dropped meanwhile?"
                )
        _compare(self.name, config, info)
        return info


def _compare(name: str, config: IndexConfig, info: IndexInfo) -> None:
    want: list[tuple[str, object, object]] = [
        ("dim", config.dim, info.dim),
        ("kind", config.kind.value, info.kind),
        ("backend", config.backend.value, info.backend),
        ("persistence", config.persistence.value, info.persistence),  # type: ignore[union-attr]
    ]
    if config.l is not None:
        want.append(("l", config.l, info.l))
    found = info.extra.get("metric", b"cosine")  # unreported: cosine
    if isinstance(found, bytes):
        found = found.decode("utf-8", "replace")
    want.append(("metric", config.metric.value, found))
    for field, expected, found in want:
        if expected != found:
            raise ConfigMismatch(name, field, expected, found)
