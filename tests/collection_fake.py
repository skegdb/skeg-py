"""A fake server for the open machine: KV, one index per name, faults.

`faults[i]` fails the i-th write (INCR, SET, CREATE): "before" refuses it,
"after" applies it and loses the reply. INCR refuses past 2**63-1 like
the server's i64.
"""

from __future__ import annotations

from skeg.config import IndexConfig
from skeg.errors import OutcomeUnknown, ServerError
from skeg.types import IndexInfo

ID_MAX = 2**63 - 1


class FakeServer:
    def __init__(
        self, faults: dict[int, str] | None = None, caps: dict | None = None
    ) -> None:  # type: ignore[type-arg]
        self.data: dict[bytes, bytes] = {}
        self.indexes: dict[str, IndexInfo] = {}
        self.next_inc = 1
        self.faults = faults or {}
        self.caps = caps if caps is not None else {b"kinds": [b"tq2", b"int8"]}
        self.ops: list[tuple[str, object]] = []
        self._writes = 0

    def _write(self, op: str, arg: object, apply) -> object:  # type: ignore[no-untyped-def]
        self.ops.append((op, arg))
        fault = self.faults.get(self._writes)
        self._writes += 1
        if fault == "before":
            raise ServerError("ERR refused")
        out = apply()
        if fault == "after":
            raise OutcomeUnknown("reply lost")
        return out

    # KV
    def get(self, key: bytes) -> bytes | None:
        self.ops.append(("get", key))
        return self.data.get(key)

    def set(self, key: bytes, value: bytes) -> None:
        self._write("set", key, lambda: self.data.__setitem__(key, value))

    def incr(self, key: bytes) -> int:
        def apply() -> int:
            n = int(self.data.get(key, b"0")) + 1
            if n > ID_MAX:
                raise ServerError(
                    "ERR [INTEGER_OVERFLOW] increment or decrement would overflow"
                )
            self.data[key] = str(n).encode()
            return n

        return self._write("incr", key, apply)  # type: ignore[return-value]

    # index
    def index(self, name: str) -> _Index:
        return _Index(self, name)

    def skeg_capabilities(self) -> dict:  # type: ignore[type-arg]
        self.ops.append(("caps", None))
        return self.caps

    def vindex_create(self, name: str, dim: int, **kw: object) -> None:
        def apply() -> None:
            cur = self.indexes.get(name)
            if cur is None:
                self.indexes[name] = info_for(
                    name, dim, f"inc{self.next_inc}", kw.get("metric")
                )
                self.next_inc += 1
            elif cur.dim != dim:
                raise ServerError(f"ERR vindex '{name}' exists with a different dim")

        self._write("create", (name, dim, kw.get("metric")), apply)

    def drop(self, name: str) -> None:
        self.indexes.pop(name, None)


class _Index:
    def __init__(self, s: FakeServer, name: str) -> None:
        self.s, self.name = s, name

    def info(self) -> IndexInfo | None:
        self.s.ops.append(("info", self.name))
        return self.s.indexes.get(self.name)


def info_for(name: str, dim: int, inc: str, metric: object = None) -> IndexInfo:
    extra = {"metric": metric.encode()} if isinstance(metric, str) else {}
    return IndexInfo(
        dim=dim, kind="tq2", backend="disk", persistence="durable", l=64,
        count=0, incarnation=inc, extra=extra,
    )  # fmt: skip


def cfg(dim: int = 4, **kw: object) -> IndexConfig:
    return IndexConfig(dim=dim, embedding_space=str(kw.pop("space", "m")), **kw)  # type: ignore[arg-type]


class DataServer(FakeServer):
    """FakeServer with vectors: VSET, VGET, VDEL count as writes (VGET not)."""

    def __init__(
        self, faults: dict[int, str] | None = None, replies: dict | None = None
    ) -> None:  # type: ignore[type-arg]
        super().__init__(faults)
        self.vectors: dict[int, bytes] = {}
        self.payloads: dict[int, bytes | None] = {}
        self.replies = (
            replies or {}
        )  # write index -> ServerError text instead of applying

    def _write(self, op: str, arg: object, apply) -> object:  # type: ignore[no-untyped-def]
        text = self.replies.get(self._writes)
        if text is not None:
            self.ops.append((op, arg))
            self._writes += 1
            raise ServerError(text)
        return super()._write(op, arg, apply)

    def vset(
        self, name: str, i: int, raw: bytes, *, payload: bytes | None = None
    ) -> None:
        def apply() -> None:
            self.vectors[i] = raw
            self.payloads[i] = payload

        self._write("vset", i, apply)

    def vget(self, name: str, i: int) -> bytes | None:
        self.ops.append(("vget", i))
        return self.vectors.get(i)

    def vdel(self, name: str, i: int) -> int:
        return self._write(
            "vdel", i, lambda: int(self.vectors.pop(i, None) is not None)
        )  # type: ignore[return-value]
