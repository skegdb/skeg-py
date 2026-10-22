"""Error hierarchy shared across binary + RESP backends."""

from __future__ import annotations


class SkegError(Exception):
    """Base for every error raised by this package."""


class NotConnected(SkegError):
    """Operation attempted on a client that is closed or not connected."""


class ProtocolError(SkegError):
    """Server returned a frame that violates the protocol contract.

    Triggered for malformed headers, unexpected response op codes, and
    truncated payloads. The connection is unusable after this and must
    be closed by the caller.
    """


class OutcomeUnknown(ProtocolError):
    """The request may have been sent, and no complete reply came back.

    Raised when a send fails or the reply is cut off, malformed, or later
    than the deadline. The server may or may not have applied the command;
    the client never retries it. The connection is closed.

    From a pipeline, `completed` holds the outcomes of the first
    `unknown_from` commands; every command from `unknown_from` on may or
    may not have been applied.
    """

    def __init__(
        self,
        message: str,
        completed: list[object] | None = None,
        unknown_from: int | None = None,
    ) -> None:
        super().__init__(message)
        self.completed = completed
        self.unknown_from = unknown_from


class ServerError(SkegError):
    """Server returned a typed error response.

    `code` is the protocol-level error byte (see skeg-proto Op::Err
    payload); `message` is the human-readable body the server sent, and
    `prefix` its first word on RESP (ERR, WRONGPASS, NOAUTH, ...).
    """

    def __init__(self, message: str, code: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.prefix = message.split(" ", 1)[0]


class ConfigMismatch(SkegError):
    """An existing index differs from the requested configuration."""

    def __init__(self, index: str, field: str, expected: object, found: object) -> None:
        super().__init__(
            f"vindex {index!r} has {field} {found!r}, expected {expected!r}"
        )
        self.index = index
        self.field = field
        self.expected = expected
        self.found = found


class PipelineStopped(SkegError):
    """A pipeline stopped on the caller's input: a command that does not
    encode, or an iterable that raised (the cause).

    Nothing was pending when it stopped, so the connection stays usable.
    `completed` holds the outcomes of the first `stopped_at` commands;
    none after them was sent.
    """

    def __init__(self, message: str, completed: list[object], stopped_at: int) -> None:
        super().__init__(message)
        self.completed = completed
        self.stopped_at = stopped_at


class MappingIncomplete(SkegError):
    """An external id's election was won, but its mapping did not appear
    within the wait.

    Its writer may still be running, or may have stopped between the
    election and the forward record: a timeout does not tell which. Nobody
    else takes the id over: what the winner wrote may already be in use.
    Repairing a stopped writer is an explicit operator step.
    """


class MappingCorrupt(SkegError):
    """A mapping record or counter is not what this protocol writes."""


class IdSpaceExhausted(SkegError):
    """The collection's id counter is past 2**63 - 1. Ids never wrap."""


class StaleSession(SkegError):
    """A view bound to a session token, used after the connection's
    identity moved (a login the server accepted). Nothing was sent."""


class DescriptorCorrupt(SkegError):
    """A collection descriptor that is not a canonical schema 1 record."""


class UnmanagedIndex(SkegError):
    """An index exists under the collection's name, but no collection was
    ever initialised there. Its data is not attributed to the caller."""


class IncompleteCollection(SkegError):
    """A collection's init election was won, but no descriptor appeared.
    The winner may still be writing: nobody resets the election."""


class StaleDescriptor(SkegError):
    """The descriptor no longer describes the live index (another
    incarnation, or another configuration). Nothing is overwritten."""


class NotSent(SkegError):
    """A batch item taken from the input but never sent: the batch stopped
    first. Nothing was applied for it."""


class Unresolved(SkegError):
    """A batch search the server answered whose hits were not all resolved
    to keys: the batch stopped first. It says nothing about the hits."""
