"""Image-materialized container checkpoint mechanism."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..observability.profiler import agprof


class CheckpointCapabilityError(RuntimeError):
    """The requested backend cannot preserve the sandbox's state on this host."""


@dataclass(frozen=True)
class CheckpointHandle:
    backend: str
    runtime: str
    container: str
    reference: str
    stats: dict = field(default_factory=dict, compare=False)


class CheckpointBackend(Protocol):
    def checkpoint(self, sandbox, tag: "str | None" = None) -> "CheckpointHandle | None": ...
    def restore(self, sandbox, checkpoint: "CheckpointHandle") -> None: ...
    def delete_checkpoint(self, sandbox, checkpoint: "CheckpointHandle") -> None: ...


def _annotate(sandbox, backend):
    agprof.annotate(sandbox_runtime=sandbox._runtime, checkpoint_backend=backend)


class ImageCommitCheckpoint:
    def checkpoint(self, sandbox, tag=None):
        with agprof.span("checkpoint.total"):
            _annotate(sandbox, "image_commit")
            with agprof.span("checkpoint.fs_snapshot"):
                _annotate(sandbox, "image_commit")
                if not sandbox._commit_image(tag):
                    return None
            return CheckpointHandle(
                "image_commit", sandbox._runtime, sandbox._name, sandbox._checkpoint_image
            )

    def restore(self, sandbox, checkpoint):
        with agprof.span("restore.total"):
            _annotate(sandbox, "image_commit")
            with agprof.span("restore.fs"):
                sandbox._restore_image(checkpoint.reference)

    def delete_checkpoint(self, sandbox, checkpoint):
        sandbox._rmi(checkpoint.reference, force=True)
