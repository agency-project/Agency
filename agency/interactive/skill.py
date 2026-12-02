"""The skill an attended session runs under."""

from __future__ import annotations

from ..agpolicy import agpolicy
from ..agskill import agskill
from ..harness.protocol import AttachedLaunch


class agattachedskill(agskill):
    """A skill with no prompt: the engine hands the terminal to the CLI and
    waits for it to exit. ``attached_launch`` is what marks it as attended."""

    def __init__(
        self,
        workspace_dir: str,
        cli_args: "list[str]",
        policy: "agpolicy | None" = None,
    ) -> None:
        super().__init__(name="interactive", prompt="", policy=policy)
        self.attached_launch = AttachedLaunch(
            workspace_dir=str(workspace_dir), cli_args=list(cli_args)
        )
