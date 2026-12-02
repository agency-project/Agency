"""An attended CLI session: the real CLI on the caller's own terminal.

Unlike a managed attempt, nothing here drives the CLI: no prompt is
submitted, no completion is awaited and no PTY is allocated. The daemon
launches the CLI under its tracer with the terminal it inherited and the
attempt lasts until the CLI exits.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..base import AttemptResult


@dataclass
class AttachedCommand:
    argv: "list[str]"
    env: "dict[str, str]"
    cwd: str
    # Private scratch state for this launch (hook call records, catalogs).
    state_dir: "Path | None" = None
    cleanups: "list[Callable[[], None]]" = field(default_factory=list)

    def cleanup(self) -> None:
        for callback in reversed(self.cleanups):
            callback()
        if self.state_dir is not None:
            shutil.rmtree(self.state_dir, ignore_errors=True)


def new_state_dir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def policy_environment(runtime, state_dir: Path) -> "dict[str, str]":
    """What the permission hook needs to reach this attempt's host services.

    ``AGPOLICY_NATIVE_APPROVALS`` makes an Agency allow silent, so the CLI's
    own approval prompts still decide whether a tool runs."""
    return {
        "AGPOLICY_BASE_URL": runtime.harness_base_url,
        "AGPOLICY_TOKEN": runtime.token,
        "AGPOLICY_STATE_DIR": str(state_dir),
        "AGPOLICY_NATIVE_APPROVALS": "1",
    }


def run_attached_attempt(adapter, runtime) -> AttemptResult:
    from ...ptrace.supervisor import agProxyPtrace

    launch = adapter.prepare_attached(runtime)
    handle = None
    try:
        handle = agProxyPtrace(runtime.agconfig, allow_initial_exec=True).launch(
            launch.argv,
            launch.env,
            cwd=launch.cwd,
            inherit_stdio=True,
            policy=runtime.syscall_policy,
            ag=None,
            on_job_stop=runtime.on_job_stop,
        )
        runtime.register_control_handle(handle)
        _stdout, _stderr, exit_code = handle.wait()
    except BaseException:
        if handle is not None:
            handle.close()
        launch.cleanup()
        raise
    try:
        # Background processes the CLI left running must not outlive the session.
        handle.close()
    finally:
        launch.cleanup()
    ok = exit_code == 0
    return AttemptResult(
        ok=ok,
        exit_code=exit_code,
        error_message="" if ok else f"{os.path.basename(launch.argv[0])} exited with {exit_code}",
    )
