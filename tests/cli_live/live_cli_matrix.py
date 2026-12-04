"""Every CLI in CLI mode x every live LLM backend, on the host sandbox.

`agency <cli>` runs the real pinned CLI in a project directory with a home of
its own; the prompt is given on the CLI's own command line so the screen
never has to be read. Each cell checks that the CLI answered, and that its
model traffic went through Agency's model handler to the real provider
instead of the CLI's own login.

Credentials come from the environment (see tests/live/live_backends.py); a
backend without credentials or a CLI that is not installed skips its cell.

    python -m pytest tests/cli_live/live_cli_matrix.py
"""

from __future__ import annotations

import pytest

from tests.cli_live.cli_table import COMMANDS, one_prompt_arguments
from tests.cli_live.live_support import (
    ALL_BACKENDS,
    Workspace,
    backend_overrides,
    new_marker,
    require_cli,
)

pytestmark = [pytest.mark.timeout(600)]


@pytest.mark.parametrize("backend_name", ALL_BACKENDS)
@pytest.mark.parametrize("command", COMMANDS)
def test_cli_answers_through_agency_to_the_real_provider(command, backend_name, tmp_path):
    overrides = backend_overrides(backend_name)
    require_cli(command)
    marker = new_marker()
    outcome = Workspace(tmp_path).run(
        command,
        one_prompt_arguments(
            command, f"Reply with exactly this token and nothing else: [{marker}]"
        ),
        overrides,
        backend_name=backend_name,
        test_name=f"matrix[{command}-{backend_name}]",
    )
    assert not outcome.timed_out, f"{command}->{backend_name}: did not finish"
    assert outcome.exit_status == 0, (
        f"{command}->{backend_name}: exit status {outcome.exit_status}\n"
        f"{outcome.terminal_output[-800:]}"
    )
    assert marker in outcome.terminal_output, (
        f"{command}->{backend_name}: the CLI never printed {marker}\n"
        f"{outcome.terminal_output[-800:]}"
    )
    exchanges = outcome.model_exchanges()
    assert any(exchange["usage"].get("prompt_tokens", 0) > 0 for exchange in exchanges), (
        f"{command}->{backend_name}: no model reply with usage was recorded by the host, "
        "so the CLI did not use Agency's model handler"
    )
