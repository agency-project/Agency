"""Every CLI in CLI mode x every live LLM target, on the host sandbox.

`agency <cli>` runs the real pinned CLI in a project directory with a home of
its own; the prompt is given on the CLI's own command line so the screen
never has to be read. Each cell checks that the CLI answered, and that its
model traffic went through Agency's model handler to the real provider
instead of the CLI's own login.

The CLIs are the harnesses with a CLI mode launch and the targets are
tests/product_space.py's live LLM targets, so a harness or target added there
is covered with no edit here. Credentials come from the environment (see
tests/live/live_backends.py); a missing credential or CLI install fails its
cell.

    python -m pytest tests/cli_live/live_cli_matrix.py
"""

from __future__ import annotations

import pytest

from tests.cli_live.cli_table import one_prompt_arguments
from tests.cli_live.live_support import Workspace, new_marker, require_cli, target_overrides

pytestmark = [pytest.mark.timeout(600)]


def test_cli_answers_through_agency_to_the_real_provider(cli_harness, live_target, tmp_path):
    cell = f"{cli_harness}->{live_target.id}"
    overrides = target_overrides(live_target)
    require_cli(cli_harness)
    marker = new_marker()
    outcome = Workspace(tmp_path).run(
        cli_harness,
        one_prompt_arguments(
            cli_harness, f"Reply with exactly this token and nothing else: [{marker}]"
        ),
        overrides,
        backend_name=live_target.backend,
        test_name=f"matrix[{cli_harness}-{live_target.id}]",
    )
    assert not outcome.timed_out, f"{cell}: did not finish"
    assert outcome.exit_status == 0, (
        f"{cell}: exit status {outcome.exit_status}\n{outcome.terminal_output[-800:]}"
    )
    assert marker in outcome.terminal_output, (
        f"{cell}: the CLI never printed {marker}\n{outcome.terminal_output[-800:]}"
    )
    exchanges = outcome.model_exchanges()
    assert any(exchange["usage"].get("prompt_tokens", 0) > 0 for exchange in exchanges), (
        f"{cell}: no model reply with usage was recorded by the host, "
        "so the CLI did not use Agency's model handler"
    )
