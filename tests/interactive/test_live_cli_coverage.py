"""The live CLI tests cover every harness that has a CLI mode launch.

tests/cli_live runs for each harness in `CLI_MODE_HARNESSES`, which the
product's adapter registry decides. These checks run without credentials or
CLIs and fail when a harness would be left out of that run, or when the live
tests cannot drive one of its CLIs.
"""

from __future__ import annotations

import pytest

from agency.harness.adapters.base import HarnessAdapter
from tests.cli_live import cli_table
from tests.product_space import CLI_MODE_HARNESSES, HARNESSES, adapter_class


def _has_cli_mode_launch(harness: str) -> bool:
    return adapter_class(harness).cli_mode_overlay is not HarnessAdapter.cli_mode_overlay


@pytest.mark.parametrize("harness", HARNESSES)
def test_a_harness_has_an_interactive_command_exactly_when_it_has_a_cli_mode_launch(harness):
    has_command = harness in cli_table.COMMAND_OF_HARNESS
    assert has_command == _has_cli_mode_launch(harness), (
        f"{harness}: an interactive command and a CLI mode launch go together"
        f" (command: {has_command}, launch: {_has_cli_mode_launch(harness)})"
    )


@pytest.mark.parametrize("harness", HARNESSES)
def test_the_live_cli_tests_run_exactly_the_harnesses_with_a_cli_mode_launch(harness):
    assert (harness in CLI_MODE_HARNESSES) == (
        _has_cli_mode_launch(harness) and bool(adapter_class(harness)._HARNESS)
    )


@pytest.mark.parametrize("harness", CLI_MODE_HARNESSES)
def test_the_live_cli_tests_know_how_to_drive_every_cli_mode_harness(harness):
    assert harness in cli_table.COMMAND_OF_HARNESS
    assert harness in cli_table.GLOBAL_INSTRUCTIONS_FILE
    assert harness in cli_table.PROJECT_INSTRUCTIONS_FILE
    for run_tools in (False, True):
        assert cli_table.one_prompt_arguments(harness, "prompt", run_tools=run_tools)
        assert cli_table.continue_arguments(harness, "prompt", run_tools=run_tools)


def test_every_cli_mode_harness_is_driven_by_exactly_one_command():
    commands = [cli_table.COMMAND_OF_HARNESS[harness] for harness in CLI_MODE_HARNESSES]
    assert len(set(commands)) == len(commands)
