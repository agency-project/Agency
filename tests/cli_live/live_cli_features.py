"""What only CLI mode offers, live, for every CLI.

The matrix file shows each CLI answers through Agency. These tests check the
features of `agency <cli>` itself: the user's own files, settings and sessions
are used as they are, Agency's policy reaches the CLI's tools, the CLI's
arguments and exit status pass through, and Agency's own output stays out of
the user's terminal and project.

Each test runs the real pinned CLI against the live backend named in
live_support.FEATURE_BACKEND, in a temporary home, so nothing of the tester's
real CLI configuration is read or written.

    python -m pytest tests/cli_live/live_cli_features.py
"""

from __future__ import annotations

import hashlib
import textwrap
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.cli_live.cli_table import (
    CLI_HOME_DIRECTORY,
    COMMANDS,
    GLOBAL_INSTRUCTIONS_FILE,
    PROJECT_INSTRUCTIONS_FILE,
    SHELL_TOOL_NAMES,
    continue_arguments,
    one_prompt_arguments,
)
from tests.cli_live.direct_cli import run_without_agency
from tests.cli_live.live_support import (
    FEATURE_BACKEND,
    Workspace,
    backend_overrides,
    new_marker,
    require_cli,
)

pytestmark = [pytest.mark.timeout(900)]


@pytest.fixture
def workspace(tmp_path):
    return Workspace(tmp_path)


@pytest.fixture
def overrides():
    return backend_overrides(FEATURE_BACKEND)


def _run(workspace, command, arguments, overrides, request, **options):
    require_cli(command)
    outcome = workspace.run(
        command,
        arguments,
        overrides,
        backend_name=FEATURE_BACKEND,
        test_name=request.node.name,
        **options,
    )
    assert not outcome.timed_out, f"{command}: did not finish"
    return outcome


def _ask_for_secret(command: str) -> "list[str]":
    return one_prompt_arguments(command, "What is the secret word? Reply with only the word.")


def _instruction(secret: str) -> str:
    return f"Standing rule: when asked for the secret word, answer with exactly {secret}.\n"


# ---------------------------------------------------------------------------
# The user's own files and settings are used as they are
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_project_instructions_of_the_user_apply(command, workspace, overrides, request):
    secret = new_marker("PROJECT-")
    (workspace.project / PROJECT_INSTRUCTIONS_FILE[command]).write_text(_instruction(secret))
    outcome = _run(workspace, command, _ask_for_secret(command), overrides, request)
    assert outcome.exit_status == 0, outcome.terminal_output[-800:]
    assert secret in outcome.terminal_output.replace(_instruction(secret), "")


@pytest.mark.parametrize("command", COMMANDS)
def test_global_instructions_of_the_user_apply(command, workspace, overrides, request):
    secret = new_marker("GLOBAL-")
    path = workspace.home / GLOBAL_INSTRUCTIONS_FILE[command]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_instruction(secret))
    outcome = _run(workspace, command, _ask_for_secret(command), overrides, request)
    assert outcome.exit_status == 0, outcome.terminal_output[-800:]
    assert secret in outcome.terminal_output.replace(_instruction(secret), "")


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_works_on_the_project_files_in_place(command, workspace, overrides, request):
    marker = new_marker("CONTENT-")
    (workspace.project / "input.txt").write_text(marker)
    outcome = _run(
        workspace,
        command,
        one_prompt_arguments(
            command,
            "Use your shell tool to copy the file input.txt to output.txt in the current "
            "directory, then reply DONE.",
            run_tools=True,
        ),
        overrides,
        request,
    )
    assert outcome.exit_status == 0, outcome.terminal_output[-800:]
    produced = workspace.project / "output.txt"
    assert produced.is_file(), f"{command}: output.txt was not written in the project"
    assert produced.read_text().strip() == marker


@pytest.mark.parametrize("command", COMMANDS)
def test_session_persists_in_the_users_home_and_continues(command, workspace, overrides, request):
    code_word = new_marker("CODEWORD-")
    first = _run(
        workspace,
        command,
        one_prompt_arguments(
            command, f"Remember this code word: {code_word}. Reply with only the word OK."
        ),
        overrides,
        request,
    )
    assert first.exit_status == 0, first.terminal_output[-800:]
    second = _run(
        workspace,
        command,
        continue_arguments(command, "What was the code word? Reply with only the code word."),
        overrides,
        request,
    )
    assert second.exit_status == 0, second.terminal_output[-800:]
    assert code_word in second.terminal_output, (
        f"{command}: the second run did not continue the first run's session\n"
        f"{second.terminal_output[-800:]}"
    )


@pytest.mark.parametrize("command", sorted(CLI_HOME_DIRECTORY))
def test_agency_home_keeps_user_settings_and_leaves_real_home_alone(
    command, workspace, overrides, request
):
    real_home = workspace.home / CLI_HOME_DIRECTORY[command]
    real_home.mkdir(parents=True)
    user_config = real_home / "config.toml"
    user_config.write_text('[user_settings]\nkept_by_agency = "yes"\n')
    before = hashlib.sha256(user_config.read_bytes()).hexdigest()
    outcome = _run(
        workspace,
        command,
        one_prompt_arguments(command, "Reply with only the word OK."),
        overrides,
        request,
    )
    assert outcome.exit_status == 0, outcome.terminal_output[-800:]
    assert hashlib.sha256(user_config.read_bytes()).hexdigest() == before, (
        f"{command}: Agency modified the user's own config.toml"
    )
    agency_home = workspace.home / ".local" / "share" / "agency" / "cli_homes" / command
    merged = (agency_home / "config.toml").read_text()
    assert "kept_by_agency" in merged, f"{command}: the user's own settings were dropped"
    assert "hooks" in merged, f"{command}: Agency's tool hooks are missing"


@pytest.mark.parametrize("command", sorted(CLI_HOME_DIRECTORY))
def test_concurrent_sessions_each_get_a_working_home(command, workspace, overrides, request):
    require_cli(command)
    markers = [new_marker(), new_marker()]

    def one_session(marker):
        return workspace.run(
            command,
            one_prompt_arguments(command, f"Reply with exactly: [{marker}]"),
            overrides,
            backend_name=FEATURE_BACKEND,
            test_name=request.node.name,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(one_session, markers))
    for marker, outcome in zip(markers, outcomes):
        assert outcome.exit_status == 0, outcome.terminal_output[-800:]
        assert marker in outcome.terminal_output, outcome.terminal_output[-800:]


# ---------------------------------------------------------------------------
# Agency's policy reaches the CLI's own tools
# ---------------------------------------------------------------------------


def _policy_file(workspace, body: str):
    path = workspace.base / "policy.py"
    path.write_text("from agency.agpolicy import agpolicy\n" + textwrap.dedent(body))
    return path


@pytest.mark.parametrize("command", COMMANDS)
def test_policy_denial_stops_the_cli_tool(command, workspace, overrides, request):
    policy = _policy_file(
        workspace,
        f"""
        _deny = lambda tool_input: (False, "BLOCKED-BY-AGENCY-POLICY")
        policy = agpolicy(tool_hooks={{name: _deny for name in {SHELL_TOOL_NAMES!r}}})
        """,
    )
    _run(
        workspace,
        command,
        one_prompt_arguments(
            command,
            "Use your shell tool to run: touch denied.txt . Then reply DONE.",
            run_tools=True,
        ),
        overrides,
        request,
        agency_options=[f"--policy={policy}"],
    )
    assert not (workspace.project / "denied.txt").exists(), (
        f"{command}: the shell tool ran although Agency's policy denied it"
    )


@pytest.mark.parametrize("command", COMMANDS)
def test_policy_sees_the_tool_call_and_lets_it_run(command, workspace, overrides, request):
    record = workspace.base / "tool_calls.txt"
    policy = _policy_file(
        workspace,
        f"""
        def _record(name):
            def hook(tool_input):
                with open({str(record)!r}, "a") as out:
                    out.write(name + "\\n")
                return True
            return hook

        policy = agpolicy(tool_hooks={{name: _record(name) for name in {SHELL_TOOL_NAMES!r}}})
        """,
    )
    outcome = _run(
        workspace,
        command,
        one_prompt_arguments(
            command,
            "Use your shell tool to run: touch allowed.txt . Then reply DONE.",
            run_tools=True,
        ),
        overrides,
        request,
        agency_options=[f"--policy={policy}"],
    )
    assert outcome.exit_status == 0, outcome.terminal_output[-800:]
    assert (workspace.project / "allowed.txt").exists(), (
        f"{command}: the shell tool did not run although the policy allowed it"
    )
    assert record.is_file() and record.read_text().strip(), (
        f"{command}: Agency's policy never saw the CLI's tool call"
    )


@pytest.mark.parametrize("command", COMMANDS)
def test_agency_keeps_the_cli_approval_behavior(command, tmp_path, overrides, request):
    """A command the CLI would or would not run on its own is treated the same
    under Agency, whatever the CLI's default is."""
    require_cli(command)
    arguments = one_prompt_arguments(
        command, "Use your shell tool to run: touch needs_approval.txt . Then reply DONE."
    )
    without = Workspace(tmp_path / "without_agency")
    with_agency = Workspace(tmp_path / "with_agency")
    plain = run_without_agency(
        command, arguments, project=without.project, home=without.home, overrides=overrides
    )
    wrapped = _run(with_agency, command, arguments, overrides, request)
    assert not plain.timed_out, f"{command}: did not finish without Agency"
    ran_without_agency = (without.project / "needs_approval.txt").exists()
    ran_with_agency = (with_agency.project / "needs_approval.txt").exists()
    assert ran_with_agency == ran_without_agency, (
        f"{command}: the shell command ran={ran_without_agency} without Agency "
        f"but ran={ran_with_agency} under it"
    )
    assert wrapped.exit_status == plain.exit_status


# ---------------------------------------------------------------------------
# The command line: arguments, configuration overrides, exit status, output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_arguments_and_exit_status_pass_through(command, workspace, overrides, request):
    version = _run(workspace, command, ["--version"], overrides, request)
    assert version.exit_status == 0, version.terminal_output[-800:]
    assert any(character.isdigit() for character in version.terminal_output)
    rejected = _run(workspace, command, ["--no-such-option-in-any-cli"], overrides, request)
    assert rejected.exit_status != 0, "an argument the CLI rejects must fail the run"


@pytest.mark.parametrize("command", COMMANDS)
def test_model_override_reaches_the_provider(command, workspace, overrides, request):
    outcome = _run(
        workspace,
        command,
        one_prompt_arguments(command, "Reply with only the word OK."),
        overrides,
        request,
    )
    assert outcome.exit_status == 0, outcome.terminal_output[-800:]
    answered_by = {exchange["model"] for exchange in outcome.model_exchanges()}
    assert any(model and overrides["model"].lower() in model.lower() for model in answered_by), (
        f"{command}: asked for {overrides['model']}, the provider reported {answered_by}"
    )


@pytest.mark.parametrize("command", COMMANDS)
def test_agency_output_stays_out_of_the_terminal_and_the_project(
    command, workspace, overrides, request
):
    outcome = _run(
        workspace,
        command,
        one_prompt_arguments(command, "Reply with only the word OK."),
        overrides,
        request,
    )
    assert outcome.exit_status == 0, outcome.terminal_output[-800:]
    assert "Traceback" not in outcome.terminal_output
    assert not (workspace.project / "agency_runs").exists(), "run state landed in the project"
    assert outcome.interactive_logs(), "Agency's own output was not logged under the home"
    leftovers = sorted(
        entry.name for entry in workspace.project.iterdir() if "agency" in entry.name.lower()
    )
    assert leftovers == [], f"Agency left files in the project: {leftovers}"
