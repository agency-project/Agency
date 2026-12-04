"""Replays a real bug_localization recording through the full agent lifecycle using the Mock backend.

Runs against golden_image (python:3.12-slim), not the SWE-bench image the recordings were
made against. This works because replay matches by position, not by what a tool call returns
(agency/llm/mock.py), so a tool call against the wrong filesystem can fail, but replay
hands back the next recorded answer anyway.

Data needed: tests/fixtures/bug_localization/<harness>/{recording.sqlite3,result.json} for every
registered harness, instance django__django-11066. The first three were frozen from
agency-benchmarks/targeted/bug_localization's own output/; the rest come from
tests/fixtures/bug_localization/record_recording.py. A harness with no recording fails.

To regenerate, see the README at tests/fixtures/bug_localization/README.md

A recording whose recorded harness version differs from the installed pin still runs, but
the replay can misalign (a harness's request pattern changes between versions -- codex
0.172 added a title-generation request the 0.147 recording never saw, and positional replay
served it a recorded conversation answer). Provenance mismatches warn here instead.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import warnings
from pathlib import Path

import pytest

from agency import Agent, agconfig, agdata, agskill
from agency.configs.agconfig import agentconfig, llmconfig, ptraceconfig, sandboxconfig
from agency.engine.host_servers.host_interaction_server import HostInteractionServer
from agency.utils.provenance import harness_binary_version

# product_sandbox and golden_image are conftest.py fixtures, picked up by name: the
# replay runs once on every sandbox, for every harness.
from tests.product_space import HARNESSES

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "bug_localization"

# Recipe for the image the opencode, grok, kimi and antigravity recordings were made in.
# Build it on the instance's benchmark image: docker build --build-arg BASE_IMAGE=<image> -f - .
BUG_LOCALIZATION_PYTHON_312_LAYER_RECIPE = """\
# Adds a Python 3.12 conda environment and makes it the `python3` the in-container daemon
# runs. The daemon starts with PATH=/usr/local/bin:/usr/bin:/bin, so the interpreter is
# linked there. The testbed (3.6) environment is left as is.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
RUN conda create -y -n py312 python=3.12 && conda clean -afy
ENV PATH=/opt/miniconda3/envs/py312/bin:${PATH}
RUN ln -sf /opt/miniconda3/envs/py312/bin/python3 /usr/local/bin/python3
RUN env PATH=/usr/local/bin:/usr/bin:/bin python3 --version | grep -q '^Python 3\\.12\\.' \\
 && env PATH=/usr/local/bin:/usr/bin:/bin python3 -c "import tomllib, sys; print('python3 ok', sys.version.split()[0])" \\
 && test -n "$(rg --files --glob '**/*.py' /workspace | head -1)"
"""


def _warn_on_provenance_drift(harness: str, recording: Path) -> None:
    """Warn when the recording was made with a different harness (or agency)
    than the one replaying it. Old recordings carry no provenance at all --
    that absence is itself the drift that broke replay once already."""
    conn = sqlite3.connect(f"file:{recording}?mode=ro", uri=True)
    try:
        row = conn.execute(
            "SELECT payload FROM events WHERE type='agent_created' LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    recorded = (json.loads(row[0]).get("provenance") or {}) if row else {}
    recorded_harness_version = recorded.get("harness_binary_version")
    if harness == "native":
        return  # no external binary to drift
    current = harness_binary_version(harness)
    if recorded_harness_version is None:
        warnings.warn(
            f"{recording} carries no harness version stamp (recorded before provenance "
            "was logged); it may not match the installed harness. Re-record it if the "
            "replay misbehaves -- see tests/fixtures/bug_localization/README.md",
            stacklevel=2,
        )
        return
    if current is not None and recorded_harness_version != current:
        warnings.warn(
            f"{recording} was recorded with {recorded_harness_version!r} but the "
            f"installed {harness} reports {current!r}. Positional replay can misalign "
            "across harness versions; re-record the fixture if this test fails -- "
            "see tests/fixtures/bug_localization/README.md",
            stacklevel=2,
        )


def _bug_localizer_skill() -> agskill:
    """Field names must match bug_localization's own build_localizer_skill(). The
    recording's submit_output calls name these fields; a mismatch fails schema
    validation here, not the replay."""
    return agskill(
        "bug_localizer",
        "Report which files need to change.",
        input_schema=agdata(problem_statement=str),
        output_schema=agdata(relevant_files=list[str], reasoning=str),
        max_output_schema_retries=0,
    )


def _tool_call_count(db_path: Path) -> int:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT count(*) FROM events WHERE type='tool_call'").fetchone()[0]
    finally:
        conn.close()


def _replay_config(
    harness, product_sandbox, golden_image, tmp_path, recording, time_control=None
) -> agconfig:
    """The replay's configuration; *time_control* None keeps the default ptrace setting."""
    sections = [
        agentconfig(harness=harness, log_dir=str(tmp_path / "logs")),
        sandboxconfig(backend=product_sandbox, base_image=golden_image),
        llmconfig(
            provider="mock",
            model="claude-sonnet-5",
            context_limit=196_000,
            replay_db_path=str(recording),
            timing_mode="instant",
        ),
    ]
    if time_control is not None:
        sections.append(ptraceconfig(time_control=time_control))
    return agconfig(*sections)


def _assert_replayed_like_the_recording(result, expected, tmp_path, recording) -> None:
    data = result.to_dict()
    assert "error" not in data, data.get("error")
    assert data["relevant_files"] == expected["reported_files"]

    own_log = next((tmp_path / "logs").glob("agent_*_data.sqlite3"))
    assert _tool_call_count(own_log) == _tool_call_count(recording)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("harness", HARNESSES)
def test_replays_a_real_recording_end_to_end(
    harness, product_sandbox, golden_image, tmp_path
) -> None:
    fixture_dir = FIXTURES_DIR / harness
    expected = json.loads((fixture_dir / "result.json").read_text())
    recording = fixture_dir / "recording.sqlite3"
    _warn_on_provenance_drift(harness, recording)

    ag = Agent(agconfig=_replay_config(harness, product_sandbox, golden_image, tmp_path, recording))
    result = ag.run(
        _bug_localizer_skill(),
        agdata(problem_statement="(replayed -- ignored)"),
        max_steps=60,
    ).wait()

    _assert_replayed_like_the_recording(result, expected, tmp_path, recording)


# Longer than the 5 s request timeout of the policy hook the CLIs run before each tool.
FROZEN_SECONDS = 7
# How long the host holds back its answer after the tree resumes. A hook whose clock jumped
# over its request timeout during the freeze sees the timeout before any answer reaches it.
ANSWER_DELAY_AFTER_RESUME_SECONDS = 1

# Without time control the output of the call under admission is lost for these harnesses: the
# CLI gives up waiting for the host's answer while the tree is frozen. Native keeps its output
# (its client waits up to 300 s); grok gives up on the admission but still runs the call.
HARNESSES_THAT_LOSE_OUTPUT_WITHOUT_TIME_CONTROL = frozenset(
    {"opencode", "claude_code", "codex", "kimi", "antigravity"}
)
# These report the completion of every call in an unfrozen replay, so a call admitted but never
# completed means the CLI stopped waiting for its admission. The others leave some calls unreported.
HARNESSES_REPORTING_EVERY_COMPLETION = frozenset(
    {"native", "opencode", "claude_code", "antigravity"}
)


def _admitted_calls_that_never_completed(tmp_path: Path) -> "list[str]":
    """The tools of calls the host admitted but whose completion the harness never reported:
    the harness had stopped waiting for the admission's answer by the time it arrived."""
    own_log = next((tmp_path / "logs").glob("agent_*_data.sqlite3"))
    conn = sqlite3.connect(f"file:{own_log}?mode=ro", uri=True)
    try:
        admitted = {}
        completed = set()
        for kind, payload in conn.execute(
            "SELECT type, payload FROM events WHERE type IN ('tool_call', 'tool_result')"
        ):
            event = json.loads(payload)
            if kind == "tool_call":
                admitted[event["call_id"]] = event["tool"]
            else:
                completed.add(event["call_id"])
    finally:
        conn.close()
    return [tool for call_id, tool in admitted.items() if call_id not in completed]


def _replay_with_the_tree_frozen_during_an_admission(
    harness, product_sandbox, golden_image, tmp_path, monkeypatch, *, time_control
):
    """The tree is paused while the admission of the first submit_output call is pending and
    resumed after FROZEN_SECONDS; the host answers ANSWER_DELAY_AFTER_RESUME_SECONDS later.
    Returns the replay's result, the seconds the tree stayed paused, and the recording."""
    recording = FIXTURES_DIR / harness / "recording.sqlite3"
    ag = Agent(
        agconfig=_replay_config(
            harness, product_sandbox, golden_image, tmp_path, recording, time_control=time_control
        )
    )
    original_admission = HostInteractionServer.admit_tool_call
    freeze_claimed = threading.Event()
    frozen_for: "list[float]" = []

    def admit_after_a_freeze(self, tool_name, *args, **kwargs):
        if "submit_output" in tool_name and not freeze_claimed.is_set():
            freeze_claimed.set()
            started = time.monotonic()
            ag.pause(timeout_s=30)
            threading.Event().wait(FROZEN_SECONDS)
            ag.resume()
            frozen_for.append(time.monotonic() - started)
            threading.Event().wait(ANSWER_DELAY_AFTER_RESUME_SECONDS)
        return original_admission(self, tool_name, *args, **kwargs)

    monkeypatch.setattr(HostInteractionServer, "admit_tool_call", admit_after_a_freeze)
    result = ag.run(
        _bug_localizer_skill(),
        agdata(problem_statement="(replayed -- ignored)"),
        max_steps=60,
    ).wait()
    return result, frozen_for, recording


@pytest.mark.timeout(240)
@pytest.mark.parametrize("harness", HARNESSES)
def test_a_frozen_harness_does_not_age_its_own_clocks(
    harness, product_sandbox, golden_image, tmp_path, monkeypatch
) -> None:
    """With time control the CLI's clocks stood still during the freeze, so the admission it
    was waiting on is still answered in time and the replay ends as it does unpaused."""
    expected = json.loads((FIXTURES_DIR / harness / "result.json").read_text())
    result, frozen_for, recording = _replay_with_the_tree_frozen_during_an_admission(
        harness, product_sandbox, golden_image, tmp_path, monkeypatch, time_control=True
    )

    assert frozen_for and frozen_for[0] >= FROZEN_SECONDS, "the tree was never frozen"
    if harness in HARNESSES_REPORTING_EVERY_COMPLETION:
        assert _admitted_calls_that_never_completed(tmp_path) == [], (
            "a harness-side wait gave up during the freeze"
        )
    _assert_replayed_like_the_recording(result, expected, tmp_path, recording)


@pytest.mark.timeout(240)
@pytest.mark.parametrize("harness", HARNESSES)
def test_a_frozen_harness_loses_its_admission_wait_without_time_control(
    harness, product_sandbox, golden_image, tmp_path, monkeypatch
) -> None:
    """The same freeze with time control off: the CLI's clock ran on, its wait for the host's
    answer outlived its own timeout, and the output the call carried was never submitted.
    Native and grok still deliver their output."""
    expected = json.loads((FIXTURES_DIR / harness / "result.json").read_text())
    result, frozen_for, recording = _replay_with_the_tree_frozen_during_an_admission(
        harness, product_sandbox, golden_image, tmp_path, monkeypatch, time_control=False
    )

    assert frozen_for and frozen_for[0] >= FROZEN_SECONDS, "the tree was never frozen"
    abandoned = _admitted_calls_that_never_completed(tmp_path)
    if harness not in HARNESSES_THAT_LOSE_OUTPUT_WITHOUT_TIME_CONTROL:
        _assert_replayed_like_the_recording(result, expected, tmp_path, recording)
        if harness == "native":
            assert abandoned == []
    else:
        # The CLI stopped waiting for the admission during the freeze, so the host's late
        # answer reached nobody and the output the call carried was never submitted.
        if harness in HARNESSES_REPORTING_EVERY_COMPLETION:
            assert any("submit_output" in tool for tool in abandoned), abandoned
        assert "submit_output was never called" in (result.to_dict().get("error") or "")
