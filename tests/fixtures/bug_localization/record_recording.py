"""Record one live bug_localization run of a harness, as a replay fixture.

Runs the test's own skill (tests/integration/test_replay_real_recording.py)
against the django__django-11066 image with a live LLM through the harness's
real CLI, then freezes the agent's database and the answer next to the other
recordings:

    python tests/fixtures/bug_localization/record_recording.py kimi

The problem statement is the one already inside the native recording, so every
harness is recorded on the same task. Credentials come from the environment
(LITELLM_API_KEY, LITELLM_API_BASE). See README.md in this directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from agency import Agent, agconfig, agdata  # noqa: E402
from agency.configs.agconfig import (  # noqa: E402
    agentconfig,
    llmconfig,
    ptraceconfig,
    sandboxconfig,
)
from tests.integration.test_replay_real_recording import _bug_localizer_skill  # noqa: E402

INSTANCE = "django__django-11066"
IMAGE = f"agency-bench/bug-localization-py312:{INSTANCE}"
MAX_STEPS = 60


def problem_statement() -> str:
    """The issue text, from the first user message of the native recording."""
    db = sqlite3.connect(f"file:{HERE / 'native' / 'recording.sqlite3'}?mode=ro", uri=True)
    try:
        for (payload,) in db.execute("SELECT payload FROM message_block_lookup"):
            block = json.loads(payload)
            text = block.get("text")
            if block.get("role") == "user" and isinstance(text, str) and "BUG LOCALIZATION" in text:
                return json.loads(text[text.rfind('{"problem_statement"') :])["problem_statement"]
    finally:
        db.close()
    raise RuntimeError("no problem statement in the native recording")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harness")
    parser.add_argument("--sandbox", default="docker")
    parser.add_argument("--model", default="claude-sonnet-5-5")
    args = parser.parse_args()

    logs = Path(tempfile.mkdtemp(prefix=f"record-{args.harness}-"))
    config = agconfig(
        agentconfig(harness=args.harness, log_dir=str(logs)),
        sandboxconfig(backend=args.sandbox, base_image=IMAGE),
        # Clock freezing breaks real CLI runtimes under the tracer.
        ptraceconfig(time_control=False),
        llmconfig(
            provider="litellm",
            base_url=os.environ.get("LITELLM_API_BASE", "https://router.js-park.info/v1"),
            api_key=os.environ["LITELLM_API_KEY"],
            model=args.model,
            context_limit=196_000,
        ),
    )
    agent = Agent(agconfig=config)
    try:
        result = agent.run(
            _bug_localizer_skill(),
            agdata(problem_statement=problem_statement()),
            max_steps=MAX_STEPS,
        ).wait()
    finally:
        if agent.sandbox is not None:
            agent.sandbox.destroy()
    answer = result.to_dict()
    if "error" in answer:
        raise SystemExit(f"{args.harness}: the run failed: {answer['error']}")

    source = next(logs.glob("agent_*_data.sqlite3"))
    destination = HERE / args.harness
    destination.mkdir(exist_ok=True)
    recording = destination / "recording.sqlite3"
    recording.unlink(missing_ok=True)
    connection = sqlite3.connect(str(source))
    # VACUUM INTO folds the write-ahead log in; a plain copy can miss most of the run.
    connection.execute(f"VACUUM INTO {str(recording)!r}")
    connection.close()
    (destination / "result.json").write_text(
        json.dumps(
            {
                "instance_id": INSTANCE,
                "harness": args.harness,
                "backend": "litellm",
                "model": args.model,
                "max_steps": MAX_STEPS,
                "status": "ok",
                "reasoning": answer.get("reasoning"),
                "reported_files": answer["relevant_files"],
            },
            indent=2,
        )
        + "\n"
    )
    print(args.harness, "->", recording)


if __name__ == "__main__":
    main()
