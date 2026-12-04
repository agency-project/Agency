"""Starts `agency` for a live test without putting credentials on a command line.

The test passes the non-secret arguments as JSON in one environment variable
and the configuration overrides, which include the API key, in another.
"""

from __future__ import annotations

import json
import os
import sys

ARGUMENTS_VARIABLE = "AGENCY_CLI_LIVE_ARGUMENTS"
OVERRIDES_VARIABLE = "AGENCY_CLI_LIVE_OVERRIDES"


def build_argv() -> "list[str]":
    arguments = json.loads(os.environ.pop(ARGUMENTS_VARIABLE))
    overrides = json.loads(os.environ.pop(OVERRIDES_VARIABLE, "{}"))
    option_end = next(index for index, token in enumerate(arguments) if not token.startswith("--"))
    override_arguments = [f"--llmconfig.{name}={value}" for name, value in overrides.items()]
    return [*arguments[:option_end], *override_arguments, *arguments[option_end:]]


if __name__ == "__main__":
    argv = build_argv()
    # Where run state goes is decided at import time from the process's own
    # command line, so it must look like `agency ...` before Agency loads.
    sys.argv = ["agency", *argv]
    from agency.interactive.entry import main

    sys.exit(main(argv))
