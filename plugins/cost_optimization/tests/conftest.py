"""The shared fixtures of tests/conftest.py, which pytest does not apply to tests outside tests/:
every sandbox backend, the base image for it, and the reset of agent state between tests."""

from tests.conftest import (  # noqa: F401
    _test_env,
    golden_image,
    product_sandbox,
    reset_agent_state,
)
