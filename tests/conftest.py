"""Shared fixtures for mcp-tui-test test suite."""

import os
import sys
import asyncio

import pytest

# Ensure the project root is on sys.path so `import server` works.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Absolute path to the example TUI used as the test target.
EXAMPLE_APP = os.path.join(PROJECT_ROOT, "example_tui_app.py")
EXAMPLE_CMD = f"{sys.executable} {EXAMPLE_APP}"

# Import after path setup.
import server  # noqa: E402
from server import ScreenSession, sessions  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_sessions():
    """Ensure every test starts and ends with a clean session registry."""
    sessions.clear()
    yield
    # Tear down any sessions a test left behind.
    for sid in list(sessions):
        try:
            sessions[sid].close()
        except Exception:
            pass
    sessions.clear()


@pytest.fixture
def example_cmd():
    """Return the command string for the example TUI app."""
    return EXAMPLE_CMD
