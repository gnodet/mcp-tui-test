"""Tests for the mcp-tui-test MCP server.

Covers unit tests for ScreenSession internals, integration tests
using the example TUI app in both stream and buffer modes, async
behaviour verification, and error-path handling.
"""

import asyncio
import os
import sys
import time

import pexpect
import pytest

# conftest.py ensures PROJECT_ROOT is on sys.path before collection.
from server import (
    ScreenSession,
    sessions,
    launch_tui,
    send_keys,
    capture_screen,
    expect_text,
    wait_for_text,
    assert_contains,
    assert_at_position,
    get_cursor_position,
    find_highlighted,
    close_session,
    list_sessions,
)

# Build the example-app command the same way conftest does.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_CMD = f"{sys.executable} {os.path.join(_PROJECT_ROOT, 'example_tui_app.py')}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_buffer_session(cmd: str = "cat", width: int = 80, height: int = 24,
                         timeout: int = 5) -> ScreenSession:
    """Create a short-lived buffer-mode session for unit tests."""
    return ScreenSession(command=cmd, timeout=timeout,
                         dimensions=(width, height), mode="buffer")


def _make_stream_session(cmd: str = "cat", timeout: int = 5) -> ScreenSession:
    """Create a short-lived stream-mode session for unit tests."""
    return ScreenSession(command=cmd, timeout=timeout,
                         dimensions=(80, 24), mode="stream")


# ===================================================================
# Unit tests for ScreenSession
# ===================================================================

class TestUpdateBuffer:
    """Tests for ScreenSession._update_buffer()."""

    def test_drains_output(self):
        """_update_buffer should feed process output into the pyte screen."""
        session = _make_buffer_session(f"{sys.executable} -c \"print('HELLO')\"")
        try:
            # Let the short-lived subprocess finish and give the pty a
            # moment to buffer its output; then drain into pyte.
            time.sleep(0.5)
            session._update_buffer()

            display = session.get_buffer_display()
            assert "HELLO" in display
        finally:
            session.close()

    def test_noop_in_stream_mode(self):
        """_update_buffer is a no-op when mode is 'stream'."""
        session = _make_stream_session(f"{sys.executable} -c \"print('hi')\"")
        try:
            # Should not raise; just returns immediately.
            session._update_buffer()
        finally:
            session.close()


class TestGetHighlightedRegions:
    """Tests for ScreenSession.get_highlighted_regions()."""

    def test_returns_none_in_stream_mode(self):
        session = _make_stream_session()
        try:
            assert session.get_highlighted_regions() is None
        finally:
            session.close()

    def test_no_highlights_on_plain_text(self):
        """Plain text should produce no highlighted regions."""
        session = _make_buffer_session(f"{sys.executable} -c \"print('plain')\"")
        try:
            time.sleep(0.5)
            session._update_buffer()

            regions = session.get_highlighted_regions()
            assert regions is not None
            assert len(regions) == 0
        finally:
            session.close()


class TestGetBufferDisplay:
    """Tests for ScreenSession.get_buffer_display()."""

    def test_returns_lines(self):
        session = _make_buffer_session(f"{sys.executable} -c \"print('LINE1')\"")
        try:
            time.sleep(0.5)
            session._update_buffer()

            display = session.get_buffer_display()
            lines = display.split("\n")
            assert len(lines) == 24  # default height
            assert "LINE1" in lines[0]
        finally:
            session.close()

    def test_returns_message_in_stream_mode(self):
        session = _make_stream_session()
        try:
            result = session.get_buffer_display()
            assert "Buffer mode not enabled" in result
        finally:
            session.close()


class TestGetCharAt:
    """Tests for ScreenSession.get_char_at()."""

    def test_in_bounds(self):
        session = _make_buffer_session(f"{sys.executable} -c \"print('AB')\"")
        try:
            time.sleep(0.5)
            session._update_buffer()

            assert session.get_char_at(0, 0) == "A"
            assert session.get_char_at(0, 1) == "B"
        finally:
            session.close()

    def test_out_of_bounds(self):
        session = _make_buffer_session(f"{sys.executable} -c \"print('X')\"")
        try:
            time.sleep(0.5)
            session._update_buffer()

            assert session.get_char_at(999, 0) == ""
            assert session.get_char_at(0, 999) == ""
        finally:
            session.close()

    def test_returns_empty_in_stream_mode(self):
        session = _make_stream_session()
        try:
            assert session.get_char_at(0, 0) == ""
        finally:
            session.close()


class TestGetBufferLine:
    """Tests for ScreenSession.get_buffer_line()."""

    def test_in_bounds(self):
        session = _make_buffer_session(f"{sys.executable} -c \"print('ROW0')\"")
        try:
            time.sleep(0.5)
            session._update_buffer()

            line = session.get_buffer_line(0)
            assert "ROW0" in line
        finally:
            session.close()

    def test_out_of_bounds(self):
        session = _make_buffer_session()
        try:
            assert session.get_buffer_line(999) == ""
        finally:
            session.close()

    def test_returns_message_in_stream_mode(self):
        session = _make_stream_session()
        try:
            result = session.get_buffer_line(0)
            assert "Buffer mode not enabled" in result
        finally:
            session.close()


# ===================================================================
# Integration tests -- stream mode (using example_tui_app.py)
# ===================================================================

class TestStreamIntegration:
    """Integration tests using the example TUI app in stream mode."""

    @pytest.mark.timeout(15)
    async def test_launch_expect_hello(self, example_cmd):
        """Launch, send '1', verify 'Hello, TUI Tester!' appears."""
        result = await launch_tui(command=example_cmd, session_id="hello",
                                  mode="stream")
        assert "Launched" in result
        try:
            # Wait for the welcome banner.
            found = await expect_text("Welcome", session_id="hello", timeout=5)
            assert "Found" in found

            await send_keys("1\\n", session_id="hello")
            found = await expect_text("Hello, TUI Tester", session_id="hello",
                                      timeout=5)
            assert "Found" in found
        finally:
            close_session(session_id="hello")

    @pytest.mark.timeout(15)
    async def test_counter_increments(self, example_cmd):
        """Send '3' three times and verify counter reaches 3."""
        await launch_tui(command=example_cmd, session_id="counter",
                         mode="stream")
        try:
            await expect_text("Welcome", session_id="counter", timeout=5)

            for _ in range(3):
                await send_keys("3\\n", session_id="counter")

            found = await expect_text("Counter value: 3",
                                      session_id="counter", timeout=5)
            assert "Found" in found
        finally:
            close_session(session_id="counter")

    @pytest.mark.timeout(15)
    async def test_quit(self, example_cmd):
        """Send 'q' and verify the session closes cleanly."""
        await launch_tui(command=example_cmd, session_id="quit",
                         mode="stream")
        try:
            await expect_text("Welcome", session_id="quit", timeout=5)
            await send_keys("q\\n", session_id="quit")

            result = await expect_text("Goodbye", session_id="quit", timeout=5)
            assert "Found" in result
        finally:
            # Session may already be dead; tolerate that.
            close_session(session_id="quit")


# ===================================================================
# Integration tests -- buffer mode (using example_tui_app.py)
# ===================================================================

class TestBufferIntegration:
    """Integration tests using the example TUI app in buffer mode."""

    @pytest.mark.timeout(15)
    async def test_capture_screen_returns_content(self, example_cmd):
        """Launch in buffer mode, capture screen, verify content present."""
        await launch_tui(command=example_cmd, session_id="buf",
                         mode="buffer")
        try:
            # Give it time to render.
            await asyncio.sleep(0.5)

            result = capture_screen(session_id="buf")
            assert "Welcome" in result or "Example TUI" in result
        finally:
            close_session(session_id="buf")

    @pytest.mark.timeout(15)
    async def test_wait_for_text_finds_text(self, example_cmd):
        """wait_for_text should find text that is on the screen."""
        await launch_tui(command=example_cmd, session_id="wft",
                         mode="buffer")
        try:
            result = await wait_for_text("Welcome", session_id="wft",
                                         timeout=5)
            assert "Found" in result
        finally:
            close_session(session_id="wft")

    @pytest.mark.timeout(10)
    async def test_wait_for_text_timeout(self, example_cmd):
        """wait_for_text should report timeout for text not on screen."""
        await launch_tui(command=example_cmd, session_id="wft_to",
                         mode="buffer")
        try:
            result = await wait_for_text("THIS_TEXT_DOES_NOT_EXIST",
                                         session_id="wft_to", timeout=0.5,
                                         poll_interval=0.1)
            assert "Timeout" in result
        finally:
            close_session(session_id="wft_to")


# ===================================================================
# Async behaviour tests
# ===================================================================

class TestAsyncBehaviour:
    """Verify async-specific behaviour."""

    @pytest.mark.timeout(15)
    async def test_expect_text_restores_timeout(self, example_cmd):
        """expect_text should restore the process timeout after use."""
        await launch_tui(command=example_cmd, session_id="timeout_chk",
                         mode="stream", timeout=30)
        try:
            session = sessions["timeout_chk"]
            original_timeout = session.process.timeout

            await expect_text("Welcome", session_id="timeout_chk", timeout=5)

            assert session.process.timeout == original_timeout
        finally:
            close_session(session_id="timeout_chk")

    @pytest.mark.timeout(15)
    async def test_send_keys_with_custom_delay(self, example_cmd):
        """send_keys with delay > 0.1 should still succeed."""
        await launch_tui(command=example_cmd, session_id="delay",
                         mode="stream")
        try:
            await expect_text("Welcome", session_id="delay", timeout=5)
            result = await send_keys("1\\n", session_id="delay", delay=0.3)
            assert "Sent keys" in result
        finally:
            close_session(session_id="delay")


# ===================================================================
# Error path tests
# ===================================================================

class TestErrorPaths:
    """Verify graceful error handling for invalid operations."""

    async def test_send_keys_invalid_session(self):
        """send_keys with a non-existent session_id returns error, not exception."""
        result = await send_keys("x", session_id="nonexistent")
        assert "No active session" in result

    async def test_expect_text_invalid_session(self):
        result = await expect_text("x", session_id="nonexistent")
        assert "No active session" in result

    async def test_wait_for_text_invalid_session(self):
        result = await wait_for_text("x", session_id="nonexistent")
        assert "No active session" in result

    def test_capture_screen_invalid_session(self):
        result = capture_screen(session_id="nonexistent")
        assert "No active session" in result

    def test_assert_contains_invalid_session(self):
        result = assert_contains("x", session_id="nonexistent")
        assert "No active session" in result

    def test_close_session_invalid_session(self):
        result = close_session(session_id="nonexistent")
        assert "No active session" in result

    def test_find_highlighted_invalid_session(self):
        result = find_highlighted(session_id="nonexistent")
        assert "No active session" in result

    def test_get_cursor_position_invalid_session(self):
        result = get_cursor_position(session_id="nonexistent")
        assert "No active session" in result

    def test_assert_at_position_invalid_session(self):
        result = assert_at_position("x", 0, 0, session_id="nonexistent")
        assert "No active session" in result


class TestBufferOnlyToolsInStreamMode:
    """Buffer-only tools must return a clear error when called on a
    stream-mode session."""

    @pytest.fixture(autouse=True)
    async def _stream_session(self, example_cmd):
        await launch_tui(command=example_cmd, session_id="stream_err",
                         mode="stream")
        await expect_text("Welcome", session_id="stream_err", timeout=5)
        yield
        close_session(session_id="stream_err")

    def test_assert_at_position_stream_error(self):
        result = assert_at_position("x", 0, 0, session_id="stream_err")
        assert "stream mode" in result.lower() or "Buffer mode required" in result

    def test_get_cursor_position_stream_error(self):
        result = get_cursor_position(session_id="stream_err")
        assert "stream mode" in result.lower() or "Buffer mode required" in result

    def test_find_highlighted_stream_error(self):
        result = find_highlighted(session_id="stream_err")
        assert "stream mode" in result.lower() or "Buffer mode required" in result

    async def test_wait_for_text_stream_error(self):
        result = await wait_for_text("x", session_id="stream_err")
        assert "stream mode" in result.lower() or "Buffer mode required" in result


class TestListSessions:
    """Tests for the list_sessions tool."""

    def test_no_sessions(self):
        result = list_sessions()
        assert "No active sessions" in result

    async def test_lists_active(self, example_cmd):
        await launch_tui(command=example_cmd, session_id="ls_test",
                         mode="stream")
        try:
            result = list_sessions()
            assert "ls_test" in result
            assert "stream" in result
        finally:
            close_session(session_id="ls_test")
