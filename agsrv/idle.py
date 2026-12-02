"""Idle watchdog: fail a turn that makes no progress for a bounded time.

The guard is a rescheduling :func:`asyncio.timeout` in the turn's own task, so
cancellation tears down the backend exactly as a deadline or a disconnect does.
Backends call :func:`touch` whenever they observe output from the child.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

_toucher: ContextVar[Callable[[], None] | None] = ContextVar("agsrv_idle", default=None)


class IdleTimeoutError(Exception):
    """A turn produced no progress within the idle limit."""

    job_error = "idle_timeout"


def touch() -> None:
    """Record progress for the enclosing :func:`idle_guard`, if any."""
    toucher = _toucher.get()
    if toucher is not None:
        toucher()


def current_toucher() -> Callable[[], None]:
    """Capture the progress callback for use from foreign callbacks.

    Returns:
        A callable that records progress; a no-op outside a guard.
    """
    return _toucher.get() or (lambda: None)


def _children() -> dict[int, str]:
    """Map direct child pids of this process to their working directories.

    Returns:
        Child pid to resolved cwd (empty string if unreadable).
    """
    me = os.getpid()
    found: dict[int, str] = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            ppid = int((proc / "stat").read_bytes().rsplit(b")", 1)[1].split()[1])
            if ppid != me:
                continue
            cwd = str((proc / "cwd").readlink())
        except (OSError, ValueError, IndexError):
            continue  # raced with the child exiting
        found[int(proc.name)] = cwd
    return found


def _kill_strays(before: set[int], cwd: str) -> None:
    """SIGKILL children spawned during the turn that run in its cwd."""
    for pid, child_cwd in _children().items():
        if pid not in before and child_cwd == cwd:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


@asynccontextmanager
async def idle_guard(
    seconds: float, *, kill_cwd: str | None = None
) -> AsyncGenerator[None]:
    """Raise :class:`IdleTimeoutError` if no :func:`touch` occurs for ``seconds``.

    Args:
        seconds: Idle limit.
        kill_cwd: If set, SIGKILL any child process spawned during the turn
            whose working directory is this path after the turn is torn down
            (fallback for CLI children that outlive stream cancellation).

    Yields:
        While the turn runs.

    Raises:
        IdleTimeoutError: If the idle limit elapsed.
        TimeoutError: An outer deadline passes through unchanged.
    """
    loop = asyncio.get_running_loop()
    scope: asyncio.Timeout | None = None
    before: set[int] = set(_children()) if kill_cwd else set()
    try:  # ruff: ignore[too-many-statements-in-try-clause]
        async with asyncio.timeout(seconds) as scope:

            def reset() -> None:
                with contextlib.suppress(RuntimeError):  # already expiring/exited
                    scope.reschedule(loop.time() + seconds)

            token = _toucher.set(reset)
            try:
                yield
            finally:
                _toucher.reset(token)
    except TimeoutError as exc:
        if scope is None or not scope.expired():
            raise
        if kill_cwd:
            _kill_strays(before, kill_cwd)
        raise IdleTimeoutError from exc
