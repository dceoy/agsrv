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
from uuid import uuid4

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


TURN_MARK_ENV = "AGSRV_TURN_MARK"


def new_turn_mark() -> str:
    """Return a unique marker identifying one turn's process tree."""
    return uuid4().hex


def _read_ppid(proc: Path) -> int:
    return int((proc / "stat").read_bytes().rsplit(b")", 1)[1].split()[1])


def _turn_pids(mark: str) -> set[int]:
    """Find processes of one turn: marked by environment, plus their descendants.

    The marker is inherited through ``fork``/``exec``, so it identifies the
    turn's CLI and tools even after reparenting; unrelated processes (including
    another request's or the health probe's CLI) never carry it.

    Returns:
        The turn's process ids (never this process).
    """
    needle = f"{TURN_MARK_ENV}={mark}".encode()
    me = os.getpid()
    parents: dict[int, int] = {}
    marked: set[int] = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == me:
            continue
        try:
            parents[int(proc.name)] = _read_ppid(proc)
            if needle in (proc / "environ").read_bytes().split(b"\0"):
                marked.add(int(proc.name))
        except (OSError, ValueError, IndexError):
            continue  # raced with an exit, or not ours to read
    found = set(marked)
    grew = True
    while grew:
        grew = False
        for pid, ppid in parents.items():
            if ppid in found and pid not in found:
                found.add(pid)
                grew = True
    return found


def _kill_turn(mark: str) -> None:
    """SIGKILL this turn's whole process tree (and only that)."""
    for pid in _turn_pids(mark):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


@asynccontextmanager
async def idle_guard(
    seconds: float, *, kill_mark: str | None = None
) -> AsyncGenerator[None]:
    """Raise :class:`IdleTimeoutError` if no :func:`touch` occurs for ``seconds``.

    Args:
        seconds: Idle limit.
        kill_mark: If set, SIGKILL every process carrying this turn marker in
            its environment (and their descendants) after the turn is torn
            down: the CLI and any tool grandchildren that outlive stream
            cancellation. Processes of other turns are never touched.

    Yields:
        While the turn runs.

    Raises:
        IdleTimeoutError: If the idle limit elapsed.
        TimeoutError: An outer deadline passes through unchanged.
    """
    loop = asyncio.get_running_loop()
    scope: asyncio.Timeout | None = None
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
        if kill_mark:
            _kill_turn(kill_mark)
        raise IdleTimeoutError from exc
