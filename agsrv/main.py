"""FastAPI application for the stateless Claude Agent API."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import ExitStack, aclosing, asynccontextmanager, suppress
from datetime import UTC, datetime
from importlib.metadata import version as _package_version
from typing import TYPE_CHECKING, Annotated, Any, TypeVar, cast

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import Response
from pydantic import Field, TypeAdapter
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agsrv import agy, claude, codex, muse
from agsrv.activity import Registry
from agsrv.claude import (
    AgentExecutionError,
    AgentRunner,
    SdkAgentRunner,
    build_options,
    collect_result,
)
from agsrv.config import Settings
from agsrv.idle import TURN_MARK_ENV, IdleTimeoutError, idle_guard, new_turn_mark
from agsrv.jobs import JobManager
from agsrv.sandbox import SandboxSetupError, service_home
from agsrv.schemas import (
    ActivityCounts,
    ActivityEntry,
    ActivityResponse,
    AgyQueryRequest,
    AgyQueryResponse,
    CapacityEntry,
    CodexQueryRequest,
    CodexQueryResponse,
    InfoResponse,
    MuseQueryRequest,
    MuseQueryResponse,
    QueryRequest,
    QueryResponse,
)
from agsrv.security import (
    PreBodyGuardMiddleware,
    auth_dependency,
    check_agy_sandbox_cwd,
    check_permission_mode,
    check_sandbox_cwd,
    check_sandbox_opt_out,
    check_sandbox_request,
    resolve_cwd,
)
from agsrv.tmpguard import Admitted, Anchors, check_space, turn_tmpdir
from agsrv.usage import parse_usage

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Coroutine
    from pathlib import Path

    from claude_agent_sdk import Message

logger = logging.getLogger(__name__)

VERSION = _package_version("agsrv")
DISCONNECT_POLL_INTERVAL = 0.1
PROBE_TIMEOUT = 10.0
MUSE_PROBE_TIMEOUT = 10.0
AGY_PROBE_TTL = 30.0
AGY_USAGE_TTL = 60.0
CLAUDE_USAGE_TTL = 60.0
CODEX_USAGE_TTL = 60.0
# Read-only utility operations (rate limits, listing probes) run on their own
# per-agent slot so busy work turns never starve the monitoring that watches them.
UTILITY_CONCURRENCY = 1
_USAGE_RESPONSE: TypeAdapter[dict[str, Any]] = TypeAdapter(dict[str, Any])

# Keep detached Codex cleanup alive if the request task is cancelled.
_pump_tasks: set[asyncio.Task[Any]] = set()

T = TypeVar("T")

Auth = Depends(auth_dependency)
IDLE_DETAIL = {"code": "idle_timeout", "message": "agent made no progress"}


async def _prepare(
    request: Request,
    body: QueryRequest,
    *,
    check_claude_cache: bool = False,
    semaphore: asyncio.Semaphore | None = None,
) -> tuple[Admitted, Path | None, float, asyncio.Semaphore]:
    """Validate a request, admit its cwd and acquire a concurrency slot.

    Args:
        request: Incoming request.
        body: Claude request to validate.
        check_claude_cache: Fail fast on a fresh unhealthy Claude probe.
        semaphore: Slot to take; defaults to the Claude work semaphore.

    Returns:
        Admitted working directory (the caller must close it), sandbox home,
        effective timeout, and the semaphore (already acquired).

    Raises:
        HTTPException: On validation, admission, permission, or capacity errors.
    """
    settings: Settings = request.app.state.settings
    cwd = resolve_cwd(settings, body.cwd)
    # Cheap input validation first: a bad request is a 400 even when admission
    # (staging, opening the cwd) would fail with 503.
    check_permission_mode(settings, body.permission_mode)
    check_sandbox_request(settings, body.sandbox, body.permission_mode)
    timeout = (
        settings.max_timeout_seconds
        if body.timeout_seconds is None
        else body.timeout_seconds
    )
    if timeout > settings.max_timeout_seconds:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"timeout_seconds exceeds server maximum {settings.max_timeout_seconds}",
        )
    if (
        check_claude_cache
        and time.monotonic() < request.app.state.claude_probe_expires
        and not request.app.state.claude_healthy
    ):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Claude is disabled or unavailable"
        )
    admitted = request.app.state.anchors.admit(cwd, scratch=body.cwd is None)
    try:
        check_space(settings, request.app.state.anchors, admitted)
        return await _prepare_admitted(
            body, admitted, timeout, semaphore or request.app.state.semaphore
        )
    except BaseException:
        admitted.close()
        raise


async def _prepare_admitted(
    body: QueryRequest,
    admitted: Admitted,
    limit: float,
    semaphore: asyncio.Semaphore,
) -> tuple[Admitted, Path | None, float, asyncio.Semaphore]:
    """Validate policy for an admitted cwd and acquire a concurrency slot.

    Returns:
        See :func:`_prepare`.

    Raises:
        HTTPException: On validation, permission, or capacity errors.
    """
    cwd = admitted.path
    home = None
    home_error: SandboxSetupError | None = None
    if body.sandbox:
        try:
            home = service_home()
        except SandboxSetupError as exc:
            home_error = exc  # 503 is deferred so that 429 takes precedence
        else:
            check_sandbox_cwd(cwd, home)
    if semaphore.locked():
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "agent concurrency limit reached"
        )
    if home_error is not None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, str(home_error)
        ) from home_error
    await semaphore.acquire()  # immediate: not locked, so no suspension
    return admitted, home, limit, semaphore


class _SlotLease:
    """Release an acquired semaphore slot at most once."""

    def __init__(self, semaphore: asyncio.Semaphore) -> None:
        self.semaphore = semaphore
        self.released = False
        self.claimed = False
        self.pinned = False

    def release(self) -> None:
        """Return the slot if it is still held."""
        if not self.released:
            self.released = True
            self.semaphore.release()


@asynccontextmanager
async def _semaphore_slot(
    semaphore: asyncio.Semaphore,
) -> AsyncGenerator[_SlotLease, None]:
    """Acquire capacity for an operation.

    Yields:
        After acquiring the slot.

    Raises:
        HTTPException: If capacity is exhausted.
    """
    if semaphore.locked():
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "agent concurrency limit reached"
        )
    await semaphore.acquire()
    lease = _SlotLease(semaphore)
    try:
        yield lease
    finally:
        if not lease.claimed:
            lease.release()


async def _claude_available(app: FastAPI, *, lease: _SlotLease | None = None) -> bool:
    if time.monotonic() < app.state.claude_probe_expires:
        return cast("bool", app.state.claude_healthy)
    async with app.state.claude_probe_lock:
        if time.monotonic() >= app.state.claude_probe_expires:

            def operation() -> Coroutine[Any, Any, bool]:
                return claude.probe(app.state.runner, app.state.settings)

            semaphore: asyncio.Semaphore = app.state.claude_utility_semaphore
            if lease is None and semaphore.locked():
                # The agents listing must never fail because the utility slot is
                # busy: serve the last known value, even if expired.
                return cast("bool", app.state.claude_healthy)
            if lease is None:
                await semaphore.acquire()  # immediate: not locked
                lease = _SlotLease(semaphore)
                owned = True
            else:
                owned = False
            try:
                app.state.claude_healthy = await _timed_probe(
                    app, lease, operation, "claude"
                )
            finally:
                if owned and not lease.claimed:
                    lease.release()
            app.state.claude_probe_expires = time.monotonic() + 30
    return cast("bool", app.state.claude_healthy)


async def _codex_available(app: FastAPI, *, lease: _SlotLease | None = None) -> bool:
    settings: Settings = app.state.settings
    if not settings.codex_enabled:
        return False
    if time.monotonic() < app.state.codex_probe_expires:
        return cast("bool", app.state.codex_healthy)
    async with app.state.codex_probe_lock:
        now = time.monotonic()
        if now >= app.state.codex_probe_expires:

            def operation() -> Coroutine[Any, Any, bool]:
                return codex.probe(settings.codex_bin)

            if lease is None:
                semaphore: asyncio.Semaphore = app.state.codex_utility_semaphore
                if semaphore.locked():
                    # Listing never fails or waits while the utility slot is busy.
                    return cast("bool", app.state.codex_healthy)
                async with _semaphore_slot(semaphore) as acquired:
                    app.state.codex_healthy = await _timed_probe(
                        app, acquired, operation, "codex"
                    )
            else:
                app.state.codex_healthy = await _timed_probe(
                    app, lease, operation, "codex"
                )
            app.state.codex_probe_expires = time.monotonic() + 30
    return cast("bool", app.state.codex_healthy)


async def _timed_probe(
    app: FastAPI,
    lease: _SlotLease,
    operation: Callable[[], Coroutine[Any, Any, bool]],
    agent: str,
) -> bool:
    """Release the caller at the deadline while cleanup retains capacity.

    Args:
        app: Application owning the ``<agent>_healthy``/``_probe_expires`` state.
        lease: Slot held for the probe.
        operation: Factory for the probe coroutine, called once the slot is held.
        agent: State prefix, ``"claude"`` or ``"codex"``.

    Returns:
        The probe result, or false on timeout.

    Raises:
        asyncio.CancelledError: If the caller is cancelled.
    """
    task = asyncio.create_task(operation())
    try:
        done, _ = await asyncio.wait({task}, timeout=PROBE_TIMEOUT)
    except asyncio.CancelledError:
        _detach_probe(task, lease)
        setattr(app.state, f"{agent}_healthy", False)
        expires = time.monotonic() + 30
        setattr(app.state, f"{agent}_probe_expires", expires)

        def invalidate(_operation: asyncio.Task[bool]) -> None:
            if getattr(app.state, f"{agent}_probe_expires") == expires:
                setattr(app.state, f"{agent}_probe_expires", 0)

        task.add_done_callback(invalidate)
        raise
    if done:
        return task.result()
    _detach_probe(task, lease)
    return False


def _detach_probe(task: asyncio.Task[Any], lease: _SlotLease) -> None:
    """Transfer capacity to a cancelled operation until its cleanup finishes."""
    lease.claimed = True
    _pump_tasks.add(task)

    def finished(operation: asyncio.Task[Any]) -> None:
        _pump_tasks.discard(operation)
        if not lease.pinned:  # a live child's own reaper returns a pinned slot
            lease.release()
        with suppress(asyncio.CancelledError):
            operation.exception()

    task.add_done_callback(finished)
    task.cancel()


async def _await_codex(
    operation: Coroutine[Any, Any, T],
    lease: _SlotLease,
    on_done: Callable[[], None] | None = None,
) -> T:
    """Run an operation while allowing its cleanup to outlive the caller.

    Args:
        operation: Coroutine to run as a detachable task.
        lease: Capacity lease transferred to the task if the caller is cancelled.
        on_done: Called when the task ends, even if it never started; it owns
            resources the operation needs until then.

    Returns:
        The operation result.

    Raises:
        asyncio.CancelledError: If the caller is cancelled.
    """
    task = asyncio.create_task(operation)
    if on_done is not None:
        task.add_done_callback(lambda _: on_done())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        _detach_probe(task, lease)
        raise


async def _codex_query(  # ruff: ignore[complex-structure]
    body: CodexQueryRequest, request: Request
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    anchors: Anchors = request.app.state.anchors
    cwd = resolve_cwd(settings, body.cwd)
    timeout = body.timeout_seconds or settings.max_timeout_seconds
    if timeout > settings.max_timeout_seconds:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"timeout_seconds exceeds server maximum {settings.max_timeout_seconds}",
        )
    admitted = anchors.admit(cwd, scratch=body.cwd is None)
    handed_off = False
    lease: _SlotLease | None = None
    activity_stack = ExitStack()
    try:  # ruff: ignore[too-many-statements-in-try-clause]
        check_space(settings, anchors, admitted)
        activity = activity_stack.enter_context(
            request.app.state.activity.track(
                "sync_query", "codex", model=body.model, workspace=cwd
            )
        )
        semaphore: asyncio.Semaphore = request.app.state.codex_semaphore
        if semaphore.locked():
            raise HTTPException(  # ruff: ignore[raise-within-try]
                status.HTTP_429_TOO_MANY_REQUESTS, "agent concurrency limit reached"
            )
        await semaphore.acquire()
        lease = _SlotLease(semaphore)

        async def execute() -> dict[str, Any]:
            activity.wait("workspace")
            async with (
                request.app.state.jobs.workspace(
                    cwd, wait=settings.workspace_lease_wait_seconds
                ),
                turn_tmpdir(settings, anchors, admitted) as tmpdir,
                idle_guard(settings.turn_idle_seconds),
            ):
                activity.run()
                return await codex.run_codex(
                    prompt=body.prompt,
                    cwd=str(cwd),
                    model=body.model,
                    effort=body.effort,
                    sandbox=body.options.sandbox,
                    network_access=body.options.network_access,
                    service_tier=body.options.service_tier,
                    binary=settings.codex_bin,
                    tmpdir=str(tmpdir),
                )

        async with asyncio.timeout(timeout):
            activity.wait("probe")
            if not await _codex_available(request.app, lease=lease):
                raise HTTPException(  # ruff: ignore[raise-within-try]
                    status.HTTP_503_SERVICE_UNAVAILABLE,
                    "Codex is disabled or unavailable",
                )
            handed_off = True  # the detachable task now owns the descriptor
            return await _await_codex(execute(), lease, on_done=admitted.close)
    except TimeoutError as exc:
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT, "agent run timed out"
        ) from exc
    except HTTPException:
        raise
    except IdleTimeoutError as exc:
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT, detail=IDLE_DETAIL
        ) from exc
    except Exception as exc:
        logger.exception("Codex execution failed")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "agent execution failed"
        ) from exc
    finally:
        activity_stack.close()
        if not handed_off:
            admitted.close()
        if lease is not None and not lease.claimed:
            lease.release()


async def _codex_query_with_disconnect(
    body: CodexQueryRequest, request: Request
) -> dict[str, Any] | Response:
    task = cast("asyncio.Task[object]", asyncio.current_task())
    client_gone = False

    async def watch_disconnect() -> None:
        nonlocal client_gone
        while not await request.is_disconnected():  # ruff: ignore[async-busy-wait]
            await asyncio.sleep(DISCONNECT_POLL_INTERVAL)
        client_gone = True
        task.cancel()

    watcher = asyncio.create_task(watch_disconnect())
    try:
        return await _codex_query(body, request)
    except asyncio.CancelledError:
        if client_gone and task.uncancel() == 0:
            return Response(status_code=499)
        raise
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


async def _agy_available(app: FastAPI, *, lease: _SlotLease | None = None) -> bool:
    """Return cached readiness, running a prompt-free handshake when stale.

    Returns:
        Whether agy is enabled and its last handshake passed.
    """
    settings: Settings = app.state.settings
    if not settings.agy_enabled:
        return False
    if time.monotonic() < app.state.agy_probe_expires:
        return cast("bool", app.state.agy_healthy)
    async with app.state.agy_probe_lock:
        if time.monotonic() >= app.state.agy_probe_expires:

            def operation(held: _SlotLease) -> Callable[[], Coroutine[Any, Any, bool]]:
                return lambda: agy.probe(settings.agy_bin, held)

            if lease is None:
                semaphore: asyncio.Semaphore = app.state.agy_utility_semaphore
                if semaphore.locked():
                    # Listing never fails or waits while the utility slot is busy.
                    return cast("bool", app.state.agy_healthy)
                async with _semaphore_slot(semaphore) as acquired:
                    app.state.agy_healthy = await _timed_probe(
                        app, acquired, operation(acquired), "agy"
                    )
            else:
                app.state.agy_healthy = await _timed_probe(
                    app, lease, operation(lease), "agy"
                )
            app.state.agy_probe_expires = time.monotonic() + AGY_PROBE_TTL
    return cast("bool", app.state.agy_healthy)


def _agy_busy() -> HTTPException:
    return HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS, "agent concurrency limit reached"
    )


async def _agy_query(  # ruff: ignore[complex-structure, too-many-branches]
    body: AgyQueryRequest, request: Request
) -> dict[str, Any]:
    """Run one agy turn; everything up to the slot is checked before spawn.

    Returns:
        The agy result envelope.

    Raises:
        HTTPException: On policy, admission, capacity, model, availability,
            protocol or deadline failures.
        _agy_busy: 429 when a readiness probe child still owns the only slot.
    """
    settings: Settings = request.app.state.settings
    anchors: Anchors = request.app.state.anchors
    check_sandbox_opt_out(settings, sandbox=body.sandbox)
    cwd = resolve_cwd(settings, body.cwd)
    if body.sandbox:
        check_agy_sandbox_cwd(cwd)
    timeout = body.timeout_seconds or settings.max_timeout_seconds
    if timeout > settings.max_timeout_seconds:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"timeout_seconds exceeds server maximum {settings.max_timeout_seconds}",
        )
    if not settings.agy_enabled or (
        time.monotonic() < request.app.state.agy_probe_expires
        and not request.app.state.agy_healthy
    ):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "agy is disabled or unavailable"
        )
    admitted = anchors.admit(cwd, scratch=body.cwd is None)
    handed_off = False
    activity_stack = ExitStack()
    try:  # ruff: ignore[too-many-statements-in-try-clause]
        check_space(settings, anchors, admitted)
        activity = activity_stack.enter_context(
            request.app.state.activity.track(
                "sync_query", "agy", model=body.model, workspace=cwd
            )
        )
        async with _semaphore_slot(request.app.state.agy_semaphore) as lease:

            async def execute() -> dict[str, Any]:
                activity.wait("workspace")
                async with (
                    request.app.state.jobs.workspace(
                        cwd, wait=settings.workspace_lease_wait_seconds
                    ),
                    turn_tmpdir(settings, anchors, admitted) as tmpdir,
                    idle_guard(settings.turn_idle_seconds),
                ):
                    activity.run()
                    return await agy.run_agy(
                        prompt=body.prompt,
                        cwd=str(cwd),
                        model=body.model or settings.agy_model,
                        binary=settings.agy_bin,
                        tmpdir=str(tmpdir),
                        sandbox=body.sandbox,
                        lease=lease,
                    )

            async with asyncio.timeout(timeout):
                activity.wait("probe")
                if not await _agy_available(request.app, lease=lease):
                    raise HTTPException(  # ruff: ignore[raise-within-try]
                        status.HTTP_503_SERVICE_UNAVAILABLE,
                        "agy is disabled or unavailable",
                    )
                if lease.pinned:
                    raise _agy_busy()  # ruff: ignore[raise-within-try]
                handed_off = True  # the detachable task now owns the descriptor
                return await _await_codex(execute(), lease, on_done=admitted.close)
    except TimeoutError as exc:
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT, "agent run timed out"
        ) from exc
    except HTTPException:
        raise
    except IdleTimeoutError as exc:
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT, detail=IDLE_DETAIL
        ) from exc
    except agy.AgyModelError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except agy.AgyUnavailableError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "agy is disabled or unavailable"
        ) from exc
    except Exception as exc:
        logger.exception("agy execution failed")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "agent execution failed"
        ) from exc
    finally:
        activity_stack.close()
        if not handed_off:
            admitted.close()


async def _with_disconnect(
    request: Request, operation: Coroutine[Any, Any, T]
) -> T | Response:
    """Await an operation, answering 499 when the client disconnects.

    Returns:
        The operation result, or a 499 response after a disconnect.

    Raises:
        asyncio.CancelledError: If cancelled for another reason.
    """
    task = cast("asyncio.Task[object]", asyncio.current_task())
    client_gone = False

    async def watch_disconnect() -> None:
        nonlocal client_gone
        while not await request.is_disconnected():  # ruff: ignore[async-busy-wait]
            await asyncio.sleep(DISCONNECT_POLL_INTERVAL)
        client_gone = True
        task.cancel()

    watcher = asyncio.create_task(watch_disconnect())
    try:
        return await operation
    except asyncio.CancelledError:
        if client_gone and task.uncancel() == 0:
            return Response(status_code=499)
        raise
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


@asynccontextmanager
async def _muse_slot(app: FastAPI) -> AsyncGenerator[_SlotLease, None]:
    """Acquire Muse capacity.

    Yields:
        After acquiring the slot.

    Raises:
        HTTPException: If capacity is exhausted.
    """
    semaphore: asyncio.Semaphore = app.state.muse_semaphore
    if semaphore.locked():
        if not app.state.settings.muse_enabled or (
            time.monotonic() < app.state.muse_probe_expires
            and not app.state.muse_healthy
        ):
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Muse is disabled or unavailable"
            )
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "agent concurrency limit reached"
        )
    await semaphore.acquire()
    lease = _SlotLease(semaphore)
    try:
        yield lease
    finally:
        if not lease.claimed:
            lease.release()


async def _muse_available(app: FastAPI, *, lease: _SlotLease | None = None) -> bool:
    settings: Settings = app.state.settings
    if not settings.muse_enabled:
        return False
    if time.monotonic() < app.state.muse_probe_expires:
        return cast("bool", app.state.muse_healthy)
    async with app.state.muse_probe_lock:
        now = time.monotonic()
        if now >= app.state.muse_probe_expires:
            if lease is None:
                semaphore: asyncio.Semaphore = app.state.muse_utility_semaphore
                if semaphore.locked():
                    # Listing never fails or waits while the utility slot is busy.
                    return cast("bool", app.state.muse_healthy)
                async with _semaphore_slot(semaphore) as acquired:
                    app.state.muse_healthy = await _timed_muse_probe(app, acquired)
            else:
                app.state.muse_healthy = await _timed_muse_probe(app, lease)
            app.state.muse_probe_expires = time.monotonic() + 30
    return cast("bool", app.state.muse_healthy)


async def _timed_muse_probe(app: FastAPI, lease: _SlotLease) -> bool:
    """Release the caller at the deadline while cleanup retains capacity.

    Returns:
        The probe result, or false on timeout.

    Raises:
        asyncio.CancelledError: If the caller is cancelled.
    """
    task = asyncio.create_task(muse.probe(app.state.settings.muse_bin))
    try:
        done, _ = await asyncio.wait({task}, timeout=MUSE_PROBE_TIMEOUT)
    except asyncio.CancelledError:
        _detach_muse(task, lease)
        app.state.muse_healthy = False
        expires = time.monotonic() + 30
        app.state.muse_probe_expires = expires

        def invalidate(_operation: asyncio.Task[bool]) -> None:  # pragma: no cover
            if app.state.muse_probe_expires == expires:
                app.state.muse_probe_expires = 0

        task.add_done_callback(invalidate)
        raise
    if done:
        return task.result()
    _detach_muse(task, lease)
    return False


def _detach_muse(task: asyncio.Task[Any], lease: _SlotLease) -> None:
    """Transfer capacity to a cancelled operation until its cleanup finishes."""
    lease.claimed = True
    _pump_tasks.add(task)

    def finished(operation: asyncio.Task[Any]) -> None:
        _pump_tasks.discard(operation)
        lease.release()
        with suppress(asyncio.CancelledError):
            operation.exception()

    task.add_done_callback(finished)
    task.cancel()


async def _await_muse(operation: Coroutine[Any, Any, T], lease: _SlotLease) -> T:
    """Run an operation while allowing its cleanup to outlive the caller.

    Returns:
        The operation result.

    Raises:
        asyncio.CancelledError: If the caller is cancelled.
    """
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        _detach_muse(task, lease)
        raise


async def _muse_query(  # ruff: ignore[complex-structure, too-many-statements]
    body: MuseQueryRequest, request: Request
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    anchors: Anchors = request.app.state.anchors
    check_sandbox_opt_out(settings, sandbox=body.sandbox)
    cwd = resolve_cwd(settings, body.cwd)
    if body.sandbox:
        check_sandbox_cwd(cwd)
    timeout = body.timeout_seconds or settings.max_timeout_seconds
    if timeout > settings.max_timeout_seconds:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"timeout_seconds exceeds server maximum {settings.max_timeout_seconds}",
        )
    if not settings.muse_enabled or (
        time.monotonic() < request.app.state.muse_probe_expires
        and not request.app.state.muse_healthy
    ):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Muse is disabled or unavailable"
        )
    # Admission and the cheap preflight precede any queueing, as for the
    # other agent paths; the descriptor is released when the task finishes.
    admitted = anchors.admit(cwd, scratch=body.cwd is None)
    activity_stack = ExitStack()
    activity = activity_stack.enter_context(
        request.app.state.activity.track(
            "sync_query", "muse", model=body.model, workspace=cwd
        )
    )
    activity.wait("workspace")

    async def execute() -> dict[str, Any]:
        async with request.app.state.jobs.workspace(
            cwd, wait=settings.workspace_lease_wait_seconds
        ):
            activity.wait("slot")
            async with _muse_slot(request.app) as lease:
                activity.wait("probe")
                if not await _muse_available(request.app, lease=lease):
                    raise HTTPException(
                        status.HTTP_503_SERVICE_UNAVAILABLE,
                        "Muse is disabled or unavailable",
                    )
                activity.run()
                async with (
                    turn_tmpdir(settings, anchors, admitted) as tmpdir,
                    idle_guard(settings.turn_idle_seconds),
                ):
                    return await muse.run_muse(
                        prompt=body.prompt,
                        cwd=str(cwd),
                        model=body.model or settings.muse_model,
                        effort=body.effort,
                        binary=settings.muse_bin,
                        tmpdir=str(tmpdir),
                        sandbox=body.sandbox,
                    )

    try:
        check_space(settings, anchors, admitted)
        task = asyncio.create_task(execute())
    except BaseException:
        admitted.close()
        activity_stack.close()
        raise
    task.add_done_callback(lambda _: admitted.close())
    try:
        async with asyncio.timeout(timeout):
            return await asyncio.shield(task)
    except (TimeoutError, asyncio.CancelledError) as exc:
        task.cancel()
        _pump_tasks.add(task)

        def finished(operation: asyncio.Task[Any]) -> None:
            _pump_tasks.discard(operation)
            with suppress(asyncio.CancelledError, Exception):
                operation.result()

        task.add_done_callback(finished)
        if isinstance(exc, TimeoutError):
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "agent run timed out"
            ) from exc
        raise
    except HTTPException:
        raise
    except IdleTimeoutError as exc:
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT, detail=IDLE_DETAIL
        ) from exc
    except Exception as exc:
        logger.exception("Muse execution failed")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "agent execution failed"
        ) from exc
    finally:
        activity_stack.close()


async def _muse_query_with_disconnect(
    body: MuseQueryRequest, request: Request
) -> dict[str, Any] | Response:
    task = cast("asyncio.Task[object]", asyncio.current_task())
    client_gone = False

    async def watch_disconnect() -> None:
        nonlocal client_gone
        while not await request.is_disconnected():  # ruff: ignore[async-busy-wait]
            await asyncio.sleep(DISCONNECT_POLL_INTERVAL)
        client_gone = True
        task.cancel()

    watcher = asyncio.create_task(watch_disconnect())
    try:
        return await _muse_query(body, request)
    except asyncio.CancelledError:  # pragma: no cover
        if client_gone and task.uncancel() == 0:  # pragma: no cover
            return Response(status_code=499)  # pragma: no cover
        raise
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


def _add_meta_routes(app: FastAPI, settings: Settings) -> None:  # ruff: ignore[complex-structure,too-many-statements]
    """Register the health and info routes."""

    @app.get("/health")
    async def health() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        """Report API process readiness.

        Returns:
            Status for the running HTTP server.
        """
        return {"status": "ok"}

    @app.get("/v1/info", dependencies=[Auth])
    async def info() -> InfoResponse:  # pyright: ignore[reportUnusedFunction]
        """Describe server defaults.

        Returns:
            Server capabilities.
        """
        return InfoResponse(
            version=VERSION,
            stateless=True,
            default_model=settings.claude_model,
            workspace_root=str(settings.workspace_root),
            default_permission_mode=settings.claude_permission_mode,
            default_allowed_tools=list(settings.claude_allowed_tools),
            max_concurrency=settings.claude_max_concurrency,
            auth_required=bool(settings.api_key and settings.api_key.strip()),
            sandbox_allowed_domains=list(settings.claude_sandbox_allowed_domains),
        )

    @app.get("/v1/activity", dependencies=[Auth], response_model=ActivityResponse)
    async def activity() -> ActivityResponse:  # pyright: ignore[reportUnusedFunction]
        """Report in-flight agent operations and per-agent capacity.

        Returns:
            Snapshot with contract fields only; never prompts or results.
        """
        entries = app.state.activity.snapshot()
        counts = ActivityCounts(
            sync_query=sum(1 for e in entries if e.kind == "sync_query"),
            job=sum(1 for e in entries if e.kind == "job"),
            total=len(entries),
        )
        capacity: dict[str, CapacityEntry] = {}
        for agent, limit, semaphore in (
            ("claude", settings.claude_max_concurrency, app.state.semaphore),
            ("codex", settings.codex_max_concurrency, app.state.codex_semaphore),
            ("muse", settings.muse_max_concurrency, app.state.muse_semaphore),
            ("agy", settings.agy_max_concurrency, app.state.agy_semaphore),
        ):
            # asyncio.Semaphore has no public remaining-value API; _value is
            # its free-slot count, so in_use includes detached cleanup that
            # still holds a slot and excludes utility slots (other pools).
            capacity[agent] = CapacityEntry(
                limit=limit,
                in_use=limit - semaphore._value,  # ruff: ignore[private-member-access]  # pyright: ignore[reportPrivateUsage]
            )
        return ActivityResponse(
            generated_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            activities=[ActivityEntry.model_validate(e.public()) for e in entries],
            counts=counts,
            capacity=capacity,
        )

    @app.get("/v1/agents", dependencies=[Auth])
    async def agents() -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
        return {
            "claude": {
                "enabled": True,
                "healthy": await _claude_available(app),
                "default_model": settings.claude_model,
                "supports": {
                    "sandbox": True,
                    "network_access": False,
                    "rate_limits": True,
                    "streaming": False,
                },
            },
            "codex": {
                "enabled": settings.codex_enabled,
                "healthy": await _codex_available(app),
                "default_model": None,
                "supports": {
                    "sandbox": True,
                    "network_access": True,
                    "rate_limits": True,
                    "streaming": False,
                },
            },
            "muse": {
                "enabled": settings.muse_enabled,
                "healthy": await _muse_available(app),
                "default_model": settings.muse_model,
                "supports": {
                    "sandbox": True,
                    "network_access": True,
                    "rate_limits": True,
                    "streaming": False,
                },
            },
            "agy": {
                "enabled": settings.agy_enabled,
                "healthy": await _agy_available(app),
                "default_model": settings.agy_model,
                "version": agy.last_agent_version,
                "supports": {
                    "sandbox": True,
                    "network_access": False,
                    "rate_limits": True,
                    "streaming": False,
                },
            },
        }

    @app.get(
        "/v1/agents/claude/rate-limits",
        dependencies=[Auth],
        response_model=dict[str, Any],
    )
    async def claude_rate_limits(  # ruff: ignore[complex-structure, too-many-statements, too-many-locals, too-many-branches]  # pyright: ignore[reportUnusedFunction]
        request: Request,
    ) -> dict[str, Any] | Response:
        body = QueryRequest(
            agent="claude",
            prompt="/usage",
            allowed_tools=[],
            max_turns=1,
            include_messages=False,
        )
        anchors: Anchors = app.state.anchors
        utility: asyncio.Semaphore = app.state.claude_utility_semaphore
        prepared: tuple[Admitted, Path | None, float, asyncio.Semaphore] | None = None
        task = cast("asyncio.Task[object]", asyncio.current_task())
        client_gone = False

        async def watch_disconnect() -> None:
            nonlocal client_gone
            while not await request.is_disconnected():  # ruff: ignore[async-busy-wait]
                await asyncio.sleep(DISCONNECT_POLL_INTERVAL)
            client_gone = True
            task.cancel()

        watcher = asyncio.create_task(watch_disconnect())
        options_built = False
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            async with (
                asyncio.timeout(app.state.settings.max_timeout_seconds),
                app.state.claude_usage_lock,
            ):
                if time.monotonic() < app.state.claude_usage_expires or (
                    utility.locked() and app.state.claude_usage
                ):
                    return cast("dict[str, Any]", app.state.claude_usage)
                prepared = await _prepare(request, body, semaphore=utility)
                admitted, home, _, _ = prepared
                cwd = admitted.path
                # tools=[] cannot touch the fresh scratch cwd: no workspace lease.
                async with turn_tmpdir(settings, anchors, admitted) as tmpdir:
                    options = build_options(body, settings, cwd, home, tmpdir)
                    options.tools = []
                    options_built = True
                    stream = app.state.runner.stream(body.prompt, options)
                    async with aclosing(
                        cast("AsyncGenerator[Message]", stream)
                    ) as messages:
                        result = await collect_result(messages, include_messages=False)
                if result.is_error:
                    msg = "Claude rate limits failed"
                    raise AgentExecutionError(msg)  # ruff: ignore[raise-within-try]
                app.state.claude_usage = {
                    **parse_usage(result.result or ""),
                    "backend": result.model_dump(mode="json"),
                }
                app.state.claude_usage_expires = time.monotonic() + CLAUDE_USAGE_TTL
                return cast("dict[str, Any]", app.state.claude_usage)
        except asyncio.CancelledError:
            if client_gone and task.uncancel() == 0:
                return Response(status_code=499)
            raise
        except TimeoutError as exc:
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "Claude rate limits timed out"
            ) from exc
        except HTTPException:
            raise
        except SandboxSetupError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        except Exception as exc:
            if not options_built:
                raise
            logger.exception("Claude rate limits failed")
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "Claude rate limits failed"
            ) from exc
        finally:
            watcher.cancel()
            try:
                cancelling = task.cancelling()
                try:
                    await watcher
                except asyncio.CancelledError:
                    if task.cancelling() > cancelling:
                        raise
            finally:
                if prepared is not None:
                    prepared[0].close()
                    prepared[3].release()

    @app.get("/v1/agents/codex/rate-limits", dependencies=[Auth])
    async def rate_limits() -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
        if not settings.codex_enabled or (
            time.monotonic() < app.state.codex_probe_expires
            and not app.state.codex_healthy
        ):
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Codex is disabled or unavailable"
            )
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            async with (
                asyncio.timeout(settings.max_timeout_seconds),
                app.state.codex_usage_lock,
            ):
                utility: asyncio.Semaphore = app.state.codex_utility_semaphore
                if time.monotonic() < app.state.codex_usage_expires or (
                    utility.locked() and app.state.codex_usage
                ):
                    return cast("dict[str, Any]", app.state.codex_usage)
                async with _semaphore_slot(utility) as lease:
                    if not await _codex_available(app, lease=lease):
                        raise HTTPException(  # ruff: ignore[raise-within-try]
                            status.HTTP_503_SERVICE_UNAVAILABLE,
                            "Codex is disabled or unavailable",
                        )
                    usage = await _await_codex(
                        codex.read_rate_limits(settings.codex_bin), lease
                    )
                app.state.codex_usage = usage
                app.state.codex_usage_expires = time.monotonic() + CODEX_USAGE_TTL
                return usage
        except TimeoutError as exc:
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "Codex rate limits timed out"
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Codex rate limits failed")
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "Codex rate limits failed"
            ) from exc

    @app.get(
        "/v1/agents/muse/rate-limits",
        dependencies=[Auth],
        response_model=dict[str, Any],
    )
    async def muse_rate_limits(request: Request) -> dict[str, Any]:  # ruff: ignore[complex-structure]
        settings: Settings = request.app.state.settings
        if not settings.muse_enabled or (
            time.monotonic() < app.state.muse_probe_expires
            and not app.state.muse_healthy
        ):
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Muse is disabled or unavailable"
            )
        try:  # ruff: ignore[too-many-nested-blocks, too-many-statements-in-try-clause]
            async with asyncio.timeout(settings.max_timeout_seconds):
                async with app.state.muse_usage_lock:
                    utility: asyncio.Semaphore = app.state.muse_utility_semaphore
                    if time.monotonic() < app.state.muse_usage_expires or (
                        utility.locked() and app.state.muse_usage
                    ):
                        return cast("dict[str, Any]", app.state.muse_usage)
                    async with _semaphore_slot(utility) as lease:
                        if not await _muse_available(app, lease=lease):
                            raise HTTPException(  # ruff: ignore[raise-within-try]
                                status.HTTP_503_SERVICE_UNAVAILABLE,
                                "Muse is disabled or unavailable",
                            )

                        async def refresh() -> None:
                            was_dispatched = False

                            def dispatched() -> None:
                                nonlocal was_dispatched
                                was_dispatched = True
                                app.state.muse_usage_expires = time.monotonic() + 60

                            try:
                                raw = await muse.read_usage(
                                    settings.muse_bin, dispatched
                                )
                                app.state.muse_usage = {
                                    **muse.parse_usage(raw),
                                    "backend": raw,
                                }
                            finally:
                                if not was_dispatched:
                                    app.state.muse_usage_expires = 0

                        empty: dict[str, Any] = {}
                        app.state.muse_usage = {
                            **muse.parse_usage(empty),
                            "backend": empty,
                        }
                        app.state.muse_usage_expires = float("inf")
                        await _await_muse(refresh(), lease)
                        return cast("dict[str, Any]", app.state.muse_usage)
        except TimeoutError as exc:
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "Muse rate limits timed out"
            ) from exc
        except HTTPException:
            raise
        except muse.MuseUnavailableError as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Muse is disabled or unavailable"
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "Muse rate limits failed"
            ) from exc

    @app.get(
        "/v1/agents/agy/rate-limits",
        dependencies=[Auth],
        response_model=dict[str, Any],
    )
    async def agy_rate_limits(request: Request) -> dict[str, Any]:
        settings: Settings = request.app.state.settings
        if not settings.agy_enabled or (
            time.monotonic() < app.state.agy_probe_expires and not app.state.agy_healthy
        ):
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "agy is disabled or unavailable"
            )
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            async with asyncio.timeout(settings.max_timeout_seconds):
                async with app.state.agy_usage_lock:
                    utility: asyncio.Semaphore = app.state.agy_utility_semaphore
                    if time.monotonic() < app.state.agy_usage_expires or (
                        utility.locked() and app.state.agy_usage
                    ):
                        return cast("dict[str, Any]", app.state.agy_usage)
                    async with _semaphore_slot(utility) as lease:
                        if not await _agy_available(app, lease=lease):
                            raise HTTPException(  # ruff: ignore[raise-within-try]
                                status.HTTP_503_SERVICE_UNAVAILABLE,
                                "agy is disabled or unavailable",
                            )
                        if lease.pinned:
                            # The probe's child is still being reaped and owns
                            # the slot: never start the usage child beside it.
                            raise _agy_busy()  # ruff: ignore[raise-within-try]
                        raw = await agy.read_usage(settings.agy_bin, lease=lease)
                        usage = {**agy.parse_usage(raw), "backend": raw}
                        try:
                            # Encode to the actual JSON bytes (not just JSON-mode
                            # Python objects, which accept lone surrogates the
                            # response encoder rejects): never cache what the
                            # framework cannot send.
                            _USAGE_RESPONSE.dump_json(usage)
                        except Exception:  # ruff: ignore[blind-except]  # fail closed
                            empty: dict[str, Any] = {}
                            usage = {**agy.parse_usage(empty), "backend": empty}
                        app.state.agy_usage = usage
                        app.state.agy_usage_expires = time.monotonic() + AGY_USAGE_TTL
                        return cast("dict[str, Any]", app.state.agy_usage)
        except TimeoutError as exc:
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "agy rate limits timed out"
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("agy rate limits failed")
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "agy rate limits failed"
            ) from exc

    _ = (
        health,
        info,
        activity,
        agents,
        claude_rate_limits,
        rate_limits,
        muse_rate_limits,
        agy_rate_limits,
    )


def _add_query_routes(app: FastAPI) -> None:  # ruff: ignore[complex-structure, too-many-statements]
    """Register the agent execution routes."""

    @app.post(
        "/v1/query",
        dependencies=[Auth],
        response_model=Annotated[
            QueryResponse | CodexQueryResponse | MuseQueryResponse | AgyQueryResponse,
            Field(discriminator="agent"),
        ],
    )
    async def run_query(  # ruff: ignore[complex-structure, too-many-statements, too-many-branches, too-many-locals]  # pyright: ignore[reportUnusedFunction]
        body: Annotated[
            QueryRequest | CodexQueryRequest | MuseQueryRequest | AgyQueryRequest,
            Field(discriminator="agent"),
        ],
        request: Request,
    ) -> QueryResponse | Response | dict[str, Any]:
        """Run one ephemeral agent query and return its result.

        Args:
            body: Query request.
            request: Incoming request.

        Returns:
            Final result and optional Claude message transcript.

        Raises:
            HTTPException: 502 on agent failure, 504 on timeout.
            asyncio.CancelledError: If cancellation is not solely due to disconnect.
        """
        if isinstance(body, CodexQueryRequest):
            return await _codex_query_with_disconnect(body, request)
        if isinstance(body, MuseQueryRequest):
            return await _muse_query_with_disconnect(body, request)
        if isinstance(body, AgyQueryRequest):
            return await _with_disconnect(request, _agy_query(body, request))
        settings: Settings = request.app.state.settings
        anchors: Anchors = request.app.state.anchors
        admitted, home, timeout, semaphore = await _prepare(
            request, body, check_claude_cache=True
        )
        cwd = admitted.path
        lease = _SlotLease(semaphore)
        activity_stack = ExitStack()
        activity = activity_stack.enter_context(
            request.app.state.activity.track(
                "sync_query", "claude", model=body.model, workspace=cwd
            )
        )
        agent_runner: AgentRunner = request.app.state.runner
        task = cast("asyncio.Task[object]", asyncio.current_task())

        client_gone = False

        async def watch_disconnect() -> None:
            nonlocal client_gone
            while not await request.is_disconnected():  # ASGI disconnect polling  # ruff: ignore[async-busy-wait]
                await asyncio.sleep(DISCONNECT_POLL_INTERVAL)
            logger.info("client disconnected; cancelling agent run")
            client_gone = True
            task.cancel()

        watcher = asyncio.create_task(watch_disconnect())
        options_built = False
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            async with asyncio.timeout(timeout):
                activity.wait("probe")
                if not await _claude_available(request.app, lease=lease):
                    raise HTTPException(  # ruff: ignore[raise-within-try]
                        status.HTTP_503_SERVICE_UNAVAILABLE,
                        "Claude is disabled or unavailable",
                    )
                activity.wait("workspace")
                async with (
                    request.app.state.jobs.workspace(
                        cwd, wait=settings.workspace_lease_wait_seconds
                    ),
                    turn_tmpdir(settings, anchors, admitted) as tmpdir,
                ):
                    activity.run()
                    options = build_options(body, settings, cwd, home, tmpdir)
                    mark = new_turn_mark()
                    options.env = {**options.env, TURN_MARK_ENV: mark}
                    options_built = True
                    stream = agent_runner.stream(body.prompt, options)
                    async with (
                        idle_guard(settings.turn_idle_seconds, kill_mark=mark),
                        aclosing(cast("AsyncGenerator[Message]", stream)) as messages,
                    ):
                        return await collect_result(
                            messages, include_messages=body.include_messages
                        )
        except asyncio.CancelledError:
            if client_gone and task.uncancel() == 0:
                return Response(status_code=499)
            raise
        except TimeoutError as exc:
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, "agent run timed out"
            ) from exc
        except HTTPException:
            raise
        except IdleTimeoutError as exc:
            raise HTTPException(
                status.HTTP_504_GATEWAY_TIMEOUT, detail=IDLE_DETAIL
            ) from exc
        except SandboxSetupError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        except AgentExecutionError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
        except Exception as exc:
            if not options_built:
                raise
            logger.exception("agent execution failed")
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "agent execution failed"
            ) from exc
        finally:
            watcher.cancel()
            try:
                with suppress(asyncio.CancelledError):
                    await watcher
            finally:
                activity_stack.close()
                admitted.close()
                if not lease.claimed:
                    lease.release()

    _ = run_query


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Open the durable queue and stop all owned jobs on shutdown."""
    if app.state.settings.allow_unauthenticated:
        logger.warning("AGSRV_ALLOW_UNAUTHENTICATED is enabled; bind only to loopback")
    app.state.anchors.open()
    app.state.jobs.start()
    try:
        yield
    finally:
        try:
            await muse.shutdown()
            await app.state.jobs.stop()
            if _pump_tasks:
                await asyncio.gather(*_pump_tasks, return_exceptions=True)
            await agy.shutdown()
        finally:
            await app.state.anchors.aclose()


def _add_job_routes(app: FastAPI) -> None:
    """Register durable polling and cancellation endpoints."""

    @app.post("/v1/jobs", dependencies=[Auth], status_code=status.HTTP_202_ACCEPTED)
    async def submit_job(  # pyright: ignore[reportUnusedFunction]
        body: Annotated[
            QueryRequest | CodexQueryRequest | MuseQueryRequest | AgyQueryRequest,
            Field(discriminator="agent"),
        ],
        request: Request,
        idempotency_key: Annotated[str | None, Header()] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        return cast(
            "dict[str, Any]",
            request.app.state.jobs.submit(body, authorization, idempotency_key),
        )

    @app.get("/v1/jobs", dependencies=[Auth])
    async def list_jobs(  # pyright: ignore[reportUnusedFunction]
        request: Request,
        status_filter: Annotated[str | None, Query(alias="status")] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        return cast(
            "dict[str, Any]",
            request.app.state.jobs.list(authorization, status_filter, limit),
        )

    @app.get("/v1/jobs/{job_id}", dependencies=[Auth])
    async def get_job(  # pyright: ignore[reportUnusedFunction]
        job_id: str,
        request: Request,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        return cast("dict[str, Any]", request.app.state.jobs.get(job_id, authorization))

    @app.post("/v1/jobs/{job_id}/cancel", dependencies=[Auth])
    async def cancel_job(  # pyright: ignore[reportUnusedFunction]
        job_id: str,
        request: Request,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        return cast(
            "dict[str, Any]", request.app.state.jobs.cancel(job_id, authorization)
        )

    _ = (submit_job, list_jobs, get_job, cancel_job)


def create_app(
    settings: Settings | None = None, runner: AgentRunner | None = None
) -> FastAPI:
    """Create the application.

    Args:
        settings: Server settings; read from the environment if omitted.
        runner: Agent runner; defaults to the real SDK runner.

    Returns:
        Configured FastAPI app.
    """
    settings = settings or Settings.from_env()
    app = FastAPI(
        title="agsrv",
        description="Stateless HTTP API for remote Claude Code execution.",
        version=VERSION,
        lifespan=_lifespan,
    )
    # Added first so it runs inside the host check (the last added is outermost).
    app.add_middleware(PreBodyGuardMiddleware, settings=settings)
    if settings.allow_unauthenticated:
        app.add_middleware(
            TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"]
        )
    app.state.settings = settings
    app.state.runner = runner or SdkAgentRunner()
    app.state.semaphore = asyncio.Semaphore(settings.claude_max_concurrency)
    app.state.codex_semaphore = asyncio.Semaphore(settings.codex_max_concurrency)
    for agent in ("claude", "codex", "muse", "agy"):
        setattr(
            app.state,
            f"{agent}_utility_semaphore",
            asyncio.Semaphore(UTILITY_CONCURRENCY),
        )
    app.state.claude_usage_lock = asyncio.Lock()
    app.state.claude_usage_expires = 0.0
    app.state.claude_usage = {}
    app.state.codex_usage_lock = asyncio.Lock()
    app.state.codex_usage_expires = 0.0
    app.state.codex_usage = {}
    app.state.claude_probe_lock = asyncio.Lock()
    app.state.claude_probe_expires = 0.0
    app.state.claude_healthy = False
    app.state.codex_probe_lock = asyncio.Lock()
    app.state.codex_probe_expires = 0.0
    app.state.codex_healthy = False
    app.state.anchors = Anchors(settings)
    app.state.muse_semaphore = asyncio.Semaphore(settings.muse_max_concurrency)
    app.state.muse_usage_lock = asyncio.Lock()
    app.state.muse_usage_expires = 0.0
    app.state.muse_usage = {}
    app.state.muse_probe_lock = asyncio.Lock()
    app.state.muse_probe_expires = 0.0
    app.state.muse_healthy = False
    app.state.agy_semaphore = asyncio.Semaphore(settings.agy_max_concurrency)
    app.state.agy_probe_lock = asyncio.Lock()
    app.state.agy_probe_expires = 0.0
    app.state.agy_healthy = False
    app.state.agy_usage_lock = asyncio.Lock()
    app.state.agy_usage_expires = 0.0
    app.state.agy_usage = {}
    app.state.activity = Registry()
    app.state.jobs = JobManager(app)
    _add_meta_routes(app, settings)
    _add_query_routes(app)
    _add_job_routes(app)
    return app


app = create_app()
