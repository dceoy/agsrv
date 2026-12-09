"""Durable single-worker job management for disconnected agent clients.

The SQLite journal survives client turnover and process restarts. Execution is
in-process and deliberately never replayed after an unclean server restart.
Run exactly one ASGI worker for a given jobs database.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import sqlite3
from contextlib import aclosing, asynccontextmanager, closing
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Annotated, Any, BinaryIO, cast
from uuid import uuid4

from fastapi import HTTPException, status
from pydantic import Field, TypeAdapter, ValidationError

from agsrv import agy, codex, muse
from agsrv.claude import AgentExecutionError, build_options, collect_result
from agsrv.idle import TURN_MARK_ENV, IdleTimeoutError, idle_guard, new_turn_mark
from agsrv.sandbox import SandboxSetupError, service_home
from agsrv.schemas import (
    AgyQueryRequest,
    CodexQueryRequest,
    MuseQueryRequest,
    QueryRequest,
)
from agsrv.security import (
    check_agy_sandbox_cwd,
    check_permission_mode,
    check_sandbox_cwd,
    check_sandbox_opt_out,
    check_sandbox_request,
    resolve_cwd,
)
from agsrv.tmpguard import Admitted, check_space, turn_tmpdir

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from claude_agent_sdk import Message
    from fastapi import FastAPI

    from agsrv.config import Settings

logger = logging.getLogger(__name__)
TERMINAL = frozenset({"succeeded", "failed", "cancelled", "interrupted"})
MAX_IDEMPOTENCY_KEY_LENGTH = 128
RETRY_AFTER = {"Retry-After": "5"}
AnyRequest = QueryRequest | CodexQueryRequest | MuseQueryRequest | AgyQueryRequest
_REQUEST: TypeAdapter[AnyRequest] = TypeAdapter(
    Annotated[AnyRequest, Field(discriminator="agent")]
)
STATUSES = frozenset({"queued", "running"}) | TERMINAL


def _now() -> str:
    """Return a lexically sortable UTC timestamp."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _principal(authorization: str | None) -> str:
    """Identify the authenticated bearer principal without persisting its key.

    Returns:
        SHA-256 principal identifier.
    """
    return hashlib.sha256((authorization or "anonymous").encode()).hexdigest()


def _canonical(body: AnyRequest) -> str:
    """Serialize validated requests in a stable canonical representation.

    Returns:
        Canonical JSON string.
    """
    # Preserve hashes for jobs submitted before these opt-in settings existed.
    exclude: dict[str, Any] = {}
    if isinstance(body, CodexQueryRequest) and body.options.service_tier is None:
        exclude["options"] = {"service_tier"}
    if isinstance(body, QueryRequest) and not body.fast_mode:
        exclude["fast_mode"] = True
    if body.repo is None:
        exclude["repo"] = True
    return json.dumps(
        body.model_dump(mode="json", exclude=exclude),
        sort_keys=True,
        separators=(",", ":"),
    )


class JobManager:
    """SQLite-backed, bounded in-process scheduler for asynchronous agent runs."""

    def __init__(self, app: FastAPI) -> None:
        """Create a scheduler for the supplied application."""
        self.app = app
        settings: Settings = app.state.settings
        self.path = settings.jobs_db_path
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.workspaces: set[Path] = set()
        self.lease_waiting: set[str] = set()
        self.workspace_condition = asyncio.Condition()
        self.running_slots = asyncio.Semaphore(
            settings.claude_max_concurrency
            + settings.codex_max_concurrency
            + settings.muse_max_concurrency
            + settings.agy_max_concurrency
        )
        self.started = False
        self.stopping = False
        self._lock_file: BinaryIO | None = None

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def start(self) -> None:
        """Initialize storage, owning its database for the worker lifetime.

        Raises:
            RuntimeError: If another worker already owns the database.
        """
        if self.started:
            return
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = self.path.with_name(self.path.name + ".lock").open("a+b")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock.close()
            msg = "jobs database is owned by another worker"
            raise RuntimeError(msg) from exc
        self._lock_file = lock
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            with closing(self._connect()) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute(
                    """CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        caller TEXT NOT NULL,
                        idempotency_key TEXT,
                        payload_hash TEXT NOT NULL,
                        request_json TEXT NOT NULL,
                        agent TEXT NOT NULL,
                        workspace TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        started_at TEXT,
                        finished_at TEXT,
                        result_json TEXT,
                        error_code TEXT,
                        cancel_requested INTEGER NOT NULL DEFAULT 0
                    )"""
                )
                db.execute(
                    """CREATE UNIQUE INDEX IF NOT EXISTS jobs_idempotency
                       ON jobs (caller, idempotency_key)
                       WHERE idempotency_key IS NOT NULL"""
                )
                # Jobs that never started are safe to run; started ones are not.
                db.execute(
                    "UPDATE jobs SET status='interrupted', finished_at=?, "
                    "error_code='server_interrupted' "
                    "WHERE status='running' OR (status='queued' "
                    "AND started_at IS NOT NULL)",
                    (_now(),),
                )
                pending = db.execute(
                    "SELECT * FROM jobs WHERE status='queued' "
                    "AND started_at IS NULL ORDER BY created_at"
                ).fetchall()
                db.commit()
            self.path.chmod(0o600)
        except BaseException:
            lock.close()
            self._lock_file = None
            raise
        self.started = True
        self.stopping = False
        self._reschedule(pending)

    def _reschedule(self, rows: list[sqlite3.Row]) -> None:
        """Re-validate and re-run jobs that were queued but never started."""
        if not rows:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # no loop to schedule on: leave them queued
            logger.warning("cannot reschedule %d queued jobs: no event loop", len(rows))
            return
        settings: Settings = self.app.state.settings
        with closing(self._connect()) as db:
            total = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')"
            ).fetchone()[0]
        excess = max(0, total - settings.jobs_max_pending)  # limit lowered since
        for index, row in enumerate(rows):
            if index >= len(rows) - excess:  # newest jobs yield first
                logger.warning("queued job %s exceeds pending limit", row["job_id"])
                self._finish(row["job_id"], "failed", None, "queue_full")
                continue
            try:
                body = _REQUEST.validate_json(row["request_json"])
                admitted = self.app.state.anchors.admit(
                    self._validate(body),
                    scratch=body.cwd is None and body.repo is None,
                )
            except (ValidationError, HTTPException, OSError, ValueError):
                logger.warning("queued job %s failed revalidation", row["job_id"])
                self._finish(row["job_id"], "failed", None, "revalidation_failed")
                continue
            try:
                check_space(settings, self.app.state.anchors, admitted)
            except HTTPException:
                admitted.close()
                logger.warning("queued job %s: insufficient space", row["job_id"])
                self._finish(row["job_id"], "failed", None, "revalidation_failed")
                continue
            with closing(self._connect()) as db:
                db.execute(
                    "UPDATE jobs SET workspace=? WHERE job_id=?",
                    (str(admitted.path), row["job_id"]),
                )
                db.commit()
            self._schedule(row["job_id"], body, admitted)

    def _schedule(self, job_id: str, body: AnyRequest, admitted: Admitted) -> None:
        task = asyncio.create_task(self._run(job_id, body, admitted))
        task.add_done_callback(lambda _: admitted.close())  # even if never started
        self.tasks[job_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(job_id, None))

    def _gc(self, db: sqlite3.Connection) -> None:
        """Expire only terminal records; their idempotency keys expire with them."""
        cutoff = (
            datetime.now(UTC)
            - timedelta(seconds=self.app.state.settings.jobs_retention_seconds)
        ).isoformat(timespec="milliseconds")
        db.execute(
            "DELETE FROM jobs WHERE status IN ('succeeded','failed','cancelled',"
            "'interrupted') AND finished_at < ?",
            (cutoff,),
        )

    def _validate(self, body: AnyRequest) -> Path:
        """Validate execution policy before creating a durable record.

        Returns:
            Resolved workspace path.

        Raises:
            HTTPException: If the execution policy is invalid.
        """
        settings: Settings = self.app.state.settings
        cwd = resolve_cwd(settings, body.cwd, repo=body.repo)
        if body.timeout_seconds is not None and (
            body.timeout_seconds > settings.max_timeout_seconds
        ):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "timeout_seconds exceeds server maximum "
                f"{settings.max_timeout_seconds}",
            )
        if isinstance(body, CodexQueryRequest):
            return cwd
        if isinstance(body, QueryRequest):
            check_permission_mode(settings, body.permission_mode)
            check_sandbox_request(settings, body.sandbox, body.permission_mode)
        else:
            check_sandbox_opt_out(settings, sandbox=body.sandbox)
        if body.sandbox:
            if isinstance(body, AgyQueryRequest):
                check_agy_sandbox_cwd(cwd)
            else:
                check_sandbox_cwd(cwd)
        return cwd

    def submit(
        self,
        body: AnyRequest,
        authorization: str | None,
        idempotency_key: str | None,
    ) -> dict[str, Any]:
        """Atomically deduplicate and enqueue a bounded job.

        Returns:
            Accepted job identifier and polling URL.

        Raises:
            HTTPException: If validation or queue capacity checks fail.
        """
        self.start()
        if self.stopping:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "server stopping")
        if idempotency_key is not None and (
            not 1 <= len(idempotency_key) <= MAX_IDEMPOTENCY_KEY_LENGTH
            or not idempotency_key.isascii()
            or not idempotency_key.isprintable()
        ):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "invalid Idempotency-Key")
        admitted = self.app.state.anchors.admit(
            self._validate(body),
            scratch=body.cwd is None and body.repo is None,
        )
        try:
            return self._enqueue(body, authorization, idempotency_key, admitted)
        except BaseException:
            admitted.close()
            raise

    def _enqueue(
        self,
        body: AnyRequest,
        authorization: str | None,
        idempotency_key: str | None,
        admitted: Admitted,
    ) -> dict[str, Any]:
        """Deduplicate and enqueue a job; owns ``admitted`` once it is scheduled.

        Returns:
            Accepted job identifier and polling URL.

        Raises:
            HTTPException: If validation or queue capacity checks fail.
        """
        cwd = admitted.path
        payload = _canonical(body)
        settings: Settings = self.app.state.settings
        if len(payload.encode()) > settings.jobs_max_payload_bytes:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "job payload too large"
            )
        caller = _principal(authorization)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        job_id = uuid4().hex
        created = _now()
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            self._gc(db)
            existing = (
                db.execute(
                    "SELECT job_id, payload_hash, status FROM jobs "
                    "WHERE caller=? AND idempotency_key=?",
                    (caller, idempotency_key),
                ).fetchone()
                if idempotency_key is not None
                else None
            )
            if existing is not None:
                if existing["payload_hash"] != digest:
                    raise HTTPException(
                        status.HTTP_409_CONFLICT, "Idempotency-Key payload mismatch"
                    )
                admitted.close()  # a replay owns no turn
                return self._accepted(existing["job_id"], existing["status"])
            check_space(settings, self.app.state.anchors, admitted)
            pending = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')"
            ).fetchone()[0]
            if pending >= settings.jobs_max_pending:
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    "job queue is full",
                    headers=RETRY_AFTER,
                )
            db.execute(
                """INSERT INTO jobs
                   (job_id, caller, idempotency_key, payload_hash, request_json,
                    agent, workspace, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?)""",
                (
                    job_id,
                    caller,
                    idempotency_key,
                    digest,
                    payload,
                    body.agent,
                    str(cwd),
                    created,
                ),
            )
            db.commit()
        self._schedule(job_id, body, admitted)
        return self._accepted(job_id, "queued")

    @staticmethod
    def _accepted(job_id: str, state: str) -> dict[str, Any]:
        return {
            "job_id": job_id,
            "status": state,
            "status_url": f"/v1/jobs/{job_id}",
        }

    def _row(self, job_id: str, authorization: str | None) -> sqlite3.Row:
        self.start()
        with closing(self._connect()) as db:
            self._gc(db)
            db.commit()
            row = db.execute(
                "SELECT * FROM jobs WHERE job_id=? AND caller=?",
                (job_id, _principal(authorization)),
            ).fetchone()
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
        return row

    def _public(self, row: sqlite3.Row) -> dict[str, Any]:
        result = json.loads(row["result_json"]) if row["result_json"] else None
        code = row["error_code"]
        waiting = row["status"] == "queued" and row["job_id"] in self.lease_waiting
        return {
            "job_id": row["job_id"],
            "agent": row["agent"],
            "status": row["status"],
            "workspace": row["workspace"],
            "waiting_for": "workspace" if waiting else None,
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "result": result,
            "error": {"code": code, "message": code.replace("_", " ")}
            if code
            else None,
        }

    def get(self, job_id: str, authorization: str | None) -> dict[str, Any]:
        """Retrieve a job only within its authenticated bearer scope.

        Returns:
            Public job status and result.
        """
        return self._public(self._row(job_id, authorization))

    def list(
        self, authorization: str | None, state: str | None = None, limit: int = 50
    ) -> dict[str, Any]:
        """List the caller's jobs, newest first, without result bodies.

        Returns:
            Public job views under ``jobs``.

        Raises:
            HTTPException: If ``state`` is not a known job status.
        """
        if state is not None and state not in STATUSES:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "unknown job status")
        self.start()
        caller = _principal(authorization)
        with closing(self._connect()) as db:
            self._gc(db)
            db.commit()
            rows = db.execute(
                "SELECT * FROM jobs WHERE caller=? "
                "AND (? IS NULL OR status=?) "
                "ORDER BY created_at DESC LIMIT ?",
                (caller, state, state, limit),
            ).fetchall()
        return {
            "jobs": [{**self._public(row), "result": None} for row in rows],
        }

    def cancel(self, job_id: str, authorization: str | None) -> dict[str, Any]:
        """Request cancellation; queued jobs are cancelled atomically.

        Returns:
            The current public job status.
        """
        row = self._row(job_id, authorization)
        if row["status"] in TERMINAL:
            return self._public(row)
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """UPDATE jobs SET cancel_requested=1,
                   status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,
                   finished_at=CASE WHEN status='queued' THEN ? ELSE finished_at END
                   WHERE job_id=? AND caller=? AND status IN ('queued','running')""",
                (_now(), job_id, _principal(authorization)),
            )
            db.commit()
        task = self.tasks.get(job_id)
        if task is not None:
            task.cancel()
        return self.get(job_id, authorization)

    def _mark_running(self, job_id: str) -> bool:
        with closing(self._connect()) as db:
            cursor = db.execute(
                "UPDATE jobs SET status='running', started_at=? "
                "WHERE job_id=? AND status='queued' AND cancel_requested=0",
                (_now(), job_id),
            )
            db.commit()
            return cursor.rowcount == 1

    def _finish(
        self, job_id: str, outcome: str, result: dict[str, Any] | None, code: str | None
    ) -> None:
        settings: Settings = self.app.state.settings
        serialized = (
            json.dumps(result, separators=(",", ":"), ensure_ascii=False)
            if result is not None
            else None
        )
        if (
            serialized is not None
            and len(serialized.encode()) > settings.jobs_max_result_bytes
        ):
            compact = dict(cast("dict[str, Any]", result))
            if "messages" in compact:
                compact.pop("messages")
                compact["messages_truncated"] = True
                serialized = json.dumps(
                    compact, separators=(",", ":"), ensure_ascii=False
                )
            if len(serialized.encode()) > settings.jobs_max_result_bytes:
                serialized = json.dumps(
                    {
                        "agent": compact.get("agent"),
                        "is_error": outcome != "succeeded",
                        "result_truncated": True,
                    },
                    separators=(",", ":"),
                )
            if len(serialized.encode()) > settings.jobs_max_result_bytes:
                outcome, code, serialized = "failed", "result_too_large", None
        with closing(self._connect()) as db:
            db.execute(
                """UPDATE jobs SET status=?, finished_at=?, result_json=?, error_code=?
                   WHERE job_id=? AND status IN ('queued','running')""",
                (outcome, _now(), serialized, code, job_id),
            )
            db.commit()

    async def _acquire_workspace(
        self, cwd: Path, *, wait: float | None = None, job_id: str | None = None
    ) -> None:
        """Take the workspace lease.

        Args:
            cwd: Workspace to lease.
            wait: Maximum seconds to wait; ``None`` waits until the caller's
                own deadline.
            job_id: Durable job to flag as lease-waiting while blocked.

        Raises:
            HTTPException: 409 ``workspace_busy`` if ``wait`` elapses.
        """

        def free() -> bool:
            return not any(
                cwd.is_relative_to(active) or active.is_relative_to(cwd)
                for active in self.workspaces
            )

        async with self.workspace_condition:
            if job_id is not None and not free():
                self.lease_waiting.add(job_id)
            try:
                if wait is None:
                    await self.workspace_condition.wait_for(free)
                else:
                    try:
                        await asyncio.wait_for(
                            self.workspace_condition.wait_for(free), wait
                        )
                    except TimeoutError:
                        raise HTTPException(
                            status.HTTP_409_CONFLICT,
                            detail={
                                "code": "workspace_busy",
                                "message": "workspace is leased by another turn",
                            },
                            headers=RETRY_AFTER,
                        ) from None
            finally:
                if job_id is not None:
                    self.lease_waiting.discard(job_id)
            self.workspaces.add(cwd)

    async def _release_workspace(self, cwd: Path) -> None:
        async with self.workspace_condition:
            self.workspaces.discard(cwd)
            self.workspace_condition.notify_all()

    @asynccontextmanager
    async def workspace(
        self, cwd: Path, *, wait: float | None = None
    ) -> AsyncGenerator[None]:
        """Hold a shared exclusive workspace lease for any agent operation."""
        await self._acquire_workspace(cwd, wait=wait)
        try:
            yield
        finally:
            await self._release_workspace(cwd)

    async def _execute_agy(
        self, body: AgyQueryRequest, admitted: Admitted
    ) -> dict[str, Any]:
        """Run an agy job; its slot follows a child that outlives the turn.

        Returns:
            The agy result envelope.
        """
        from agsrv.main import _SlotLease  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[import-outside-top-level]

        settings: Settings = self.app.state.settings
        # The same semaphore bounds agy queries: one account-wide limit.
        semaphore: asyncio.Semaphore = self.app.state.agy_semaphore
        await semaphore.acquire()
        lease = _SlotLease(semaphore)
        try:
            async with (
                turn_tmpdir(settings, self.app.state.anchors, admitted) as tmpdir,
                idle_guard(settings.turn_idle_seconds),
            ):
                return await agy.run_agy(
                    prompt=body.prompt,
                    cwd=str(admitted.path),
                    model=body.model or settings.agy_model,
                    binary=settings.agy_bin,
                    tmpdir=str(tmpdir),
                    sandbox=body.sandbox,
                    lease=lease,
                )
        finally:
            if not lease.claimed:
                lease.release()

    async def _execute(
        self,
        body: AnyRequest,
        admitted: Admitted,
    ) -> dict[str, Any]:
        settings: Settings = self.app.state.settings
        anchors = self.app.state.anchors
        cwd = admitted.path
        idle = settings.turn_idle_seconds
        if isinstance(body, QueryRequest):
            from agsrv.main import _claude_available, _SlotLease  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[import-outside-top-level]

            semaphore: asyncio.Semaphore = self.app.state.semaphore
            await semaphore.acquire()
            lease = _SlotLease(semaphore)
            try:
                if not await _claude_available(self.app, lease=lease):
                    msg = "Claude unavailable"
                    raise RuntimeError(msg)
                async with turn_tmpdir(settings, anchors, admitted) as tmpdir:
                    home = service_home() if body.sandbox else None
                    options = build_options(body, settings, cwd, home, tmpdir)
                    mark = new_turn_mark()
                    options.env = {**options.env, TURN_MARK_ENV: mark}
                    runner = self.app.state.runner
                    stream = runner.stream(body.prompt, options)
                    async with (
                        idle_guard(idle, kill_mark=mark),
                        aclosing(cast("AsyncGenerator[Message]", stream)) as messages,
                    ):
                        result = await collect_result(
                            messages, include_messages=body.include_messages
                        )
                return result.model_dump(mode="json")
            finally:
                if not lease.claimed:
                    lease.release()
        if isinstance(body, CodexQueryRequest):
            if not settings.codex_enabled:
                msg = "Codex unavailable"
                raise RuntimeError(msg)
            async with (
                self.app.state.codex_semaphore,
                turn_tmpdir(settings, anchors, admitted) as tmpdir,
                idle_guard(idle),
            ):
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
        if isinstance(body, AgyQueryRequest):
            if not settings.agy_enabled:
                msg = "agy unavailable"
                raise agy.AgyUnavailableError(msg)
            return await self._execute_agy(body, admitted)
        if not settings.muse_enabled:
            msg = "Muse unavailable"
            raise RuntimeError(msg)
        async with (
            self.app.state.muse_semaphore,
            turn_tmpdir(settings, anchors, admitted) as tmpdir,
            idle_guard(idle),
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

    async def _run(  # ruff: ignore[complex-structure]
        self,
        job_id: str,
        body: AnyRequest,
        admitted: Admitted,
    ) -> None:
        cwd = admitted.path
        acquired = False
        try:  # ruff: ignore[too-many-statements-in-try-clause]
            timeout = (
                body.timeout_seconds or self.app.state.settings.max_timeout_seconds
            )
            async with asyncio.timeout(timeout):
                await self._acquire_workspace(cwd, job_id=job_id)
                acquired = True
                async with self.running_slots:
                    if not self._mark_running(job_id):
                        return
                    result = await self._execute(body, admitted)
            if result.get("is_error"):
                self._finish(
                    job_id, "failed", result, result.get("error_code") or "agent_failed"
                )
            else:
                self._finish(job_id, "succeeded", result, None)
        except asyncio.CancelledError:
            self._finish(
                job_id,
                "interrupted" if self.stopping else "cancelled",
                None,
                "server_interrupted" if self.stopping else "cancelled",
            )
        except TimeoutError:
            self._finish(job_id, "failed", None, "deadline_exceeded")
        except IdleTimeoutError:
            self._finish(job_id, "failed", None, "idle_timeout")
        except SandboxSetupError:
            self._finish(job_id, "failed", None, "sandbox_unavailable")
        except AgentExecutionError:
            self._finish(job_id, "failed", None, "agent_result_missing")
        except agy.AgyError as exc:
            self._finish(job_id, "failed", None, exc.job_error)
        except Exception:
            logger.exception("asynchronous agent job failed: %s", job_id)
            self._finish(job_id, "failed", None, "execution_failed")
        finally:
            if acquired:
                await self._release_workspace(cwd)

    async def stop(self) -> None:
        """Cancel owned jobs and relinquish the exclusive database lock."""
        self.stopping = True
        try:
            tasks = list(self.tasks.values())
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if self.started:
                with closing(self._connect()) as db:
                    db.execute(
                        "UPDATE jobs SET status='interrupted', finished_at=?, "
                        "error_code='server_interrupted' "
                        "WHERE status IN ('queued','running')",
                        (_now(),),
                    )
                    db.commit()
        finally:
            if self._lock_file is not None:
                self._lock_file.close()
                self._lock_file = None
            self.started = False
