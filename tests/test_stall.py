# ruff: file-ignore[unused-method-argument, pytest-raises-with-multiple-statements, blocking-path-method-in-async-function, float-equality-comparison, unused-async]
# pyright: reportUnknownMemberType=false, reportPossiblyUnboundVariable=false, reportArgumentType=false, reportPrivateUsage=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Workspace-lease stalls, idle watchdog, scratch cwd and the job list."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from agsrv import muse
from agsrv.config import Settings
from agsrv.idle import IdleTimeoutError, _children, idle_guard, touch
from agsrv.main import create_app
from agsrv.security import SCRATCH_DIR, resolve_cwd
from agsrv.tmpguard import TmpdirError, _make_scratch  # pyright: ignore[reportPrivateUsage]
from tests.test_main import FakeRunner, canned

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from claude_agent_sdk import ClaudeAgentOptions, Message

AUTH = {"Authorization": "Bearer secret"}
BODY = {"agent": "claude", "prompt": "inspect", "sandbox": False}


def _settings(root: Path, **overrides: Any) -> Settings:  # ruff: ignore[any-type]
    return replace(
        Settings(
            api_key="secret",
            workspace_root=root,
            jobs_db_path=root / "jobs.db",
            allow_unsandboxed=True,
        ),
        **overrides,
    )


class HangRunner(FakeRunner):
    """Runner that emits nothing and never finishes."""

    def stream(
        self, prompt: str, options: ClaudeAgentOptions
    ) -> AsyncIterator[Message]:
        """Return a stream that hangs.

        Returns:
            Silent async iterator.
        """
        self.stream_calls += 1
        return self._hang()

    async def _hang(self) -> AsyncIterator[Message]:
        await asyncio.sleep(3600)
        yield canned()[0]  # pragma: no cover


def _wait(client: TestClient, job_id: str) -> dict[str, Any]:
    for _ in range(500):
        value: dict[str, Any] = client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
        if value["status"] in {"succeeded", "failed", "cancelled", "interrupted"}:
            return value
        time.sleep(0.01)
    pytest.fail("job did not finish")


def test_sync_query_fails_fast_when_workspace_busy(tmp_path: Path) -> None:
    """A held lease yields 409 workspace_busy after the short wait, not a stall."""
    (tmp_path / "w").mkdir()
    settings = _settings(tmp_path, workspace_lease_wait_seconds=0.1)
    with TestClient(create_app(settings, FakeRunner())) as client:
        jobs = client.app.state.jobs  # type: ignore[attr-defined]
        started = time.monotonic()
        jobs.workspaces.add((tmp_path / "w").resolve())
        response = client.post("/v1/query", headers=AUTH, json={**BODY, "cwd": "w"})
        jobs.workspaces.clear()
        assert time.monotonic() - started < 5
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "workspace_busy"
        ok = client.post("/v1/query", headers=AUTH, json={**BODY, "cwd": "w"})
        assert ok.status_code == 200


def test_job_waiting_for_workspace_and_list(tmp_path: Path) -> None:
    """A lease-waiting job reports waiting_for and shows up in the list."""
    (tmp_path / "w").mkdir()
    with TestClient(create_app(_settings(tmp_path), FakeRunner())) as client:
        jobs = client.app.state.jobs  # type: ignore[attr-defined]
        jobs.workspaces.add((tmp_path / "w").resolve())
        job_id = client.post(
            "/v1/jobs", headers=AUTH, json={**BODY, "cwd": "w"}
        ).json()["job_id"]
        for _ in range(200):
            view = client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
            if view["waiting_for"]:
                break
            time.sleep(0.01)
        assert view["waiting_for"] == "workspace"
        assert view["status"] == "queued"
        listed = client.get("/v1/jobs?status=queued", headers=AUTH).json()["jobs"]
        assert [j["job_id"] for j in listed] == [job_id]
        assert listed[0]["workspace"] == str((tmp_path / "w").resolve())
        assert listed[0]["waiting_for"] == "workspace"
        assert client.get("/v1/jobs?status=running", headers=AUTH).json() == {
            "jobs": []
        }
        assert client.get("/v1/jobs?status=bogus", headers=AUTH).status_code == 400
        client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH)
        jobs.workspaces.clear()


def test_job_list_is_scoped_to_caller(tmp_path: Path) -> None:
    """Jobs submitted under one principal are invisible to another."""
    with TestClient(create_app(_settings(tmp_path), FakeRunner())) as client:
        jobs = client.app.state.jobs  # type: ignore[attr-defined]
        job_id = client.post("/v1/jobs", headers=AUTH, json=BODY).json()["job_id"]
        _wait(client, job_id)
        assert len(jobs.list("Bearer secret")["jobs"]) == 1
        assert jobs.list("Bearer other") == {"jobs": []}


def test_job_idle_timeout_releases_lease(tmp_path: Path) -> None:
    """A silent turn fails idle_timeout and frees its workspace."""
    settings = _settings(tmp_path, turn_idle_seconds=0.2)
    with TestClient(create_app(settings, HangRunner())) as client:
        job_id = client.post("/v1/jobs", headers=AUTH, json=BODY).json()["job_id"]
        done = _wait(client, job_id)
        assert done["status"] == "failed"
        assert done["error"]["code"] == "idle_timeout"
        assert client.app.state.jobs.workspaces == set()  # type: ignore[attr-defined]


def test_sync_idle_timeout_is_504(tmp_path: Path) -> None:
    """A silent synchronous turn answers 504 idle_timeout."""
    settings = _settings(tmp_path, turn_idle_seconds=0.2)
    with TestClient(create_app(settings, HangRunner())) as client:
        response = client.post("/v1/query", headers=AUTH, json=BODY)
        assert response.status_code == 504
        assert response.json()["detail"]["code"] == "idle_timeout"
        assert client.app.state.jobs.workspaces == set()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_idle_guard_progress_resets_and_expires() -> None:
    """Progress extends the limit; silence raises IdleTimeoutError."""
    async with idle_guard(0.3):
        for _ in range(4):
            await asyncio.sleep(0.15)
            touch()
    with pytest.raises(IdleTimeoutError):
        async with idle_guard(0.1):
            await asyncio.sleep(5)


@pytest.mark.asyncio
async def test_idle_guard_passes_outer_deadline_through() -> None:
    """An outer deadline is not mistaken for idleness."""
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1), idle_guard(30):
            await asyncio.sleep(5)


@pytest.mark.asyncio
async def test_idle_guard_kills_stray_child(tmp_path: Path) -> None:
    """Only children spawned in the turn's cwd during the turn are killed."""
    other = await asyncio.create_subprocess_exec("sleep", "60", cwd="/")
    process: asyncio.subprocess.Process | None = None
    with pytest.raises(IdleTimeoutError):
        async with idle_guard(0.2, kill_cwd=str(tmp_path.resolve())):
            process = await asyncio.create_subprocess_exec("sleep", "60", cwd=tmp_path)
            await asyncio.sleep(5)
    assert process is not None
    await asyncio.wait_for(process.wait(), 5)
    assert process.returncode == -9
    assert other.returncode is None
    other.kill()
    await other.wait()


@pytest.mark.asyncio
async def test_children_skips_unreadable_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    """A child whose cwd cannot be read is ignored."""
    child = await asyncio.create_subprocess_exec("sleep", "60")

    def unreadable(_self: object) -> str:
        raise OSError

    monkeypatch.setattr("pathlib.Path.readlink", unreadable)
    assert child.pid not in _children()
    monkeypatch.undo()
    assert child.pid in _children()
    child.kill()
    await child.wait()


def test_cwd_none_never_leases_root(tmp_path: Path) -> None:
    """cwd=None resolves to a fresh scratch directory under the root."""
    settings = _settings(tmp_path)
    first = resolve_cwd(settings, None)
    second = resolve_cwd(settings, None)
    root = tmp_path.resolve()
    assert first != root != second
    assert first != second
    assert first.parent == root / SCRATCH_DIR
    assert not first.exists()  # created only when a turn is admitted
    with pytest.raises(HTTPException):
        resolve_cwd(settings, "/")


def test_two_cwd_none_turns_do_not_collide(tmp_path: Path) -> None:
    """Two default-cwd jobs hold distinct leases and both succeed."""
    with TestClient(create_app(_settings(tmp_path), FakeRunner(delay=0.1))) as client:
        ids = [
            client.post("/v1/jobs", headers=AUTH, json=BODY).json()["job_id"]
            for _ in range(2)
        ]
        views = [_wait(client, i) for i in ids]
        assert {v["status"] for v in views} == {"succeeded"}
        assert views[0]["workspace"] != views[1]["workspace"]


def _insert(
    db_path: Path, job_id: str, state: str, started: str | None, request: str
) -> None:
    with sqlite3.connect(db_path) as db:
        db.execute(
            """INSERT INTO jobs (job_id, caller, payload_hash, request_json, agent,
                                 workspace, status, created_at, started_at)
               VALUES (?, 'c', 'h', ?, 'claude', ?, ?, '2026-11-19T00:00:00.000+00:00',
                       ?)""",
            (job_id, request, str(db_path.parent), state, started),
        )


def test_restart_reschedules_unstarted_and_interrupts_started(tmp_path: Path) -> None:
    """Never-started queued jobs rerun; started ones stay interrupted."""
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, FakeRunner())):
        pass
    request = '{"agent":"claude","prompt":"again","sandbox":false}'
    ts = "2026-11-19T00:00:00.000+00:00"
    _insert(settings.jobs_db_path, "fresh", "queued", None, request)
    _insert(settings.jobs_db_path, "started_q", "queued", ts, request)
    _insert(settings.jobs_db_path, "running", "running", ts, request)
    _insert(settings.jobs_db_path, "bad", "queued", None, '{"agent":"claude"}')
    runner = FakeRunner()
    with TestClient(create_app(settings, runner)) as client:
        for _ in range(500):
            with sqlite3.connect(settings.jobs_db_path) as db:
                rows = dict(db.execute("SELECT job_id, status FROM jobs").fetchall())
            if rows["fresh"] == "succeeded":
                break
            time.sleep(0.01)
        assert client is not None
    assert rows["fresh"] == "succeeded"
    assert rows["started_q"] == "interrupted"
    assert rows["running"] == "interrupted"
    assert rows["bad"] == "failed"
    assert runner.stream_calls == 1


def test_new_settings_validate() -> None:
    """The new knobs must be positive."""
    with pytest.raises(ValueError, match="TURN_IDLE_SECONDS"):
        Settings(turn_idle_seconds=0)
    with pytest.raises(ValueError, match="WORKSPACE_LEASE_WAIT_SECONDS"):
        Settings(workspace_lease_wait_seconds=-1)
    assert Settings().turn_idle_seconds == 600.0


def test_scratch_is_created_on_admission_and_removed_on_close(tmp_path: Path) -> None:
    """Admission creates the scratch directory; closing removes it if empty."""
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, FakeRunner())) as client:
        anchors = client.app.state.anchors  # type: ignore[attr-defined]
        path = resolve_cwd(settings, None)
        admitted = anchors.admit(path)
        assert path.is_dir()
        assert (path.stat().st_mode & 0o777) == 0o700
        admitted.close()
        assert not (tmp_path / SCRATCH_DIR).exists()
        # Output left by the agent is never deleted.
        kept = anchors.admit(resolve_cwd(settings, None))
        (kept.path / "result.txt").write_text("x", encoding="utf-8")
        kept.close()
        assert (kept.path / "result.txt").exists()


def _hang_forever(**_kwargs: object) -> Any:  # ruff: ignore[any-type]
    async def hang() -> None:
        await asyncio.sleep(3600)

    return hang()


@pytest.mark.parametrize("agent", ["codex", "agy", "muse"])
def test_sync_idle_timeout_other_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    """Codex, agy and Muse synchronous turns also fail idle_timeout with 504."""
    settings = _settings(
        tmp_path,
        turn_idle_seconds=0.2,
        agy_enabled=True,
        muse_enabled=True,
    )

    async def healthy(*_args: object, **_kwargs: object) -> bool:
        return True

    for name in ("_codex_available", "_agy_available", "_muse_available"):
        monkeypatch.setattr(f"agsrv.main.{name}", healthy)
    monkeypatch.setattr("agsrv.main.codex.run_codex", _hang_forever)
    monkeypatch.setattr("agsrv.main.agy.run_agy", _hang_forever)
    monkeypatch.setattr("agsrv.main.muse.run_muse", _hang_forever)
    with TestClient(create_app(settings, FakeRunner())) as client:
        response = client.post(
            "/v1/query", headers=AUTH, json={"agent": agent, "prompt": "x"}
        )
        assert response.status_code == 504
        assert response.json()["detail"]["code"] == "idle_timeout"
        assert client.app.state.jobs.workspaces == set()  # type: ignore[attr-defined]


@pytest.mark.parametrize("agent", ["codex", "agy", "muse"])
def test_job_idle_timeout_other_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    """Codex, agy and Muse jobs fail idle_timeout and release the lease."""
    settings = _settings(
        tmp_path,
        turn_idle_seconds=0.2,
        agy_enabled=True,
        muse_enabled=True,
    )
    monkeypatch.setattr("agsrv.jobs.codex.run_codex", _hang_forever)
    monkeypatch.setattr("agsrv.jobs.agy.run_agy", _hang_forever)
    monkeypatch.setattr("agsrv.jobs.muse.run_muse", _hang_forever)
    with TestClient(create_app(settings, FakeRunner())) as client:
        job_id = client.post(
            "/v1/jobs", headers=AUTH, json={"agent": agent, "prompt": "x"}
        ).json()["job_id"]
        done = _wait(client, job_id)
        assert done["error"]["code"] == "idle_timeout"
        assert client.app.state.jobs.workspaces == set()  # type: ignore[attr-defined]


def test_sync_busy_workspace_for_other_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex, agy and Muse sync queries also fail fast with workspace_busy."""
    settings = _settings(
        tmp_path,
        workspace_lease_wait_seconds=0.1,
        agy_enabled=True,
        muse_enabled=True,
    )

    async def healthy(*_args: object, **_kwargs: object) -> bool:
        return True

    for name in ("_codex_available", "_agy_available", "_muse_available"):
        monkeypatch.setattr(f"agsrv.main.{name}", healthy)
    with TestClient(create_app(settings, FakeRunner())) as client:
        client.app.state.jobs.workspaces.add(tmp_path.resolve())  # type: ignore[attr-defined]
        for agent in ("codex", "agy", "muse"):
            response = client.post(
                "/v1/query",
                headers=AUTH,
                json={"agent": agent, "prompt": "x", "cwd": "."},
            )
            assert response.status_code == 409, agent
            assert response.json()["detail"]["code"] == "workspace_busy"
        client.app.state.jobs.workspaces.clear()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_muse_notifications_count_as_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Muse host notifications keep the idle guard alive."""
    result = SimpleNamespace(
        outcome=SimpleNamespace(kind="completed", params={"terminal": "completed"}),
        final_text="ok",
        turn_id="t",
    )
    client = MagicMock()
    client.durability = SimpleNamespace(kind="ephemeral")
    session = MagicMock()

    async def slow_run(*_args: object, **_kwargs: object) -> SimpleNamespace:
        for _ in range(4):
            await asyncio.sleep(0.15)
            client.on_notification.call_args.args[0]("event")
        return result

    session.run = slow_run
    client.start_session = AsyncMock(return_value=session)
    client.close = AsyncMock()
    monkeypatch.setattr(muse.MuseClient, "spawn", AsyncMock(return_value=client))
    async with idle_guard(0.4):
        response = await muse.run_muse(
            prompt="hi", cwd="/w", model=None, effort=None, binary=None
        )
    assert response["result"] == "ok"


def test_restart_without_event_loop_leaves_queued(tmp_path: Path) -> None:
    """Without a running loop nothing can be scheduled; the job stays queued."""
    settings = _settings(tmp_path)
    manager = create_app(settings, FakeRunner()).state.jobs
    manager.start()
    request = '{"agent":"claude","prompt":"again","sandbox":false}'
    _insert(settings.jobs_db_path, "later", "queued", None, request)
    manager._lock_file.close()
    manager.started = False
    manager.start()
    with sqlite3.connect(settings.jobs_db_path) as db:
        assert db.execute("SELECT status FROM jobs").fetchone()[0] == "queued"
    assert not manager.tasks
    manager._lock_file.close()


def test_scratch_creation_gives_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parent that keeps vanishing raises TmpdirError rather than looping."""
    real = os.mkdir

    def vanishing(path: str, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        if path == SCRATCH_DIR:
            return real(path, mode, dir_fd=dir_fd)
        raise FileNotFoundError

    monkeypatch.setattr("agsrv.tmpguard.os.mkdir", vanishing)
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(TmpdirError):
            _make_scratch(fd, "x")
    finally:
        os.close(fd)
