"""Scheduling, replay and listing regressions for durable jobs."""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from agsrv import agy, codex, main, muse
from agsrv.main import create_app
from agsrv.schemas import AgyQueryRequest, CodexQueryRequest, MuseQueryRequest
from tests.test_jobs import AUTH, BODY, _settings, _wait  # pyright: ignore[reportPrivateUsage]
from tests.test_main import FakeRunner

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi import FastAPI


def _envelope(agent: str) -> dict[str, Any]:
    return {
        "agent": agent,
        "result": "done",
        "model": None,
        "is_error": False,
        "duration_ms": 0,
        "usage": None,
        "backend": {},
    }


async def _settle(app: FastAPI, job_id: str, wait: float = 2) -> dict[str, Any]:
    task = app.state.jobs.tasks.get(job_id)
    if task is not None:
        await asyncio.wait_for(task, wait)
    return app.state.jobs.get(job_id, AUTH["Authorization"])


def test_retry_recovers_job_after_workspace_removed(tmp_path: Path) -> None:
    """A retained key is answered before the (now missing) workspace is checked."""
    project = tmp_path / "project"
    project.mkdir()
    body = {**BODY, "cwd": "project"}
    headers = {**AUTH, "Idempotency-Key": "k"}
    with TestClient(create_app(_settings(tmp_path), FakeRunner())) as client:
        first = client.post("/v1/jobs", headers=headers, json=body)
        assert first.status_code == 202
        job_id = first.json()["job_id"]
        assert _wait(client, job_id)["status"] == "succeeded"
        shutil.rmtree(project)
        retry = client.post("/v1/jobs", headers=headers, json=body)
        assert retry.status_code == 202
        assert retry.json()["job_id"] == job_id
        assert retry.json()["status"] == "succeeded"
        conflict = client.post(
            "/v1/jobs", headers=headers, json={**body, "prompt": "changed"}
        )
        assert conflict.status_code == 409
        # New work is still fully admitted.
        fresh = client.post(
            "/v1/jobs", headers={**AUTH, "Idempotency-Key": "other"}, json=body
        )
        assert fresh.status_code == 400


def test_listing_never_decodes_result_bodies(tmp_path: Path) -> None:
    """Listing selects summary columns only, so stored results are never parsed."""
    with TestClient(create_app(_settings(tmp_path), FakeRunner())) as client:
        job_id = client.post("/v1/jobs", headers=AUTH, json=BODY).json()["job_id"]
        assert _wait(client, job_id)["status"] == "succeeded"
        with closing(sqlite3.connect(tmp_path / "jobs.db")) as db:
            db.execute(
                "UPDATE jobs SET result_json='not json' WHERE job_id=?", (job_id,)
            )
            db.commit()
        listing = client.get("/v1/jobs", headers=AUTH)
        assert listing.status_code == 200
        (job,) = listing.json()["jobs"]
        assert job["job_id"] == job_id
        assert job["status"] == "succeeded"
        assert job["result"] is None


@pytest.mark.asyncio
async def test_sync_codex_cold_probe_and_job_do_not_wait_on_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job never holds the workspace while it waits for the query's slot."""
    app = create_app(
        _settings(tmp_path, codex_max_concurrency=1, workspace_lease_wait_seconds=0.3)
    )
    probing, resume = asyncio.Event(), asyncio.Event()
    runs: list[str] = []

    async def cold_probe(_binary: str | None) -> bool:
        probing.set()
        await resume.wait()
        return True

    async def run_codex(**kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        runs.append(str(kwargs["prompt"]))
        await asyncio.sleep(0)
        return _envelope("codex")

    monkeypatch.setattr(codex, "probe", cold_probe)
    monkeypatch.setattr(codex, "run_codex", run_codex)
    app.state.anchors.open()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers=AUTH
    ) as http:
        query = asyncio.create_task(
            http.post(
                "/v1/query",
                json={"agent": "codex", "prompt": "query", "cwd": "."},
            )
        )
        await asyncio.wait_for(probing.wait(), 1)
        accepted = app.state.jobs.submit(
            CodexQueryRequest(agent="codex", prompt="job", cwd=".", timeout_seconds=1),
            AUTH["Authorization"],
            None,
        )
        await asyncio.sleep(0.05)
        assert not app.state.jobs.workspaces  # the job waits holding nothing
        assert (
            app.state.jobs.get(accepted["job_id"], AUTH["Authorization"])["status"]
            == "queued"
        )
        resume.set()
        response = await asyncio.wait_for(query, 2)
        job = await _settle(app, accepted["job_id"])
    assert response.status_code == 200
    assert job["status"] == "succeeded"
    assert runs == ["query", "job"]
    await app.state.jobs.stop()
    await app.state.anchors.aclose()
    assert not main._pump_tasks  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_busy_backend_does_not_starve_other_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Jobs waiting for one agent's slot stay queued and leave others runnable."""
    app = create_app(
        _settings(
            tmp_path,
            claude_max_concurrency=1,
            codex_max_concurrency=1,
            muse_max_concurrency=1,
            agy_max_concurrency=1,
            muse_enabled=True,
        )
    )
    release = asyncio.Event()
    muse_calls = 0

    async def run_codex(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        await release.wait()
        return _envelope("codex")

    async def run_muse(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        nonlocal muse_calls
        muse_calls += 1
        await asyncio.sleep(0)
        return _envelope("muse")

    monkeypatch.setattr(codex, "run_codex", run_codex)
    monkeypatch.setattr(muse, "run_muse", run_muse)
    app.state.anchors.open()
    jobs = app.state.jobs
    auth = AUTH["Authorization"]
    codex_ids = [
        jobs.submit(CodexQueryRequest(agent="codex", prompt=f"c{index}"), auth, None)[
            "job_id"
        ]
        for index in range(4)
    ]
    for _ in range(200):
        if jobs.get(codex_ids[0], auth)["status"] == "running":
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    statuses = [jobs.get(job_id, auth)["status"] for job_id in codex_ids]
    assert statuses == ["running", "queued", "queued", "queued"]
    # The Codex work stays blocked while the Muse job must finish on its own.
    muse_id = jobs.submit(
        MuseQueryRequest(agent="muse", prompt="m", sandbox=False, timeout_seconds=5),
        auth,
        None,
    )["job_id"]
    muse_job = await _settle(app, muse_id, wait=10)
    assert muse_job["status"] == "succeeded", muse_job["error"]
    assert not release.is_set()
    assert muse_calls == 1
    release.set()
    for job_id in codex_ids:
        assert (await _settle(app, job_id))["status"] == "succeeded"
    await jobs.stop()
    await app.state.anchors.aclose()


@pytest.mark.asyncio
async def test_concurrent_submission_replays_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key claimed between the early lookup and the insert still replays."""
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    jobs = app.state.jobs
    auth = AUTH["Authorization"]
    body = CodexQueryRequest(agent="codex", prompt="x", cwd=".")
    lookup = jobs._replay  # pyright: ignore[reportPrivateUsage]
    calls = 0

    def racing_lookup(*args: Any) -> dict[str, Any] | None:  # ruff: ignore[any-type]
        nonlocal calls
        calls += 1
        return None if calls == 1 else lookup(*args)

    first = jobs.submit(body, auth, "k")
    monkeypatch.setattr(jobs, "_replay", racing_lookup)
    second = jobs.submit(body, auth, "k")
    assert second["job_id"] == first["job_id"]
    assert calls == 2
    await jobs.stop()
    await app.state.anchors.aclose()
    assert app.state.anchors._live == 0  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_agy_job_slot_follows_claimed_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slot claimed by an outliving child is returned by its owner, not the job."""
    app = create_app(_settings(tmp_path, agy_enabled=True, agy_max_concurrency=1))
    semaphore: asyncio.Semaphore = app.state.agy_semaphore
    claimed: list[Any] = []

    async def run_agy(**kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type, unused-async]
        lease = kwargs["lease"]
        lease.claimed = True
        claimed.append(lease)
        return _envelope("agy")

    monkeypatch.setattr(agy, "run_agy", run_agy)
    app.state.anchors.open()
    job_id = app.state.jobs.submit(
        AgyQueryRequest(agent="agy", prompt="x", sandbox=False),
        AUTH["Authorization"],
        None,
    )["job_id"]
    assert (await _settle(app, job_id))["status"] == "succeeded"
    assert semaphore.locked()  # still owned by the child's reaper
    claimed[0].release()
    assert not semaphore.locked()
    assert not app.state.jobs.workspaces
    await app.state.jobs.stop()
    await app.state.anchors.aclose()


@pytest.mark.asyncio
async def test_query_and_job_never_share_a_workspace(tmp_path: Path) -> None:
    """A query's free check and claim happen in one step a job cannot split."""
    app = create_app(_settings(tmp_path, codex_max_concurrency=1))
    jobs = app.state.jobs
    semaphore: asyncio.Semaphore = app.state.codex_semaphore
    await semaphore.acquire()
    body = CodexQueryRequest(agent="codex", prompt="x", cwd=".")
    job = asyncio.create_task(jobs._acquire_turn(body, tmp_path, "job"))  # pyright: ignore[reportPrivateUsage]
    await asyncio.sleep(0)
    # The job gets its slot while the query wakes up to claim the workspace.
    asyncio.get_running_loop().call_soon(semaphore.release)
    async with jobs.workspace(tmp_path, wait=5):
        await asyncio.sleep(0.01)
        assert not job.done()
    lease = await asyncio.wait_for(job, 1)
    lease.release()
    await jobs._release_workspace(tmp_path)  # pyright: ignore[reportPrivateUsage]
    assert not jobs.workspaces
