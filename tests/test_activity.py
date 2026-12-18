"""Tests for GET /v1/activity and agsrv.activity.Registry."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import AsyncExitStack, suppress
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agsrv import agy, cli, client, codex, muse
from agsrv.activity import Activity, Registry
from agsrv.main import create_app
from agsrv.schemas import QueryRequest
from tests.test_jobs import _settings  # pyright: ignore[reportPrivateUsage]
from tests.test_main import BlockingRunner, FakeRunner

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fastapi import FastAPI

PROMPT_SENTINEL = "PROMPT_SENTINEL-PROMPT-DO-NOT-LEAK-12345"
AUTH = {"Authorization": "Bearer secret"}


def _resolved(path: Path) -> Path:
    """Resolve a test path outside async test bodies."""
    return path.resolve()


def _envelope(agent: str) -> dict[str, Any]:
    """Build a minimal successful agent envelope."""
    return {
        "agent": agent,
        "result": "done",
        "model": None,
        "is_error": False,
        "duration_ms": 1,
        "usage": None,
        "backend": {},
    }


def _healthy(app: FastAPI, agent: str) -> None:
    """Mark an agent probe cached-healthy so queries skip the handshake."""
    setattr(app.state, f"{agent}_probe_expires", time.monotonic() + 60)
    setattr(app.state, f"{agent}_healthy", True)


async def _poll_activity(
    http: httpx.AsyncClient,
    predicate: Callable[[list[Any]], object],
    wait_seconds: float = 3.0,
) -> dict[str, Any]:
    """Poll GET /v1/activity until ``predicate(entries)`` holds."""
    deadline = time.monotonic() + wait_seconds
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = await http.get("/v1/activity")
        assert response.status_code == 200
        last = response.json()
        if predicate(last["activities"]):
            return last
        await asyncio.sleep(0.01)
    pytest.fail(f"activity predicate not met; last={last!r}")


async def _poll_detached_capacity(
    http: httpx.AsyncClient, agent: str, in_use: int, wait_seconds: float = 3.0
) -> dict[str, Any]:
    """Poll until no activity is visible and ``agent`` capacity is ``in_use``."""
    deadline = time.monotonic() + wait_seconds
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = await http.get("/v1/activity")
        assert response.status_code == 200
        last = response.json()
        if last["activities"] == [] and last["capacity"][agent]["in_use"] == in_use:
            return last
        await asyncio.sleep(0.01)
    pytest.fail(f"detached capacity not {in_use} for {agent}; last={last!r}")


def _async_client(app: FastAPI) -> httpx.AsyncClient:
    """Build an async client bound to ``app`` with auth."""
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers=AUTH,
    )


def test_registry_unit(tmp_path: Path) -> None:
    """Registry tracks, sorts deterministically, and unregisters on exit."""
    registry = Registry()
    with registry.track("sync_query", "claude", model=None, workspace=None) as activity:
        assert activity.activity_id.startswith("q_")
        assert activity.workspace is None
        assert activity.state == "waiting"
        assert activity.waiting_for == "slot"
        activity.wait("probe")
        assert activity.public()["waiting_for"] == "probe"
        activity.run()
        public = activity.public()
        assert public["state"] == "running"
        assert public["waiting_for"] is None
        assert public["job_id"] is None
        assert str(public["started_at"]).endswith("Z")
        assert [a.activity_id for a in registry.snapshot()] == [activity.activity_id]
    assert registry.snapshot() == []
    with registry.track(
        "job", "codex", model="m1", workspace=tmp_path, job_id="j1"
    ) as job_activity:
        assert job_activity.activity_id.startswith("job_")
        assert job_activity.public()["workspace"] == str(tmp_path)
        assert job_activity.public()["job_id"] == "j1"
        # Crafted out-of-order entries pin the deterministic ordering.
        base = datetime.now(UTC)
        registry._items["q_b"] = Activity(  # pyright: ignore[reportPrivateUsage]
            activity_id="q_b",
            kind="sync_query",
            agent="agy",
            model=None,
            workspace=None,
            job_id=None,
            started_at=base + timedelta(seconds=2),
        )
        registry._items["q_a"] = Activity(  # pyright: ignore[reportPrivateUsage]
            activity_id="q_a",
            kind="sync_query",
            agent="muse",
            model=None,
            workspace=None,
            job_id=None,
            started_at=base + timedelta(seconds=1),
        )
        assert [a.activity_id for a in registry.snapshot()] == [
            job_activity.activity_id,
            "q_a",
            "q_b",
        ]
        registry._items.pop("q_a")  # pyright: ignore[reportPrivateUsage]
        registry._items.pop("q_b")  # pyright: ignore[reportPrivateUsage]
    assert registry.snapshot() == []


def test_activity_empty_auth_and_openapi(tmp_path: Path) -> None:
    """Empty snapshot has the contract shape; auth is required."""
    with TestClient(create_app(_settings(tmp_path), FakeRunner())) as http:
        assert http.get("/v1/activity").status_code == 401
        assert (
            http.get(
                "/v1/activity", headers={"Authorization": "Bearer [REDACTED]"}
            ).status_code
            == 401
        )
        response = http.get("/v1/activity", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert body["generated_at"].endswith("Z")
        assert body["activities"] == []  # the activity call itself is excluded
        assert body["counts"] == {"sync_query": 0, "job": 0, "total": 0}
        assert set(body["capacity"]) == {"claude", "codex", "muse", "agy"}
        for entry in body["capacity"].values():
            assert set(entry) == {"limit", "in_use"}
            assert entry["in_use"] == 0
            assert entry["limit"] >= 1
        schema = http.get("/openapi.json", headers=AUTH).json()
        ref = schema["paths"]["/v1/activity"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["$ref"]
        assert ref == "#/components/schemas/ActivityResponse"
        assert "ActivityResponse" in schema["components"]["schemas"]


@pytest.mark.asyncio
async def test_claude_running_then_success_no_leak(tmp_path: Path) -> None:
    """A blocked Claude query is visible running, then disappears."""
    runner = BlockingRunner()
    app = create_app(_settings(tmp_path), runner)
    app.state.anchors.open()
    async with _async_client(app) as http:
        task = asyncio.create_task(
            http.post(
                "/v1/query",
                json={"agent": "claude", "prompt": PROMPT_SENTINEL, "sandbox": False},
            )
        )
        await asyncio.wait_for(runner.started.wait(), 3)
        entries = (await _poll_activity(http, lambda items: len(items) == 1))[
            "activities"
        ]
        (entry,) = entries
        assert set(entry) == {
            "activity_id",
            "kind",
            "agent",
            "model",
            "workspace",
            "state",
            "waiting_for",
            "job_id",
            "started_at",
        }
        assert entry["kind"] == "sync_query"
        assert entry["agent"] == "claude"
        assert entry["model"] is None
        assert entry["state"] == "running"
        assert entry["waiting_for"] is None
        assert entry["job_id"] is None
        assert entry["started_at"].endswith("Z")
        response = await http.get("/v1/activity")
        assert PROMPT_SENTINEL not in response.text
        assert "Bearer" not in response.text
        assert response.json()["capacity"]["claude"]["in_use"] == 1
        assert response.json()["counts"] == {
            "sync_query": 1,
            "job": 0,
            "total": 1,
        }
        runner.release.set()
        assert (await asyncio.wait_for(task, 3)).status_code == 200
        body = (await http.get("/v1/activity")).json()
        assert body["activities"] == []
        assert body["capacity"]["claude"]["in_use"] == 0


def test_claude_failure_disappears(tmp_path: Path) -> None:
    """A failed Claude query is unregistered after the error response."""
    with TestClient(create_app(_settings(tmp_path), FakeRunner(fail_after=0))) as http:
        response = http.post(
            "/v1/query",
            json={"agent": "claude", "prompt": PROMPT_SENTINEL, "sandbox": False},
            headers=AUTH,
        )
        assert response.status_code == 502
        body = http.get("/v1/activity", headers=AUTH).json()
        assert body["activities"] == []
        assert PROMPT_SENTINEL not in json.dumps(body)


@pytest.mark.asyncio
async def test_claude_disconnect_disappears(tmp_path: Path) -> None:
    """Cancelling a blocked Claude query unregisters it."""
    runner = BlockingRunner()
    app = create_app(_settings(tmp_path), runner)
    app.state.anchors.open()
    async with _async_client(app) as http:
        task = asyncio.create_task(
            http.post(
                "/v1/query",
                json={"agent": "claude", "prompt": PROMPT_SENTINEL, "sandbox": False},
            )
        )
        await asyncio.wait_for(runner.started.wait(), 3)
        await _poll_activity(http, lambda items: len(items) == 1)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        body = await _poll_activity(http, lambda items: items == [])
        assert body["counts"]["total"] == 0


@pytest.mark.asyncio
async def test_claude_probe_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Claude query blocked in the availability probe reports probe."""
    probing, release = asyncio.Event(), asyncio.Event()

    async def probe(_runner: Any, _settings: Any) -> bool:  # ruff: ignore[any-type]
        probing.set()
        await release.wait()
        return True

    monkeypatch.setattr("agsrv.claude.probe", probe)
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    async with _async_client(app) as http:
        task = asyncio.create_task(
            http.post(
                "/v1/query",
                json={"agent": "claude", "prompt": "x", "sandbox": False},
            )
        )
        await asyncio.wait_for(probing.wait(), 3)
        body = await _poll_activity(
            http,
            lambda items: (
                items
                and items[0]["state"] == "waiting"
                and items[0]["waiting_for"] == "probe"
            ),
        )
        assert body["activities"][0]["agent"] == "claude"
        release.set()
        assert (await asyncio.wait_for(task, 3)).status_code == 200
        assert (await http.get("/v1/activity")).json()["activities"] == []


@pytest.mark.asyncio
async def test_claude_workspace_waiting(tmp_path: Path) -> None:
    """A Claude query blocked on the workspace lease reports workspace."""
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    _healthy(app, "claude")
    root = _resolved(tmp_path)
    stack = AsyncExitStack()
    await stack.enter_async_context(app.state.jobs.workspace(root, wait=5))
    try:
        async with _async_client(app) as http:
            task = asyncio.create_task(
                http.post(
                    "/v1/query",
                    json={
                        "agent": "claude",
                        "prompt": "x",
                        "sandbox": False,
                        "cwd": ".",
                    },
                )
            )
            body = await _poll_activity(
                http,
                lambda items: items and items[0]["waiting_for"] == "workspace",
            )
            assert body["activities"][0]["state"] == "waiting"
            assert body["activities"][0]["workspace"] == str(root)
            await stack.aclose()
            assert (await asyncio.wait_for(task, 3)).status_code == 200
    finally:
        with suppress(Exception):
            await stack.aclose()


@pytest.mark.asyncio
async def test_codex_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A blocked Codex query is visible running with its requested model."""
    started, release = asyncio.Event(), asyncio.Event()

    async def run_codex(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        started.set()
        await release.wait()
        return _envelope("codex")

    monkeypatch.setattr(codex, "run_codex", run_codex)
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    _healthy(app, "codex")
    async with _async_client(app) as http:
        task = asyncio.create_task(
            http.post(
                "/v1/query",
                json={
                    "agent": "codex",
                    "prompt": PROMPT_SENTINEL,
                    "model": "gpt-x",
                    "cwd": ".",
                },
            )
        )
        await asyncio.wait_for(started.wait(), 3)
        body = await _poll_activity(http, lambda items: len(items) == 1)
        (entry,) = body["activities"]
        assert entry["agent"] == "codex"
        assert entry["model"] == "gpt-x"
        assert entry["state"] == "running"
        assert body["capacity"]["codex"]["in_use"] == 1
        assert PROMPT_SENTINEL not in json.dumps(body)
        release.set()
        assert (await asyncio.wait_for(task, 3)).status_code == 200
        assert (await http.get("/v1/activity")).json()["activities"] == []


@pytest.mark.asyncio
async def test_codex_probe_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Codex query blocked in the cold probe reports probe."""
    probing, release = asyncio.Event(), asyncio.Event()

    async def probe(_binary: str | None) -> bool:
        probing.set()
        await release.wait()
        return True

    async def run_codex(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        await asyncio.sleep(0)
        return _envelope("codex")

    monkeypatch.setattr(codex, "probe", probe)
    monkeypatch.setattr(codex, "run_codex", run_codex)
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    async with _async_client(app) as http:
        task = asyncio.create_task(
            http.post(
                "/v1/query",
                json={"agent": "codex", "prompt": "x", "cwd": "."},
            )
        )
        await asyncio.wait_for(probing.wait(), 3)
        body = await _poll_activity(
            http,
            lambda items: items and items[0]["waiting_for"] == "probe",
        )
        assert body["activities"][0]["agent"] == "codex"
        release.set()
        assert (await asyncio.wait_for(task, 3)).status_code == 200


@pytest.mark.asyncio
async def test_codex_workspace_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Codex query blocked on the workspace lease reports workspace."""

    async def run_codex(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        await asyncio.sleep(0)
        return _envelope("codex")

    monkeypatch.setattr(codex, "run_codex", run_codex)
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    _healthy(app, "codex")
    root = _resolved(tmp_path)
    stack = AsyncExitStack()
    await stack.enter_async_context(app.state.jobs.workspace(root, wait=5))
    try:
        async with _async_client(app) as http:
            task = asyncio.create_task(
                http.post(
                    "/v1/query",
                    json={"agent": "codex", "prompt": "x", "cwd": "."},
                )
            )
            await _poll_activity(
                http,
                lambda items: items and items[0]["waiting_for"] == "workspace",
            )
            await stack.aclose()
            assert (await asyncio.wait_for(task, 3)).status_code == 200
            assert (await http.get("/v1/activity")).json()["activities"] == []
    finally:
        with suppress(Exception):
            await stack.aclose()


@pytest.mark.asyncio
async def test_agy_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A blocked agy query is visible running and unregisters after."""
    started, release = asyncio.Event(), asyncio.Event()

    async def probe(_binary: str, _lease: Any = None) -> bool:  # ruff: ignore[any-type]
        await asyncio.sleep(0)
        return True

    async def run_agy(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        started.set()
        await release.wait()
        return _envelope("agy")

    monkeypatch.setattr(agy, "probe", probe)
    monkeypatch.setattr(agy, "run_agy", run_agy)
    app = create_app(_settings(tmp_path, agy_enabled=True), FakeRunner())
    app.state.anchors.open()
    async with _async_client(app) as http:
        task = asyncio.create_task(
            http.post(
                "/v1/query",
                json={"agent": "agy", "prompt": PROMPT_SENTINEL, "model": "agy-m"},
            )
        )
        await asyncio.wait_for(started.wait(), 3)
        body = await _poll_activity(http, lambda items: len(items) == 1)
        (entry,) = body["activities"]
        assert entry["agent"] == "agy"
        assert entry["model"] == "agy-m"
        assert entry["state"] == "running"
        assert body["capacity"]["agy"]["in_use"] == 1
        release.set()
        assert (await asyncio.wait_for(task, 3)).status_code == 200
        assert (await http.get("/v1/activity")).json()["activities"] == []


@pytest.mark.asyncio
async def test_muse_workspace_then_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Muse query reports workspace while leased, then running."""
    started, release = asyncio.Event(), asyncio.Event()

    async def run_muse(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        started.set()
        await release.wait()
        return _envelope("muse")

    monkeypatch.setattr(muse, "run_muse", run_muse)
    app = create_app(
        _settings(tmp_path, muse_enabled=True, muse_bin="muse"), FakeRunner()
    )
    app.state.anchors.open()
    _healthy(app, "muse")
    root = _resolved(tmp_path)
    stack = AsyncExitStack()
    await stack.enter_async_context(app.state.jobs.workspace(root, wait=5))
    try:
        async with _async_client(app) as http:
            task = asyncio.create_task(
                http.post(
                    "/v1/query",
                    json={"agent": "muse", "prompt": PROMPT_SENTINEL, "cwd": "."},
                )
            )
            body = await _poll_activity(
                http,
                lambda items: items and items[0]["waiting_for"] == "workspace",
            )
            assert body["activities"][0]["agent"] == "muse"
            assert body["activities"][0]["state"] == "waiting"
            await stack.aclose()
            await asyncio.wait_for(started.wait(), 3)
            body = await _poll_activity(http, lambda items: len(items) == 1)
            assert body["activities"][0]["state"] == "running"
            assert body["capacity"]["muse"]["in_use"] == 1
            release.set()
            assert (await asyncio.wait_for(task, 3)).status_code == 200
            assert (await http.get("/v1/activity")).json()["activities"] == []
    finally:
        with suppress(Exception):
            await stack.aclose()


def _cleanup_blocked_runner(
    agent: str,
    started: asyncio.Event,
    closing: asyncio.Event,
    release: asyncio.Event,
) -> Callable[..., Any]:
    """Build a fake runner that pauses in cancellation cleanup until released."""

    async def run(**_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closing.set()
            await release.wait()
        return _envelope(agent)

    return run


async def _exercise_detached_disconnect(
    agent: str,
    app: FastAPI,
    payload: dict[str, Any],
    started: asyncio.Event,
    closing: asyncio.Event,
    release: asyncio.Event,
) -> None:
    """Cancel a query; activity vanishes while detached cleanup holds the slot."""
    async with _async_client(app) as http:
        task = asyncio.create_task(http.post("/v1/query", json=payload))
        await asyncio.wait_for(started.wait(), 3)
        body = await _poll_activity(http, lambda items: len(items) == 1)
        assert body["activities"][0]["agent"] == agent
        assert body["activities"][0]["state"] == "running"
        assert body["capacity"][agent]["in_use"] == 1
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        await asyncio.wait_for(closing.wait(), 3)
        body = await _poll_detached_capacity(http, agent, 1)
        assert body["counts"] == {"sync_query": 0, "job": 0, "total": 0}
        release.set()
        body = await _poll_detached_capacity(http, agent, 0)
        assert body["activities"] == []


@pytest.mark.asyncio
async def test_codex_detached_cleanup_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex disconnect hides activity but keeps capacity until cleanup ends."""
    started, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(
        codex, "run_codex", _cleanup_blocked_runner("codex", started, closing, release)
    )
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    _healthy(app, "codex")
    await _exercise_detached_disconnect(
        "codex",
        app,
        {"agent": "codex", "prompt": "x", "cwd": "."},
        started,
        closing,
        release,
    )


@pytest.mark.asyncio
async def test_agy_detached_cleanup_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agy disconnect hides activity but keeps capacity until cleanup ends."""
    started, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def probe(_binary: str, _lease: Any = None) -> bool:  # ruff: ignore[any-type]
        await asyncio.sleep(0)
        return True

    monkeypatch.setattr(agy, "probe", probe)
    monkeypatch.setattr(
        agy, "run_agy", _cleanup_blocked_runner("agy", started, closing, release)
    )
    app = create_app(_settings(tmp_path, agy_enabled=True), FakeRunner())
    app.state.anchors.open()
    await _exercise_detached_disconnect(
        "agy",
        app,
        {"agent": "agy", "prompt": "x"},
        started,
        closing,
        release,
    )


@pytest.mark.asyncio
async def test_muse_detached_cleanup_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Muse disconnect hides activity but keeps capacity until cleanup ends."""
    started, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(
        muse, "run_muse", _cleanup_blocked_runner("muse", started, closing, release)
    )
    app = create_app(
        _settings(tmp_path, muse_enabled=True, muse_bin="muse"), FakeRunner()
    )
    app.state.anchors.open()
    _healthy(app, "muse")
    await _exercise_detached_disconnect(
        "muse",
        app,
        {"agent": "muse", "prompt": "x", "cwd": "."},
        started,
        closing,
        release,
    )


async def _settle_job(app: FastAPI, job_id: str) -> dict[str, Any]:
    """Wait until a submitted job reaches a terminal state."""
    deadline = time.monotonic() + 5
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = app.state.jobs.get(job_id, AUTH["Authorization"])
        if last["status"] in {"succeeded", "failed", "cancelled", "interrupted"}:
            return last
        await asyncio.sleep(0.01)
    pytest.fail(f"job did not settle; last={last!r}")


@pytest.mark.asyncio
async def test_job_running_no_double_count(tmp_path: Path) -> None:
    """A running job appears once as kind=job with its job_id."""
    runner = BlockingRunner()
    app = create_app(_settings(tmp_path), runner)
    app.state.anchors.open()
    async with _async_client(app) as http:
        accepted = app.state.jobs.submit(
            QueryRequest(
                agent="claude", prompt=PROMPT_SENTINEL, sandbox=False, cwd="."
            ),
            AUTH["Authorization"],
            None,
        )
        job_id = accepted["job_id"]
        await asyncio.wait_for(runner.started.wait(), 3)
        body = await _poll_activity(http, lambda items: len(items) == 1)
        (entry,) = body["activities"]
        assert entry["kind"] == "job"
        assert entry["job_id"] == job_id
        assert entry["agent"] == "claude"
        assert entry["state"] == "running"
        assert body["counts"] == {"sync_query": 0, "job": 1, "total": 1}
        assert body["capacity"]["claude"]["in_use"] == 1
        assert PROMPT_SENTINEL not in json.dumps(body)
        runner.release.set()
        settled = await _settle_job(app, job_id)
        assert settled["status"] == "succeeded"
        assert (await http.get("/v1/activity")).json()["activities"] == []


@pytest.mark.asyncio
async def test_job_claude_probe_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Claude job blocked in the probe reports waiting/probe, then running."""
    probing, release_probe = asyncio.Event(), asyncio.Event()

    async def probe(_runner: Any, _settings: Any) -> bool:  # ruff: ignore[any-type]
        probing.set()
        await release_probe.wait()
        return True

    monkeypatch.setattr("agsrv.claude.probe", probe)
    runner = BlockingRunner()
    app = create_app(_settings(tmp_path), runner)
    app.state.anchors.open()
    async with _async_client(app) as http:
        accepted = app.state.jobs.submit(
            QueryRequest(agent="claude", prompt="x", sandbox=False, cwd="."),
            AUTH["Authorization"],
            None,
        )
        job_id = accepted["job_id"]
        await asyncio.wait_for(probing.wait(), 3)
        body = await _poll_activity(
            http,
            lambda items: (
                items
                and items[0]["job_id"] == job_id
                and items[0]["waiting_for"] == "probe"
            ),
        )
        (entry,) = body["activities"]
        assert entry["kind"] == "job"
        assert entry["agent"] == "claude"
        assert entry["state"] == "waiting"
        assert body["capacity"]["claude"]["in_use"] == 1
        assert app.state.jobs.get(job_id, AUTH["Authorization"])["status"] == "running"
        activity_id = entry["activity_id"]
        release_probe.set()
        await asyncio.wait_for(runner.started.wait(), 3)
        body = await _poll_activity(
            http,
            lambda items: items and items[0]["state"] == "running",
        )
        assert body["activities"][0]["activity_id"] == activity_id
        assert body["activities"][0]["waiting_for"] is None
        assert body["capacity"]["claude"]["in_use"] == 1
        runner.release.set()
        settled = await _settle_job(app, job_id)
        assert settled["status"] == "succeeded"
        assert (await http.get("/v1/activity")).json()["activities"] == []


@pytest.mark.asyncio
async def test_job_slot_waiting(tmp_path: Path) -> None:
    """A job waiting for a busy agent slot reports waiting/slot."""
    app = create_app(_settings(tmp_path, claude_max_concurrency=1), FakeRunner())
    app.state.anchors.open()
    await app.state.semaphore.acquire()
    try:
        async with _async_client(app) as http:
            accepted = app.state.jobs.submit(
                QueryRequest(agent="claude", prompt="x", sandbox=False, cwd="."),
                AUTH["Authorization"],
                None,
            )
            body = await _poll_activity(
                http,
                lambda items: (
                    items
                    and items[0]["waiting_for"] == "slot"
                    and items[0]["kind"] == "job"
                ),
            )
            assert body["activities"][0]["state"] == "waiting"
            assert body["activities"][0]["job_id"] == accepted["job_id"]
            app.state.semaphore.release()
            settled = await _settle_job(app, accepted["job_id"])
            assert settled["status"] == "succeeded"
            assert (await http.get("/v1/activity")).json()["activities"] == []
    finally:
        if app.state.semaphore.locked():
            app.state.semaphore.release()


@pytest.mark.asyncio
async def test_job_workspace_waiting(tmp_path: Path) -> None:
    """A job waiting for the workspace lease reports waiting/workspace."""
    app = create_app(_settings(tmp_path), FakeRunner())
    app.state.anchors.open()
    root = _resolved(tmp_path)
    stack = AsyncExitStack()
    await stack.enter_async_context(app.state.jobs.workspace(root, wait=5))
    try:
        async with _async_client(app) as http:
            accepted = app.state.jobs.submit(
                QueryRequest(agent="claude", prompt="x", sandbox=False, cwd="."),
                AUTH["Authorization"],
                None,
            )
            body = await _poll_activity(
                http,
                lambda items: (
                    items
                    and items[0]["waiting_for"] == "workspace"
                    and items[0]["kind"] == "job"
                ),
            )
            assert body["activities"][0]["job_id"] == accepted["job_id"]
            assert (
                app.state.jobs.get(accepted["job_id"], AUTH["Authorization"])["status"]
                == "queued"
            )
            await stack.aclose()
            settled = await _settle_job(app, accepted["job_id"])
            assert settled["status"] == "succeeded"
    finally:
        with suppress(Exception):
            await stack.aclose()


def test_cli_activity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``agsrv client activity`` fetches GET /v1/activity with auth."""
    calls: list[tuple[str, str, str | None]] = []

    def fake_request_json(
        _base_url: str,
        method: str,
        path: str,
        *,
        api_key: str | None = None,
        body: dict[str, object] | None = None,  # ruff: ignore[unused-function-parameter]
        extra_headers: dict[str, str] | None = None,  # ruff: ignore[unused-function-parameter]
        timeout: float = 60.0,  # ruff: ignore[unused-function-parameter]
    ) -> client.HttpResponse:
        """Record the request and return a canned activity payload."""
        calls.append((method, path, api_key))
        payload: dict[str, Any] = {
            "generated_at": "2026-01-01T00:00:00Z",
            "activities": [],
            "counts": {"sync_query": 0, "job": 0, "total": 0},
            "capacity": {},
        }
        return client.HttpResponse(status=200, body=json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(client, "request_json", fake_request_json)
    code = cli.main([
        "client",
        "--base-url",
        "http://srv.test",
        "--api-key",
        "test-key",
        "activity",
    ])
    assert code == 0
    assert calls == [("GET", "/v1/activity", "test-key")]
    assert "HTTP 200" in capsys.readouterr().out
