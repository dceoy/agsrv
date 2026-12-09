"""Read-only utility operations use a dedicated per-agent slot, not work slots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from claude_agent_sdk import ResultMessage
from fastapi import HTTPException
from fastapi.testclient import TestClient

from agsrv import agy, claude, codex, main, muse
from agsrv.config import Settings
from agsrv.main import UTILITY_CONCURRENCY, create_app
from tests.test_agy import USAGE_RAW
from tests.test_main import FakeRunner

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable
    from pathlib import Path

HEADERS = {"Authorization": "Bearer key"}
AGENTS = ("claude", "codex", "muse", "agy")
WORK = {
    "claude": "semaphore",
    "codex": "codex_semaphore",
    "muse": "muse_semaphore",
    "agy": "agy_semaphore",
}
SAMPLE = "Current session: 25% used · resets 3pm (UTC)"


def _app(tmp_path: Path) -> Any:  # ruff: ignore[any-type]
    message = ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=0,
        is_error=False,
        num_turns=0,
        session_id="s",
        result=SAMPLE,
        total_cost_usd=0.0,
    )
    settings = Settings(
        api_key="key",
        workspace_root=tmp_path,
        jobs_db_path=tmp_path / "jobs.db",
        muse_enabled=True,
        agy_enabled=True,
        allow_unsandboxed=True,
    )
    return create_app(settings, FakeRunner(messages=[message]))


@pytest.fixture
def backends(monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
    """Stub every backend's probe and read-only usage call.

    Returns:
        The usage readers keyed by agent.
    """
    for module in (claude, codex, muse, agy):
        monkeypatch.setattr(module, "probe", AsyncMock(return_value=True))
    codex_read = AsyncMock(return_value={"plan": "plus"})
    monkeypatch.setattr(codex, "read_rate_limits", codex_read)

    def muse_read(
        _binary: str | None, dispatched: Callable[[], None]
    ) -> dict[str, Any]:
        dispatched()
        return {"usage": {"tier": "pro"}}

    muse_mock = AsyncMock(side_effect=muse_read)
    monkeypatch.setattr(muse, "read_usage", muse_mock)
    agy_read = AsyncMock(return_value=USAGE_RAW)
    monkeypatch.setattr(agy, "read_usage", agy_read)
    return {"codex": codex_read, "muse": muse_mock, "agy": agy_read}


def test_one_utility_slot_per_agent(tmp_path: Path) -> None:
    """Each agent has its own bounded utility slot beside its work slots."""
    app = _app(tmp_path)
    slots = {getattr(app.state, f"{agent}_utility_semaphore") for agent in AGENTS}
    assert len(slots) == len(AGENTS)
    assert UTILITY_CONCURRENCY == 1
    for agent in AGENTS:
        utility = getattr(app.state, f"{agent}_utility_semaphore")
        assert utility is not getattr(app.state, WORK[agent])
        assert utility._value == UTILITY_CONCURRENCY


@pytest.mark.usefixtures("backends")
@pytest.mark.parametrize("agent", AGENTS)
def test_rate_limits_ignore_saturated_work_slots(tmp_path: Path, agent: str) -> None:
    """A quota read succeeds while every work slot is busy, and caches."""
    app = _app(tmp_path)
    url = f"/v1/agents/{agent}/rate-limits"
    with TestClient(app) as client:
        assert client.get("/v1/agents", headers=HEADERS).status_code == 200
        work: asyncio.Semaphore = getattr(app.state, WORK[agent])
        work._value = 0  # every work slot busy
        response = client.get(url, headers=HEADERS)
        assert response.status_code == 200
        assert client.get(url, headers=HEADERS).json() == response.json()
        utility: asyncio.Semaphore = getattr(app.state, f"{agent}_utility_semaphore")
        assert not utility.locked()


@pytest.mark.parametrize("agent", AGENTS)
def test_busy_utility_slot_serves_last_value_or_429(
    tmp_path: Path, backends: dict[str, AsyncMock], agent: str
) -> None:
    """A busy utility slot serves the stale value, and 429 only with none."""
    app = _app(tmp_path)
    url = f"/v1/agents/{agent}/rate-limits"
    with TestClient(app) as client:
        first = client.get(url, headers=HEADERS).json()
        setattr(app.state, f"{agent}_usage_expires", 0)
        getattr(app.state, f"{agent}_utility_semaphore")._value = 0
        assert client.get(url, headers=HEADERS).json() == first
        if agent in backends:
            backends[agent].assert_awaited_once()
        setattr(app.state, f"{agent}_usage", {})
        response = client.get(url, headers=HEADERS)
        assert response.status_code == 429


@pytest.mark.usefixtures("backends")
def test_listing_never_429_when_utility_or_work_slots_busy(tmp_path: Path) -> None:
    """Every listing entry serves its cached health while slots are busy."""
    app = _app(tmp_path)
    with TestClient(app) as client:
        listing = client.get("/v1/agents", headers=HEADERS).json()
        assert all(listing[agent]["healthy"] for agent in AGENTS)
        for agent in AGENTS:
            setattr(app.state, f"{agent}_probe_expires", 0)
            getattr(app.state, WORK[agent])._value = 0
        response = client.get("/v1/agents", headers=HEADERS)
        assert response.status_code == 200
        assert all(response.json()[agent]["healthy"] for agent in AGENTS)
        for agent in AGENTS:
            setattr(app.state, f"{agent}_probe_expires", 0)
            getattr(app.state, f"{agent}_utility_semaphore")._value = 0
        response = client.get("/v1/agents", headers=HEADERS)
        assert response.status_code == 200
        assert all(response.json()[agent]["healthy"] for agent in AGENTS)


@pytest.mark.usefixtures("backends")
def test_slash_command_query_is_a_work_turn(tmp_path: Path) -> None:
    """A query whose prompt is ``/usage`` gets no exemption from work slots."""
    app = _app(tmp_path)
    body = {"agent": "claude", "prompt": "/usage", "sandbox": False}
    with TestClient(app) as client:
        app.state.semaphore._value = 0
        response = client.post("/v1/query", headers=HEADERS, json=body)
        assert response.status_code == 429
        assert not app.state.claude_utility_semaphore.locked()


@pytest.mark.usefixtures("backends")
def test_codex_rate_limits_unavailable(tmp_path: Path) -> None:
    """Disabled or cached-unhealthy Codex answers 503 before any slot."""
    app = _app(tmp_path)
    url = "/v1/agents/codex/rate-limits"
    with TestClient(app) as client:
        app.state.codex_utility_semaphore._value = 0
        app.state.codex_probe_expires = float("inf")
        app.state.codex_healthy = False
        assert client.get(url, headers=HEADERS).status_code == 503
        app.state.codex_probe_expires = 0
        app.state.codex_utility_semaphore._value = 1
        codex.probe.return_value = False  # pyright: ignore[reportFunctionMemberAccess, reportAttributeAccessIssue]
        assert client.get(url, headers=HEADERS).status_code == 503


@pytest.mark.asyncio
async def test_muse_work_slot_busy_reports_cached_unhealthy(tmp_path: Path) -> None:
    """A busy Muse work slot reports a fresh negative probe as 503, not 429."""
    app = _app(tmp_path)
    app.state.muse_semaphore._value = 0
    app.state.muse_healthy = False
    app.state.muse_probe_expires = float("inf")
    with pytest.raises(HTTPException) as exc:
        async with main._muse_slot(app):  # pyright: ignore[reportPrivateUsage]
            pass  # pragma: no cover
    assert exc.value.status_code == 503
    app.state.muse_healthy = True
    with pytest.raises(HTTPException) as exc:
        async with main._muse_slot(app):  # pyright: ignore[reportPrivateUsage]
            pass  # pragma: no cover
    assert exc.value.status_code == 429
