"""Tests for Claude subscription quota reporting."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from claude_agent_sdk import ResultMessage
from fastapi import Request
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from agsrv import main
from agsrv.config import Settings
from agsrv.main import create_app
from agsrv.usage import parse_usage
from tests.test_main import CleanupRunner, FakeRunner

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


NOW = datetime(2026, 11, 20, 18, 0, tzinfo=UTC)
SAMPLE = (
    "You are currently using your subscription to power your Claude Code usage\n\n"
    "Current session: 25% used · resets Nov 21, 4:10am (Asia/Tokyo)\n"
    "Current week (all models): 63% used · resets Nov 22, 7:59pm (Asia/Tokyo)"
)


def test_parse_sample() -> None:
    """Parse the observed subscription output."""
    result = parse_usage(SAMPLE, NOW)
    assert result == {
        "available": True,
        "five_hour": {"used_percent": 25, "resets_at": "2026-11-21T04:10:00+09:00"},
        "seven_day": {"used_percent": 63, "resets_at": "2026-11-22T19:59:00+09:00"},
        "seven_day_opus": None,
        "seven_day_sonnet": None,
        "raw": SAMPLE,
        "fetched_at": "2026-11-20T18:00:00+00:00",
    }


def test_parse_minute_less_resets() -> None:
    """Parse resets exactly on the hour, which Claude prints without minutes."""
    now = datetime(2026, 12, 13, 11, 25, tzinfo=UTC)
    result = parse_usage(
        "Current session: 61% used · resets Dec 13, 11pm (Asia/Tokyo)\n"
        "Current week (all models): 2% used · resets Dec 20, 8pm (Asia/Tokyo)\n"
        "Current week (Opus): 4% used · resets Dec 14, 12am (Asia/Tokyo)\n"
        "Current week (Sonnet): 5% used · resets Dec 15, 12pm (Asia/Tokyo)",
        now,
    )
    assert result["five_hour"] == {
        "used_percent": 61,
        "resets_at": "2026-12-13T23:00:00+09:00",
    }
    assert result["seven_day"] == {
        "used_percent": 2,
        "resets_at": "2026-12-20T20:00:00+09:00",
    }
    assert result["seven_day_opus"]["resets_at"] == "2026-12-14T00:00:00+09:00"
    assert result["seven_day_sonnet"]["resets_at"] == "2026-12-15T12:00:00+09:00"
    # The minute form still parses.
    minute_form = parse_usage(
        "Current session: 61% used · resets Dec 13, 11:39pm (Asia/Tokyo)", now
    )
    assert minute_form["five_hour"]["resets_at"] == "2026-12-13T23:39:00+09:00"


def test_parse_variants() -> None:
    """Handle model windows, unknown zones, absent zones and bad times."""
    result = parse_usage(
        "Current week (Opus): 4% used · resets Dec 1, 1:00pm (Bad/Zone)\n"
        "Current week (Sonnet): 5% used · resets Dec 2, 2:00am\n"
        "Current session: 7% used · resets nonsense\n"
        "Current week (Other): 9% used · resets Dec 1, 1:00pm (UTC)",
        NOW,
    )
    assert result["seven_day_opus"]["resets_at"] == "2026-12-01T13:00:00+00:00"
    assert result["seven_day_sonnet"]["used_percent"] == 5
    assert result["five_hour"] == {"used_percent": 7, "resets_at": None}
    assert result["seven_day"] is None
    assert parse_usage("Current session: unknown\nother", NOW)["available"] is False
    assert (
        parse_usage("Current session: 9% used · resets Jan 1, 1:00am (UTC)", NOW)[
            "five_hour"
        ]["resets_at"]
        == "2027-01-01T01:00:00+00:00"
    )
    assert (
        parse_usage("Current session: 9% used", NOW)["five_hour"]["resets_at"] is None
    )
    assert parse_usage("Current session: 9% used · resets Dec 1, 1:00pm (../bad)", NOW)[
        "available"
    ]


def test_endpoint(tmp_path: Path) -> None:
    """Exercise authentication, success, failures and capacity."""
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
    runner = FakeRunner(messages=[message])
    runner.stream = MagicMock(wraps=runner.stream)
    app = create_app(Settings(api_key="key", workspace_root=tmp_path), runner)
    client = TestClient(app)
    path = "/v1/agents/claude/rate-limits"
    headers = {"Authorization": "Bearer key"}
    assert client.get(path).status_code == 401
    response = client.get(path, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["available"]
    assert data["five_hour"]["used_percent"] == 25
    assert data["backend"]["subtype"] == "success"
    assert runner.stream_calls == 1
    assert runner.stream.call_args.args[0] == "/usage"
    assert runner.options is not None
    assert runner.options.tools == []
    # Fresh cache: no second /usage run.
    assert client.get(path, headers=headers).json() == data
    assert runner.stream_calls == 1
    message.result = "API billing"
    app.state.claude_usage_expires = 0
    assert client.get(path, headers=headers).json()["available"] is False
    message.is_error = True
    app.state.claude_usage_expires = 0
    assert client.get(path, headers=headers).status_code == 502
    message.is_error = False
    runner.fail_after = 0
    assert client.get(path, headers=headers).status_code == 502
    runner.fail_after = None
    runner.delay = 0.1
    timeout = app.state.settings.max_timeout_seconds
    app.state.settings = replace(app.state.settings, max_timeout_seconds=0.01)
    assert client.get(path, headers=headers).status_code == 504
    assert client.get("/v1/agents", headers=headers).status_code == 200
    app.state.settings = replace(app.state.settings, max_timeout_seconds=timeout)
    runner.delay = 0
    message.result = SAMPLE
    # Saturated work slots no longer starve the quota read.
    app.state.semaphore = asyncio.Semaphore(0)
    assert client.get(path, headers=headers).json()["available"] is True
    # A busy utility slot serves the last known value, even when expired...
    calls = runner.stream_calls
    app.state.claude_usage_expires = 0
    app.state.claude_utility_semaphore = asyncio.Semaphore(0)
    assert client.get(path, headers=headers).json()["available"] is True
    assert runner.stream_calls == calls
    # ...and answers 429 only when there is none yet.
    app.state.claude_usage = {}
    assert client.get(path, headers=headers).status_code == 429
    assert (
        client.get("/v1/agents", headers=headers).json()["claude"]["supports"][
            "rate_limits"
        ]
        is True
    )


def test_dst_rollover_and_gap() -> None:
    """Compare instants across DST and reject nonexistent local reset times."""
    rollover = parse_usage(
        "Current session: 12% used · resets Nov 1, 12:15am (America/New_York)",
        datetime(2026, 11, 1, 16, 45, tzinfo=UTC),
    )
    assert rollover["five_hour"]["resets_at"] == "2027-11-01T00:15:00-04:00"
    gap = parse_usage(
        "Current session: 12% used · resets Mar 8, 2:30am (America/New_York)",
        datetime(2026, 3, 8, 5, 0, tzinfo=UTC),
    )
    assert gap["five_hour"] == {"used_percent": 12, "resets_at": None}


def test_invalid_percentages_and_timezone() -> None:
    """Malformed lines cannot suppress other valid usage windows."""
    for invalid in ("101", "9" * 4301):
        raw = f"Current session: {invalid}% used\nCurrent week (Opus): 100% used"
        result = parse_usage(raw, NOW)
        assert result["five_hour"] is None
        assert result["seven_day_opus"]["used_percent"] == 100
        assert not parse_usage(f"Current session: {invalid}% used", NOW)["available"]
    raw = f"Current session: 0% used · resets Dec 1, 1:00pm ({'x' * 300})"
    assert parse_usage(raw, NOW)["five_hour"] == {
        "used_percent": 0,
        "resets_at": "2026-12-01T13:00:00+00:00",
    }


def test_documented_info_version() -> None:
    """The REST example carries a version field without hard-coding the version."""
    docs = Path("docs/api/rest-api.md").read_text(encoding="utf-8")
    assert '"version": "x.y.z"' in docs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("waiting", "external"), [(False, False), (True, False), (False, True)]
)
async def test_disconnect_quota_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, waiting: bool, external: bool
) -> None:
    """Disconnect cancels either a single-flight wait or an active usage stream."""
    runner = CleanupRunner()
    app = create_app(
        Settings(
            api_key="key",
            workspace_root=tmp_path,
            claude_max_concurrency=1,
            allow_unsandboxed=True,
        ),
        runner,
    )
    original_prepare = main._prepare  # pyright: ignore[reportPrivateUsage]

    async def prepare(request: Request, body: Any, **kwargs: Any) -> Any:  # ruff: ignore[any-type]
        body.sandbox = False
        return await original_prepare(request, body, **kwargs)

    monkeypatch.setattr(main, "_prepare", prepare)
    monkeypatch.setattr(main, "DISCONNECT_POLL_INTERVAL", 0.01)
    disconnected = False

    async def receive() -> dict[str, str]:
        if disconnected:
            return {"type": "http.disconnect"}
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    endpoint = next(
        route.endpoint
        for route in app.routes
        if isinstance(route, APIRoute) and route.path == "/v1/agents/claude/rate-limits"
    )
    request = Request({"type": "http", "app": app}, receive)
    utility = app.state.claude_utility_semaphore
    # A workspace lease on the whole root never blocks the tools=[] quota read.
    async with (
        app.state.jobs.workspace(tmp_path),
        app.state.claude_usage_lock if waiting else _empty_context(),
    ):
        task = asyncio.create_task(endpoint(request))
        if waiting:
            await asyncio.sleep(0.05)
            assert not utility.locked()
        else:
            await asyncio.wait_for(runner.started.wait(), 1)
        if external:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        else:
            disconnected = True
            response = await asyncio.wait_for(task, 1)
            assert response.status_code == 499
        assert not utility.locked()
        assert not app.state.semaphore.locked()
        if waiting:
            assert not runner.started.is_set()
        else:
            assert runner.closed.is_set()


@asynccontextmanager
async def _empty_context() -> AsyncGenerator[None, None]:
    yield


@pytest.mark.parametrize(
    ("hour", "expected"),
    [(6, "2026-11-01T01:30:00-05:00"), (5, "2026-11-01T01:30:00-04:00")],
)
def test_ambiguous_reset(hour: int, expected: str) -> None:
    """Choose the upcoming occurrence during the repeated hour."""
    result = parse_usage(
        "Current session: 12% used · resets Nov 1, 1:30am (America/New_York)",
        datetime(2026, 11, 1, hour, 10, tzinfo=UTC),
    )
    assert result["five_hour"]["resets_at"] == expected


@pytest.mark.asyncio
async def test_cancellation_during_watcher_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Caller cancellation during watcher cleanup propagates and releases capacity."""
    runner = FakeRunner(delay=0.05)
    app = create_app(
        Settings(
            workspace_root=tmp_path, claude_max_concurrency=1, allow_unsandboxed=True
        ),
        runner,
    )
    original_prepare = main._prepare  # pyright: ignore[reportPrivateUsage]
    cleanup_started = asyncio.Event()

    async def prepare(request: Request, body: Any, **kwargs: Any) -> Any:  # ruff: ignore[any-type]
        body.sandbox = False
        return await original_prepare(request, body, **kwargs)

    async def disconnected(_request: Request) -> bool:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleanup_started.set()
            await asyncio.Event().wait()
            raise
        return False

    monkeypatch.setattr(main, "_prepare", prepare)
    monkeypatch.setattr(Request, "is_disconnected", disconnected)
    endpoint = next(
        route.endpoint
        for route in app.routes
        if isinstance(route, APIRoute) and route.path == "/v1/agents/claude/rate-limits"
    )
    task = asyncio.create_task(endpoint(Request({"type": "http", "app": app})))
    await asyncio.wait_for(cleanup_started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not app.state.claude_utility_semaphore.locked()
