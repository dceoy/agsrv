"""Codex SDK helpers for ephemeral, non-interactive runs."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from openai_codex import (
    AsyncCodex,
    AsyncTurnHandle,
    CodexConfig,
)
from openai_codex._initialize_metadata import (  # ruff: ignore[import-private-name]
    validate_initialize_metadata,
)
from openai_codex._run import _collect_async_turn_result  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[import-private-name]
from openai_codex.generated.v2_all import (
    GetAccountRateLimitsResponse,
    TurnCompletedNotification,
    TurnStatus,
)

from agsrv.ghcred import gh_env
from agsrv.idle import touch
from agsrv.sandbox import original_config_paths, service_home

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from openai_codex._run import TurnResult  # pyright: ignore[reportPrivateUsage]
    from openai_codex.models import JsonObject, Notification


PERMISSION_PROFILE = "agsrv"


def permission_profile(
    sandbox: str, *, network_access: bool, gh_config_dir: Path
) -> dict[str, Any]:
    """Extend a built-in sandbox profile with the gh credential boundary.

    Legacy sandbox modes cannot deny reads. Absent paths are left out because
    the sandbox may be unable to mask what it cannot mount over.

    Args:
        sandbox: Requested sandbox mode.
        network_access: Whether sandbox network access is enabled.
        gh_config_dir: Staged gh configuration directory.

    Returns:
        Profile that hides the host's gh configuration.
    """
    return {
        "extends": ":read-only" if sandbox == "read-only" else ":workspace",
        "filesystem": {
            str(gh_config_dir): "read",
            **{
                path: "deny"
                for path in original_config_paths(service_home())
                if Path(path).exists()
            },
        },
        "network": {"enabled": network_access},
    }


def decline_approval(method: str, params: JsonObject | None) -> JsonObject:
    """Decline server-initiated approval requests.

    Returns:
        A denial decision for the SDK transport.
    """
    _ = (method, params)
    return {"decision": "decline"}


def make_client(binary: str | None, env: dict[str, str] | None = None) -> AsyncCodex:
    """Create a client with a fail-closed approval handler.

    Args:
        binary: Optional Codex binary path.
        env: Overrides for the inherited environment.

    Returns:
        An uninitialized SDK client.
    """
    client = AsyncCodex(CodexConfig(codex_bin=binary, env=env))
    client._client._sync._approval_handler = decline_approval  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
    return client


@asynccontextmanager
async def client_context(
    binary: str | None, env: dict[str, str] | None = None
) -> AsyncGenerator[AsyncCodex, None]:
    """Start the transport separately so a stalled handshake can be closed.

    Yields:
        The initialized client.

    Raises:
        asyncio.CancelledError: If cancelled during cleanup.
    """
    client = make_client(binary, env)
    sync = client._client._sync  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
    startup_executor = ThreadPoolExecutor(max_workers=1)
    start = asyncio.get_running_loop().run_in_executor(startup_executor, sync.start)

    async def cleanup() -> None:
        with suppress(Exception):
            await start
        startup_executor.shutdown(wait=True)
        # Kill first: SDK close closes stdin before signaling, and a writer may
        # hold its lock while blocked on a full pipe.
        proc = sync._proc  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
        if proc is not None:
            with suppress(ProcessLookupError):
                proc.kill()
        # A stalled SDK RPC must not prevent its transport from closing.
        with ThreadPoolExecutor(max_workers=1) as executor:
            await asyncio.get_running_loop().run_in_executor(
                executor,
                sync.close,
            )

    try:
        await asyncio.wait({start})
        start.result()
        payload = await client._client.initialize()  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
        client._init = validate_initialize_metadata(payload)  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
        client._initialized = True  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
        yield client
    finally:
        closing = asyncio.create_task(cleanup())
        cancelled = False
        while not closing.done():
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                cancelled = True
        closing.result()
        if cancelled:
            raise asyncio.CancelledError


def _window(window: dict[str, Any] | None) -> dict[str, Any] | None:
    if window is None:
        return None
    return {
        "used_percent": window.get("usedPercent"),
        "resets_at": window.get("resetsAt"),
    }


async def probe(binary: str | None) -> bool:
    """Initialize the configured Codex binary.

    Returns:
        Whether initialization succeeded.
    """
    try:
        async with client_context(binary):
            return True
    except Exception:  # ruff: ignore[catch-exception-or-base-exception]  # any initialization failure means unhealthy
        return False


async def read_rate_limits(binary: str | None) -> dict[str, Any]:
    """Read the current account's rate limits from the Codex app server.

    Args:
        binary: Optional Codex binary path.

    Returns:
        Normalized fields and the SDK payload.
    """
    async with client_context(binary) as client:
        response = await client._client.request(  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
            "account/rateLimits/read", None, response_model=GetAccountRateLimitsResponse
        )
    raw = response.model_dump(mode="json", by_alias=True)
    limits = raw["rateLimits"]
    return {
        "plan": limits.get("planType"),
        "primary": _window(limits.get("primary")),
        "secondary": _window(limits.get("secondary")),
        "reached_type": limits.get("rateLimitReachedType"),
        "reset_credits": raw.get("rateLimitResetCredits"),
        "backend": raw,
    }


async def collect_turn(handle: AsyncTurnHandle) -> TurnResult:
    """Collect SDK results without discarding failed terminal turns.

    Returns:
        The SDK-collected result with its original terminal status and error.
    """
    terminal: TurnCompletedNotification | None = None

    async def events() -> AsyncGenerator[Notification, None]:
        nonlocal terminal
        async with aclosing(
            cast("AsyncGenerator[Notification, None]", handle.stream())
        ) as stream:
            async for event in stream:
                touch()
                output = event
                payload = event.payload
                if (
                    isinstance(payload, TurnCompletedNotification)
                    and payload.turn.id == handle.id
                ):
                    terminal = payload
                    if payload.turn.status == TurnStatus.failed:
                        # The SDK raises after collecting a failed turn.
                        turn = payload.turn.model_copy(
                            update={"status": TurnStatus.completed}
                        )
                        output = replace(
                            event, payload=payload.model_copy(update={"turn": turn})
                        )
                yield output  # ruff: ignore[yield-in-context-manager-in-async-generator]

    async with aclosing(events()) as stream:
        result = await _collect_async_turn_result(stream, turn_id=handle.id)
    # The collector only returns when it receives a matching terminal event.
    terminal = cast("TurnCompletedNotification", terminal)
    result.status = terminal.turn.status
    result.error = terminal.turn.error
    return result


async def run_codex(
    *,
    prompt: str,
    cwd: str,
    model: str | None,
    effort: str | None,
    sandbox: str,
    network_access: bool,
    binary: str | None,
    gh_config_dir: Path,
    tmpdir: str | None = None,
    service_tier: str | None = None,
) -> dict[str, Any]:
    """Run a single ephemeral Codex turn.

    Args:
        prompt: User input.
        cwd: Resolved workspace directory.
        model: Optional requested model.
        effort: Optional reasoning effort.
        sandbox: Sandbox mode.
        network_access: Whether sandbox network access is enabled.
        binary: Optional Codex binary path.
        gh_config_dir: Staged gh configuration directory.
        tmpdir: Private per-turn temporary directory.
        service_tier: Optional service tier for the ephemeral thread.

    Returns:
        The collected turn and thread metadata.
    """
    env = gh_env(gh_config_dir)
    async with client_context(binary, env) as client:
        started = await client._client.thread_start({  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
            "cwd": cwd,
            "model": model,
            "ephemeral": True,
            "config": {
                "shell_environment_policy": {
                    "set": {**env, **({"TMPDIR": tmpdir} if tmpdir else {})}
                },
                "permissions": {
                    PERMISSION_PROFILE: permission_profile(
                        sandbox,
                        network_access=network_access,
                        gh_config_dir=gh_config_dir,
                    )
                },
            },
            "approvalPolicy": "never",
            "permissions": PERMISSION_PROFILE,
            **({"serviceTier": service_tier} if service_tier is not None else {}),
        })
        thread = started.thread
        # The thread's permission profile applies: a per-turn sandbox policy
        # would replace it and make the host's gh configuration readable.
        turn, subscription = await client._client._start_turn(  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
            thread.id,
            prompt,
            {
                "threadId": thread.id,
                "input": [{"type": "text", "text": prompt}],
                "cwd": cwd,
                "approvalPolicy": "never",
                "effort": effort,
            },
            for_handle=True,
        )
        handle = AsyncTurnHandle(
            client, thread.id, turn.turn.id, _subscription=subscription
        )
        result = await collect_turn(handle)
        items = [item.model_dump(mode="json", by_alias=True) for item in result.items]
        commands = [item for item in items if item.get("type") == "commandExecution"]
        return {
            "agent": "codex",
            "result": result.final_response,
            "model": getattr(thread, "model", None),
            "is_error": result.status != TurnStatus.completed
            or result.error is not None,
            "duration_ms": result.duration_ms or 0,
            "usage": result.usage.model_dump(mode="json") if result.usage else None,
            "backend": {
                "id": result.id,
                "status": result.status.value,
                "commands": commands,
            },
        }
