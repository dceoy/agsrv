"""Antigravity (``agy``) backend over the Agent Client Protocol (ACP).

Each turn runs one unmodified ``agy acp`` child over stdio, negotiates on that
child, creates one fresh session, sends one prompt, and then stops and reaps
the child's whole process group. The transport is internal to this module.

Measured contracts (agy 1.5.18 and 1.5.21, ACP protocol version 1):

* ``initialize`` reports ``protocolVersion`` 1, ``agentInfo.version`` and
  ``agentCapabilities.sessionCapabilities`` (including ``close``).
* ``session/new`` returns ``sessionId`` and ``models`` with
  ``availableModels``/``currentModelId``. Without a login the models are
  empty and the prompt still ends with ``end_turn``, so a missing current
  model fails closed before the prompt.
* ``session/prompt`` resolves with ``stopReason`` and ``usage``
  (``inputTokens``/``outputTokens``/``thoughtTokens``/``totalTokens``).
* ``--log-file`` is honored by the ``acp`` subcommand.

The child runs with the service user's real HOME so that the official runtime
can use its existing personal login. Unlike the Claude backend, this backend
must never apply :func:`agsrv.sandbox.service_home` or
:func:`agsrv.sandbox.sandbox_env` redirection: a redirected HOME hides the
login state. agsrv never reads, copies or handles the runtime's tokens.

Completion and errors are classified only from ``stopReason`` and JSON-RPC
error codes, never from stderr (which is discarded).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import pwd
import signal
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from agsrv.idle import touch
from agsrv.sandbox import SANDBOX_DENIED_ENV_VARS

if TYPE_CHECKING:
    from collections.abc import Coroutine

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
# agentInfo.version recorded when the backend was specified. Drift is
# recorded, never enforced: agy auto-updates (1.5.18 -> 1.5.21 was observed).
RECORDED_AGENT_VERSION = "1.5.18"
# Session capabilities this adapter uses on every turn.
REQUIRED_SESSION_CAPABILITIES: tuple[str, ...] = ("close",)
ACP_SUBCOMMAND = "acp"
USAGE_SUBCOMMAND = "usage"
LOG_FILE_NAME = "agy-acp.log"
SANDBOX_ARG = "--sandbox"
TRANSPORT = "acp-stdio"
STDOUT_LIMIT = 16 * 1024 * 1024
DRAIN_CHUNK_BYTES = 64 * 1024
# A usage payload is a small JSON envelope; anything larger is runaway output.
USAGE_STDOUT_MAX_BYTES = 1024 * 1024
CANCEL_GRACE_SECONDS = 5.0
CLOSE_TIMEOUT_SECONDS = 2.0
TERMINATE_GRACE_SECONDS = 2.0
# One grace for a spawn to finish acquiring its child plus the three of _terminate.
RECLAIM_BOUND_FACTOR = 4
_REAPER_TASK = "agy-reaper"
AUTH_REQUIRED_CODE = -32000
METHOD_NOT_FOUND_CODE = -32601
SUCCESS_STOP_REASON = "end_turn"
REJECT_KINDS: tuple[str, ...] = ("reject_once", "reject_always")
# API-key and Vertex credentials must not reach the child: only the official
# runtime's personal login may be used.
DENIED_ENV_VARS: tuple[str, ...] = (
    *SANDBOX_DENIED_ENV_VARS,
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
)
_USAGE_KEYS = {
    "inputTokens": "input_tokens",
    "outputTokens": "output_tokens",
    "thoughtTokens": "thought_tokens",
    "totalTokens": "total_tokens",
    "cachedReadTokens": "cached_read_tokens",
    "cachedWriteTokens": "cached_write_tokens",
}

_active: set[asyncio.subprocess.Process] = set()
_reapers: dict[asyncio.subprocess.Process, asyncio.Task[None]] = {}
_reclaims: set[asyncio.Task[None]] = set()
last_agent_version: str | None = None


class SlotLease(Protocol):
    """A concurrency slot the caller holds and a detached owner may take over.

    ``claimed`` tells the caller the slot is no longer its to release;
    ``pinned`` tells every other detached owner that a live child holds the
    slot, so only the child's own release (when it is reaped) may return it;
    ``release`` is idempotent.
    """

    claimed: bool
    pinned: bool

    def release(self) -> None:
        """Return the slot if it is still held."""


class AgyError(Exception):
    """Base class for agy backend failures."""

    job_error = "execution_failed"


class AgyProtocolError(AgyError):
    """The ACP exchange failed without a terminal result (maps to 502)."""

    job_error = "agent_protocol_error"


class AgyRpcError(AgyProtocolError):
    """The agent answered a request with a JSON-RPC error."""

    def __init__(self, method: str, code: object) -> None:
        """Record the method and structured error code only.

        Args:
            method: Request method.
            code: JSON-RPC error code (messages are never retained).
        """
        super().__init__(f"agy {method} failed with JSON-RPC error {code!r}")
        self.method = method
        self.code = code


class AgyUnavailableError(AgyError):
    """agy cannot run a turn: not logged in or incompatible (maps to 503)."""

    job_error = "agent_unavailable"


class AgyIncompatibleError(AgyUnavailableError):
    """The ACP handshake does not match the tested contract."""


class AgyModelError(AgyError):
    """The requested model is not offered by the agent (maps to 400)."""

    job_error = "model_unsupported"


@dataclass(frozen=True)
class Handshake:
    """Verified ``initialize`` result.

    Attributes:
        protocol_version: Negotiated ACP protocol version.
        agent_name: Reported ``agentInfo.name``.
        agent_version: Reported ``agentInfo.version``, recorded only.
    """

    protocol_version: int
    agent_name: str | None
    agent_version: str | None

    @property
    def version_drift(self) -> bool:
        """Whether the agent version differs from the recorded one."""
        return self.agent_version != RECORDED_AGENT_VERSION


def real_home() -> Path:
    """Return the service user's real home directory from the password database.

    ``HOME`` in the server environment may itself be redirected, so it is not
    consulted.

    Returns:
        Absolute home directory.

    Raises:
        AgyUnavailableError: If the home directory is unknown or relative.
    """
    try:
        home = Path(pwd.getpwuid(os.geteuid()).pw_dir)
    except KeyError as exc:
        msg = "agy unavailable: service home directory is unknown"
        raise AgyUnavailableError(msg) from exc
    if not home.is_absolute():
        msg = "agy unavailable: service home directory is not absolute"
        raise AgyUnavailableError(msg)
    return home


def child_env(tmpdir: str | None, gh_config_dir: Path | None = None) -> dict[str, str]:
    """Build the child environment with the real HOME and no API credentials.

    Args:
        tmpdir: Private per-turn directory exported as ``TMPDIR``.
        gh_config_dir: Staged gh configuration directory. ``agy acp`` has no
            option to deny reads, so the host's own gh configuration stays
            readable.

    Returns:
        Environment for the ``agy acp`` child.
    """
    env = {k: v for k, v in os.environ.items() if k not in DENIED_ENV_VARS}
    env["HOME"] = str(real_home())
    if tmpdir:
        env["TMPDIR"] = tmpdir
    if gh_config_dir is not None:
        env["GH_CONFIG_DIR"] = str(gh_config_dir)
    return env


def acp_args(log_file: str, *, sandbox: bool = True) -> list[str]:
    """Return the ``agy`` argument vector.

    Args:
        log_file: Private writable log destination.
        sandbox: Add ``--sandbox`` (terminal restrictions) when true.

    Returns:
        Arguments after the executable; never auto-approves permissions.
    """
    args = [ACP_SUBCOMMAND, "--log-file", log_file]
    if sandbox:
        args.append(SANDBOX_ARG)
    return args


def check_initialize(result: dict[str, Any]) -> Handshake:
    """Verify an ``initialize`` result; drift-tolerant on the agent version.

    Args:
        result: JSON-RPC result of ``initialize``.

    Returns:
        The verified handshake.

    Raises:
        AgyIncompatibleError: On a protocol-version mismatch or a missing
            required capability. A different ``agentInfo.version`` is
            accepted and only recorded.
    """
    version = result.get("protocolVersion")
    if type(version) is not int or version != PROTOCOL_VERSION:
        msg = f"agy ACP protocol version mismatch: {version!r}"
        raise AgyIncompatibleError(msg)
    capabilities = result.get("agentCapabilities")
    session_caps = (
        cast("dict[str, Any]", capabilities).get("sessionCapabilities")
        if isinstance(capabilities, dict)
        else None
    )
    missing = [
        name
        for name in REQUIRED_SESSION_CAPABILITIES
        if not isinstance(session_caps, dict)
        or not isinstance(cast("dict[str, Any]", session_caps).get(name), dict)
    ]
    if missing:
        msg = f"agy is missing required ACP capabilities: {missing}"
        raise AgyIncompatibleError(msg)
    info = result.get("agentInfo")
    info = cast("dict[str, Any]", info) if isinstance(info, dict) else {}
    name, agent_version = info.get("name"), info.get("version")
    handshake = Handshake(
        protocol_version=version,
        agent_name=name if isinstance(name, str) else None,
        agent_version=agent_version if isinstance(agent_version, str) else None,
    )
    if handshake.version_drift:
        logger.info(
            "agy version %s differs from recorded %s (accepted)",
            handshake.agent_version,
            RECORDED_AGENT_VERSION,
        )
    return handshake


def deny_permission(params: object) -> dict[str, Any]:
    """Decline a ``session/request_permission`` request.

    A reject option is selected only by an ID whose every offered kind is the
    same reject kind; positions and names are ignored. Anything else, including
    malformed options, is answered with the ``cancelled`` outcome.

    Args:
        params: Request parameters as received.

    Returns:
        A negative ``RequestPermissionResponse``; never an approval.
    """
    options = (
        cast("dict[str, Any]", params).get("options")
        if isinstance(params, dict)
        else None
    )
    kinds: dict[str, set[object]] = {}
    if isinstance(options, list):
        for option in cast("list[object]", options):
            if isinstance(option, dict):
                option = cast("dict[str, Any]", option)
                option_id = option.get("optionId")
                if isinstance(option_id, str):
                    kinds.setdefault(option_id, set()).add(option.get("kind"))
    for preferred in REJECT_KINDS:
        for option_id, offered in kinds.items():
            if offered == {preferred}:
                return {"outcome": {"outcome": "selected", "optionId": option_id}}
    return {"outcome": {"outcome": "cancelled"}}


def guard_code(result: str | None, permission_denials: int) -> str | None:
    """Classify a turn that produced no text.

    Returns:
        ``permission_denied`` if tool permissions were denied and no result was
        produced, ``empty_result`` for no result alone, else ``None``.
    """
    if result is not None:
        return None
    return "permission_denied" if permission_denials > 0 else "empty_result"


def normalize_usage(raw: object) -> dict[str, Any] | None:
    """Normalize the ``session/prompt`` usage object.

    Args:
        raw: ``usage`` from the prompt response.

    Returns:
        Snake-case integer token counts, or ``None`` when unreported.
    """
    if not isinstance(raw, dict):
        return None
    raw = cast("dict[str, Any]", raw)
    usage = {
        target: raw[source]
        for source, target in _USAGE_KEYS.items()
        if type(raw.get(source)) is int
    }
    return usage or None


def _models(session: dict[str, Any]) -> tuple[str | None, list[str]]:
    models = session.get("models")
    if not isinstance(models, dict):
        return None, []
    models = cast("dict[str, Any]", models)
    current = models.get("currentModelId")
    available = models.get("availableModels")
    ids = [
        cast("dict[str, Any]", item)["modelId"]
        for item in (
            cast("list[object]", available) if isinstance(available, list) else []
        )
        if isinstance(item, dict)
        and isinstance(cast("dict[str, Any]", item).get("modelId"), str)
    ]
    return (current if isinstance(current, str) else None), ids


def _meta_model(result: dict[str, Any]) -> str | None:
    meta = result.get("_meta")
    if not isinstance(meta, dict):
        return None
    meta = cast("dict[str, Any]", meta)
    nested = meta.get("antigravity")
    sources: list[dict[str, Any]] = [meta]
    if isinstance(nested, dict):
        sources.append(cast("dict[str, Any]", nested))
    for source in sources:
        model = source.get("model")
        if isinstance(model, str) and model:
            return model
    return None


class _Peer:
    """JSON-RPC 2.0 peer for one ``agy acp`` child."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self.process = process
        self.session_id: str | None = None
        self.chunks: list[str] = []
        self.permission_denials = 0
        self._next_id = 0
        self._pending: dict[int, tuple[str, asyncio.Future[dict[str, Any]]]] = {}
        self._failure: AgyProtocolError | None = None
        self._reader: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Start the read loop."""
        self._reader = asyncio.create_task(self._read_loop())

    async def stop(self) -> None:
        """Stop the read loop and fail requests still awaiting a response."""
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader
        self._fail(AgyProtocolError("agy ACP peer stopped"))

    async def _write(self, message: dict[str, Any]) -> None:
        stdin = self.process.stdin
        if stdin is None or stdin.is_closing():
            msg = "agy ACP stdin is closed"
            raise AgyProtocolError(msg)
        stdin.write(json.dumps(message, separators=(",", ":")).encode() + b"\n")
        try:
            await stdin.drain()
        except (ConnectionError, OSError) as exc:
            msg = "agy ACP stdin is closed"
            raise AgyProtocolError(msg) from exc

    async def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send a request and await its correlated response.

        Returns:
            The JSON-RPC result object; stream failures raise
            :class:`AgyProtocolError`.

        Raises:
            AgyProtocolError: If the stream has already failed.
        """
        if self._failure is not None:
            raise AgyProtocolError(str(self._failure)) from self._failure
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[request_id] = (method, future)
        try:
            await self._write({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            })
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        """Send a notification."""
        await self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def _fail(self, error: AgyProtocolError) -> None:
        if self._failure is None:
            self._failure = error
        for _method, future in self._pending.values():
            if not future.done():
                future.set_exception(error)

    async def _read_loop(self) -> None:
        stdout = cast("asyncio.StreamReader", self.process.stdout)
        try:
            while line := await stdout.readline():
                touch()
                await self._handle_line(line)
            self._fail(AgyProtocolError("agy closed the ACP stream"))
        except AgyProtocolError as exc:
            self._fail(exc)
        except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]  # never escape the read loop
            error = AgyProtocolError(f"agy ACP stream failed: {type(exc).__name__}")
            error.__cause__ = exc
            self._fail(error)

    async def _handle_line(self, line: bytes) -> None:
        if not line.strip():
            return
        message = json.loads(line)
        if not isinstance(message, dict):
            msg = "agy sent a non-object ACP frame"
            raise AgyProtocolError(msg)
        await self._dispatch(cast("dict[str, Any]", message))

    async def _dispatch(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        if isinstance(method, str):
            params = message.get("params")
            if "id" in message:
                await self._answer(message["id"], method, params)
            elif method == "session/update":
                self._on_update(params)
            return
        response_id = message.get("id")
        entry = self._pending.get(response_id) if type(response_id) is int else None
        if entry is None:
            logger.debug("ignoring agy response with unknown id")
            return
        request_method, future = entry
        if future.done():
            return
        error = message.get("error")
        if error is not None:
            code = (
                cast("dict[str, Any]", error).get("code")
                if isinstance(error, dict)
                else None
            )
            future.set_exception(AgyRpcError(request_method, code))
            return
        result = message.get("result")
        if result is None:
            result = {}
        if not isinstance(result, dict):
            future.set_exception(
                AgyProtocolError(f"agy {request_method} result is not an object")
            )
            return
        future.set_result(cast("dict[str, Any]", result))

    async def _answer(self, request_id: object, method: str, params: object) -> None:
        if method == "session/request_permission":
            self.permission_denials += 1
            await self._write({
                "jsonrpc": "2.0",
                "id": request_id,
                "result": deny_permission(params),
            })
            return
        # No client filesystem or terminal services are advertised.
        await self._write({
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": METHOD_NOT_FOUND_CODE, "message": "Method not found"},
        })

    def _on_update(self, params: object) -> None:
        if not isinstance(params, dict):
            return
        params = cast("dict[str, Any]", params)
        if self.session_id is None or params.get("sessionId") != self.session_id:
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        update = cast("dict[str, Any]", update)
        content = update.get("content")
        if update.get("sessionUpdate") == "agent_message_chunk" and isinstance(
            content, dict
        ):
            content = cast("dict[str, Any]", content)
            text = content.get("text")
            if content.get("type") == "text" and isinstance(text, str):
                self.chunks.append(text)


async def _spawn(
    binary: str,
    cwd: str | None,
    log_dir: str,
    *,
    sandbox: bool,
    gh_config_dir: Path | None = None,
) -> asyncio.subprocess.Process:
    log_file = str(Path(log_dir) / LOG_FILE_NAME)
    process = await asyncio.create_subprocess_exec(
        binary,
        *acp_args(log_file, sandbox=sandbox),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=cwd,
        env=child_env(log_dir, gh_config_dir),
        start_new_session=True,
        limit=STDOUT_LIMIT,
    )
    _active.add(process)
    return process


def _signal_group(process: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, sig)


async def _drain(stream: asyncio.StreamReader) -> None:
    """Discard output until EOF so a dying child never blocks on a full pipe."""
    with contextlib.suppress(Exception):
        while await stream.read(DRAIN_CHUNK_BYTES):
            pass


def _close_stdout(process: asyncio.subprocess.Process) -> None:
    """Close the local stdout pipe transport (idempotent).

    asyncio's ``wait()`` also waits for the stdout pipe to close, so a
    descendant in another process group that inherited it could keep the wait
    pending long after the leader died, and the local read descriptor would
    stay open. Closing the transport releases both.
    """
    transport = cast(
        "asyncio.SubprocessTransport",
        process._transport,  # ruff: ignore[private-member-access]  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage, reportUnknownMemberType]
    )
    pipe = transport.get_pipe_transport(1)
    if pipe is not None:
        pipe.close()


def _unregister(process: asyncio.subprocess.Process) -> None:
    """Drop a process's tracking exactly once, when its owner task ends."""
    _reapers.pop(process, None)
    _active.discard(process)


def _recover_owner(
    process: asyncio.subprocess.Process, task: asyncio.Task[None]
) -> None:
    """Replace an owner that finished without running its own ``finally``.

    Done-callback of every owner and reaper, registered when the task is
    created. A task cancelled before its first step never runs its body, so
    its registry entry would stay behind pointing at a finished task. Every
    task that ran its ``finally`` has already popped or replaced its entry,
    so a still-registered finished task is exactly the never-ran case. The
    group is swept, the stdout transport closed, and a live leader is handed
    to a fresh reaper (itself covered by this callback); a reaped one is
    unregistered. Constant work, and one successor per cancellation.
    """
    if _reapers.get(process) is not task:
        return
    _signal_group(process, signal.SIGKILL)
    _close_stdout(process)
    if process.returncode is None:
        _start_reaper(process)
    else:
        _unregister(process)


def _register_owner(
    process: asyncio.subprocess.Process, task: asyncio.Task[None]
) -> asyncio.Task[None]:
    """Make ``task`` the process's single owner, recoverable if it never runs.

    Returns:
        ``task``.
    """
    _reapers[process] = task
    task.add_done_callback(lambda done: _recover_owner(process, done))
    return task


def _start_reaper(process: asyncio.subprocess.Process) -> asyncio.Task[None]:
    """Replace the process's owner with a new reaper (no await in between).

    Returns:
        The registered reaper task.
    """
    return _register_owner(
        process, asyncio.create_task(_reap_eventually(process), name=_REAPER_TASK)
    )


async def _reap_eventually(process: asyncio.subprocess.Process) -> None:
    """Own a leader that outlived the request-side deadline until it is reaped.

    Cancellation never ends ownership of a live leader: the successor reaper
    is registered synchronously before this task finishes, so the owner chain
    (and any lease following it) continues until ``returncode`` is set.
    """
    try:
        await process.wait()
    finally:
        if process.returncode is None:
            _start_reaper(process)
        else:
            _unregister(process)


def _release_when_gone(process: asyncio.subprocess.Process, lease: SlotLease) -> None:
    """Release ``lease`` once no cleanup owner or reaper tracks ``process``.

    Follows the owner chain: a cleanup owner that hands an unreapable leader
    to a reaper is replaced in ``_reapers`` before its own task completes, so
    the callback re-checks and attaches to the reaper. Every ending of the
    owner (success, hand-off, cancellation) fires the callback, so the lease
    cannot leak.
    """
    owner = _reapers.get(process)
    if owner is not None and owner.done():
        # Finished without running its finally (cancelled before its first
        # step): repair the registry now instead of re-attaching to it forever.
        _recover_owner(process, owner)
        owner = _reapers.get(process)
    if owner is None:
        lease.release()
        return
    owner.add_done_callback(lambda _task: _release_when_gone(process, lease))


def _keep_lease_while_live(
    process: asyncio.subprocess.Process, lease: SlotLease | None
) -> None:
    """Make a still-tracked child keep its caller's slot until it is reaped."""
    if lease is not None and process in _active:
        lease.claimed = True
        lease.pinned = True
        _release_when_gone(process, lease)


async def _cleanup_owner(process: asyncio.subprocess.Process, *, drain: bool) -> None:
    """Run the bounded stop sequence; hand an unreapable leader to a reaper.

    Registered in ``_reapers`` by ``_terminate`` before its first await, so it
    is the single owner of the process for every overlapping caller.
    """
    drainer = (
        asyncio.create_task(_drain(process.stdout))
        if drain and process.stdout is not None
        else None
    )
    handed_off = False
    killed = False
    try:
        if process.stdin is not None:
            process.stdin.close()
        if process.returncode is None:
            _signal_group(process, signal.SIGTERM)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), TERMINATE_GRACE_SECONDS)
        # Escalate for the leader and any helpers left in the group.
        _signal_group(process, signal.SIGKILL)
        killed = True
        if drainer is not None:
            # A helper that escaped the group could hold the pipe open.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(drainer, TERMINATE_GRACE_SECONDS)
        _close_stdout(process)
        try:
            await asyncio.wait_for(process.wait(), TERMINATE_GRACE_SECONDS)
        except TimeoutError:
            handed_off = True
            # Swap owners without an await in between: the registry never
            # lacks an owner and never holds two.
            _start_reaper(process)
    finally:
        if drainer is not None:
            drainer.cancel()
        _close_stdout(process)
        if not handed_off:
            if not killed:
                # Cancelled before the sweep: a same-group helper may outlive
                # a leader that already exited, so escalate regardless.
                _signal_group(process, signal.SIGKILL)
            if process.returncode is None:
                # Keep ownership with a reaper rather than dropping a live
                # leader.
                _start_reaper(process)
            else:
                _unregister(process)


def _ensure_owner(
    process: asyncio.subprocess.Process, *, drain: bool
) -> asyncio.Task[None]:
    """Return the process's single owner, registering a cleanup owner if none.

    Synchronous, so callers that run ``_terminate`` inside a separate task
    (``_shielded``) call it first: the owner then exists even if that task is
    cancelled before its first step.

    Returns:
        The registered owner or reaper task.
    """
    owner = _reapers.get(process)
    if owner is None:
        owner = _register_owner(
            process, asyncio.create_task(_cleanup_owner(process, drain=drain))
        )
    return owner


async def _terminate(
    process: asyncio.subprocess.Process, *, drain: bool = False
) -> None:
    """Stop the child's process group, escalate if needed, and reap it.

    With ``drain`` the child's stdout keeps being consumed until EOF, because
    asyncio's ``wait()`` only completes once the pipe is closed and a stopped
    reader would leave a still-writing child (and its pipe) pending forever.

    One owner task per process runs the cleanup and is registered in
    ``_reapers`` synchronously, before any await, so overlapping callers
    (request cleanup, shutdown, another ``_terminate``) share it instead of
    starting a second one. The local stdout transport is always closed. Each
    of the owner's three waits (SIGTERM, drain, final leader wait) is bounded
    by ``TERMINATE_GRACE_SECONDS``, so every caller returns within three
    graces. A leader still unreaped then is handed to a background reaper
    that keeps it in ``_active`` until it exits.
    """
    await _join_owner(_ensure_owner(process, drain=drain))


async def _join_owner(owner: asyncio.Task[None]) -> None:
    """Wait for exactly this owner task, within the usual bounds.

    Callers that retained the task from ``_ensure_owner`` join it directly
    instead of looking the process up again, which could start a second owner
    (and a second group sweep) if the first already finished and unregistered.
    """
    # The cleanup owner is self-bounded; only the long-lived reaper needs a cap.
    bound = TERMINATE_GRACE_SECONDS if owner.get_name() == _REAPER_TASK else None
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(asyncio.shield(owner), bound)


async def _shielded(operation: Coroutine[Any, Any, None]) -> None:
    """Finish cleanup even if the caller is cancelled, then re-raise.

    Raises:
        asyncio.CancelledError: If the caller was cancelled meanwhile.
    """
    task = asyncio.create_task(operation)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


async def _close(
    process: asyncio.subprocess.Process,
    peer: _Peer | None,
    lease: SlotLease | None = None,
) -> None:
    """Stop the child; its slot stays held until it is reaped.

    A leader handed to the background reaper keeps ``lease`` (pinned) until it
    is gone, so the caller finishing never frees capacity a live child owns.
    """
    owner = _ensure_owner(process, drain=False)

    async def cleanup() -> None:
        try:
            await _join_owner(owner)
        finally:
            if peer is not None:
                await peer.stop()

    # Owner and lease hand-off are settled by this caller, not the shielded
    # task, so a task cancelled before its first step cannot skip them.
    try:
        await _shielded(cleanup())
    finally:
        _keep_lease_while_live(process, lease)


async def _initialize(peer: _Peer) -> Handshake:
    from agsrv.main import VERSION  # ruff: ignore[import-outside-top-level]

    global last_agent_version  # ruff: ignore[global-statement]
    result = await peer.request(
        "initialize",
        {
            "protocolVersion": PROTOCOL_VERSION,
            "clientCapabilities": {
                "fs": {"readTextFile": False, "writeTextFile": False},
                "terminal": False,
            },
            "clientInfo": {"name": "agsrv", "title": "agsrv", "version": VERSION},
        },
    )
    handshake = check_initialize(result)
    last_agent_version = handshake.agent_version
    return handshake


async def probe(binary: str, lease: SlotLease | None = None) -> bool:
    """Run a prompt-free ``initialize`` on a fresh child.

    Args:
        binary: ``agy`` executable.
        lease: Slot held for the probe; it follows a child that outlives it.

    Returns:
        Whether the child started and passed the handshake checks.
    """
    try:
        await _probe(binary, lease)
    except Exception:  # ruff: ignore[catch-exception-or-base-exception]  # any failure means unhealthy
        return False
    return True


async def _probe(binary: str, lease: SlotLease | None) -> None:
    with tempfile.TemporaryDirectory(prefix="agsrv-agy-") as log_dir:
        process = await _spawn(binary, None, log_dir, sandbox=True)
        peer = _Peer(process)
        try:
            peer.start()
            await _initialize(peer)
        finally:
            await _close(process, peer, lease)


async def _cancel_turn(
    peer: _Peer, session_id: str, prompt: asyncio.Future[dict[str, Any]]
) -> None:
    """Send ``session/cancel`` and wait briefly for the terminal stop reason."""
    with contextlib.suppress(AgyProtocolError):
        await peer.notify("session/cancel", {"sessionId": session_id})
    done, _ = await asyncio.wait({prompt}, timeout=CANCEL_GRACE_SECONDS)
    if done and not prompt.cancelled() and prompt.exception() is None:
        logger.info(
            "agy turn cancelled with stopReason %r", prompt.result().get("stopReason")
        )
    else:
        logger.warning("agy did not confirm cancellation; terminating the child")


async def _new_session(peer: _Peer, cwd: str) -> dict[str, Any]:
    try:
        session = await peer.request("session/new", {"cwd": cwd, "mcpServers": []})
    except AgyRpcError as exc:
        if exc.code == AUTH_REQUIRED_CODE:
            msg = "agy is not logged in"
            raise AgyUnavailableError(msg) from exc
        raise
    session_id = session.get("sessionId")
    if not isinstance(session_id, str) or not session_id:
        msg = "agy session/new returned no sessionId"
        raise AgyProtocolError(msg)
    peer.session_id = session_id
    return session


async def _select_model(
    peer: _Peer, session: dict[str, Any], requested: str | None
) -> tuple[str, str]:
    """Apply a requested model after validating it against offered models.

    A session without a current model cannot run a turn: agy then answers the
    prompt with ``end_turn`` and an explanatory text (observed when it is not
    logged in), so this structural check fails closed before any prompt.

    Returns:
        Reported model and its source.

    Raises:
        AgyUnavailableError: If the session reports no current model.
        AgyModelError: If the requested model is not offered.
    """
    current, available = _models(session)
    if current is None:
        msg = "agy session/new reported no current model (is agy logged in?)"
        raise AgyUnavailableError(msg)
    if requested is None or requested == current:
        return current, "session/new"
    if requested not in available:
        msg = f"model {requested!r} is not offered by agy"
        raise AgyModelError(msg)
    await peer.request(
        "session/set_model",
        {"sessionId": cast("str", peer.session_id), "modelId": requested},
    )
    return requested, "session/set_model"


async def run_agy(  # ruff: ignore[too-many-locals]
    *,
    prompt: str,
    cwd: str,
    model: str | None,
    binary: str,
    tmpdir: str,
    gh_config_dir: Path | None = None,
    sandbox: bool = True,
    lease: SlotLease | None = None,
) -> dict[str, Any]:
    """Run one fresh ACP turn on a dedicated ``agy acp`` child.

    Args:
        prompt: User input.
        cwd: Admitted working directory.
        model: Optional requested model.
        binary: ``agy`` executable.
        tmpdir: Private per-turn directory for ``TMPDIR`` and the ACP log.
        gh_config_dir: Staged gh configuration directory.
        sandbox: Pass ``--sandbox`` to the child (default).
        lease: Slot held for the turn; it follows a child that outlives it.

    Returns:
        The non-Claude result envelope.

    Raises:
        AgyProtocolError: If the prompt response carries no stop reason.
        asyncio.CancelledError: After ``session/cancel`` and cleanup.
    """
    started = time.monotonic()
    process = await _spawn(
        binary, cwd, tmpdir, sandbox=sandbox, gh_config_dir=gh_config_dir
    )
    peer = _Peer(process)
    try:
        peer.start()
        handshake = await _initialize(peer)
        session = await _new_session(peer, cwd)
        session_id = cast("str", peer.session_id)
        reported, model_source = await _select_model(peer, session, model)
        prompt_task = asyncio.ensure_future(
            peer.request(
                "session/prompt",
                {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt}]},
            )
        )
        prompt_task.add_done_callback(_consume)
        error_code: object = None
        try:
            result = await asyncio.shield(prompt_task)
        except asyncio.CancelledError:
            await _cancel_turn(peer, session_id, prompt_task)
            raise
        except AgyRpcError as exc:
            # A correlated error response is a terminal failure of the turn.
            result, error_code = {}, exc.code
        stop_reason = result.get("stopReason")
        if error_code is None and not isinstance(stop_reason, str):
            msg = "agy session/prompt returned no stopReason"
            raise AgyProtocolError(msg)
        meta_model = _meta_model(result)
        if meta_model is not None:
            reported, model_source = meta_model, "session/prompt"
        with contextlib.suppress(AgyProtocolError, TimeoutError):
            await asyncio.wait_for(
                peer.request("session/close", {"sessionId": session_id}),
                CLOSE_TIMEOUT_SECONDS,
            )
        text = "".join(peer.chunks) or None
        guard = guard_code(text, peer.permission_denials)
        if error_code is not None and guard == "empty_result":
            # Keep the real failure visible; the numeric code is in ``backend``.
            guard = "agy_rpc_error"
        return {
            "agent": "agy",
            "result": text,
            "model": reported,
            "is_error": guard is not None
            or error_code is not None
            or stop_reason != SUCCESS_STOP_REASON,
            "error_code": guard,
            "permission_denials": peer.permission_denials,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "usage": normalize_usage(result.get("usage")),
            "backend": {
                "transport": TRANSPORT,
                "stop_reason": stop_reason,
                "error_code": error_code,
                "requested_model": model,
                "reported_model": reported,
                "model_source": model_source,
                "agent_version": handshake.agent_version,
                "recorded_agent_version": RECORDED_AGENT_VERSION,
                "version_drift": handshake.version_drift,
                "protocol_version": handshake.protocol_version,
                "permission_denials": peer.permission_denials,
                "sandbox": sandbox,
            },
        }
    finally:
        await _close(process, peer, lease)


def _consume(future: asyncio.Future[Any]) -> None:
    with contextlib.suppress(asyncio.CancelledError, Exception):
        future.result()


_USAGE_WINDOWS = {"5h": "five_hour", "weekly": "seven_day"}


def _iso_timestamp(value: object) -> str | None:
    """Return ``value`` only when it is an ISO 8601 timestamp string."""
    if not isinstance(value, str):
        return None
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return None
    return value


def _usage_bucket(bucket: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Normalize one ``agy usage`` bucket, or reject it as unusable.

    Args:
        bucket: One entry of a group's ``buckets`` list.

    Returns:
        The target window name and its normalized values, or ``None`` when
        the bucket carries no usable window or remaining fraction.
    """
    window = bucket.get("window")
    target = _USAGE_WINDOWS.get(window) if isinstance(window, str) else None
    remaining = bucket.get("remaining_fraction")
    if (
        target is None
        or isinstance(remaining, bool)
        or not isinstance(remaining, int | float)
        or not 0 <= remaining <= 1
    ):
        return None
    reset = bucket.get("reset_time")
    return target, {
        "used_percent": round((1 - float(remaining)) * 100, 2),
        "remaining_fraction": float(remaining),
        "resets_at": _iso_timestamp(reset),
        "disabled": bucket.get("disabled") is True,
    }


def _usage_group(group: dict[str, Any]) -> dict[str, Any]:
    """Normalize one ``agy usage`` group into its two windows.

    Args:
        group: One entry of the payload's ``groups`` list.

    Returns:
        The group name (or ``None``) with its ``five_hour`` and
        ``seven_day`` windows (each ``None`` when unusable).
    """
    windows: dict[str, Any] = {"five_hour": None, "seven_day": None}
    buckets = group.get("buckets")
    if isinstance(buckets, list):
        for bucket in cast("list[object]", buckets):
            if isinstance(bucket, dict):
                parsed = _usage_bucket(cast("dict[str, Any]", bucket))
                if parsed is not None:
                    windows[parsed[0]] = parsed[1]
    name = group.get("name")
    return {"name": name if isinstance(name, str) else None, **windows}


def parse_usage(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize the ``agy usage --json`` envelope.

    The CLI (agy 1.5.22+) reports quota as groups of buckets under
    ``command.data.groups``; each bucket gives a ``remaining_fraction``
    rather than a used percentage. Anything malformed is dropped, so a
    payload without usable buckets yields ``available: false``.

    Args:
        raw: Parsed JSON envelope, or an empty dict when the read failed.

    Returns:
        Normalized per-group windows, availability, the original payload
        and the fetch time.
    """
    groups: list[dict[str, Any]] = []
    command = raw.get("command")
    data = (
        cast("dict[str, Any]", command).get("data")
        if isinstance(command, dict)
        else None
    )
    raw_groups = (
        cast("dict[str, Any]", data).get("groups") if isinstance(data, dict) else None
    )
    if raw.get("status") == "SUCCESS" and isinstance(raw_groups, list):
        groups = [
            _usage_group(cast("dict[str, Any]", group))
            for group in cast("list[object]", raw_groups)
            if isinstance(group, dict)
        ]
    return {
        "available": any(
            window is not None
            for group in groups
            for window in (group["five_hour"], group["seven_day"])
        ),
        "groups": groups,
        "raw": raw,
        "fetched_at": datetime.now(UTC).isoformat(),
    }


async def _read_capped(stream: asyncio.StreamReader) -> bytes | None:
    """Read stdout to EOF without buffering past ``USAGE_STDOUT_MAX_BYTES``.

    Returns:
        The full output, or ``None`` once it exceeds the cap.
    """
    buffer = bytearray()
    while chunk := await stream.read(DRAIN_CHUNK_BYTES):
        buffer += chunk
        if len(buffer) > USAGE_STDOUT_MAX_BYTES:
            return None
    return bytes(buffer)


async def _spawn_usage(binary: str) -> asyncio.subprocess.Process:
    """Start ``agy usage`` and track it with no await between start and track.

    Returns:
        The tracked child process.
    """
    process = await asyncio.create_subprocess_exec(
        binary,
        USAGE_SUBCOMMAND,
        "--json",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=child_env(None),
        start_new_session=True,
    )
    _active.add(process)
    return process


def _settle_spawn(
    spawn: asyncio.Task[asyncio.subprocess.Process], lease: SlotLease | None
) -> None:
    """Settle a spawn; return any ``lease`` once it ends or its child is gone.

    A pending spawn defers the decision to its completion; a failed or
    cancelled one owns no child; a successful one whose child is still tracked
    without an owner (the reclaimer died before cleanup) gets a fresh
    reclaimer, so the slot follows the child in every case.
    """
    if not spawn.done():
        spawn.add_done_callback(lambda _task: _settle_spawn(spawn, lease))
        return
    if spawn.cancelled() or spawn.exception() is not None:
        if lease is not None:
            lease.release()
        return
    process = spawn.result()
    if process in _active and process not in _reapers:
        _start_reclaim(spawn, lease)
        return
    if lease is not None:
        _release_when_gone(process, lease)


def _start_reclaim(
    spawn: asyncio.Task[asyncio.subprocess.Process], lease: SlotLease | None
) -> asyncio.Task[None]:
    """Start a tracked reclaimer whose completion always settles the spawn.

    The settle runs as a done-callback registered here, so it also fires when
    the reclaimer is cancelled before its first step and its body (with any
    ``finally``) never runs. It then either waits on the pending spawn,
    releases a failed one, follows the child's owner, or starts a replacement
    reclaimer for an ownerless child.

    Returns:
        The reclaimer task.
    """
    reclaim = asyncio.create_task(_reclaim(spawn))
    _reclaims.add(reclaim)
    reclaim.add_done_callback(_reclaims.discard)
    reclaim.add_done_callback(lambda _task: _settle_spawn(spawn, lease))
    return reclaim


async def _reclaim(spawn: asyncio.Task[asyncio.subprocess.Process]) -> None:
    """Take over a spawn whose request was cancelled and stop its child.

    The caller's slot is settled by ``_start_reclaim``'s done-callback, however
    this task ends, including cancellation before its first step.
    """
    try:
        process = await asyncio.shield(spawn)
        await _terminate(process, drain=True)
    except Exception:  # ruff: ignore[catch-exception-or-base-exception]  # no child was started
        return


async def _stop_child(
    process: asyncio.subprocess.Process, lease: SlotLease | None
) -> None:
    """Run the bounded group cleanup, then pass the slot to a surviving owner."""
    # Register the owner before the shielded task exists: if that task is
    # cancelled before its first step, the owner still runs the cleanup.
    owner = _ensure_owner(process, drain=True)
    try:
        await _shielded(_join_owner(owner))
    finally:
        _keep_lease_while_live(process, lease)


def _group_alive(process: asyncio.subprocess.Process) -> bool:
    """Whether any member of the leader's process group still exists.

    Returns:
        ``True`` if the group can still be signalled.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, 0)
        return True
    return False


async def read_usage(binary: str, lease: SlotLease | None = None) -> dict[str, Any]:
    """Run ``agy usage --json`` once and return its parsed envelope.

    The child inherits the real HOME and the same denied-environment
    filtering as ACP turns, so the official runtime's personal login is
    used. Binaries older than 1.5.22 have no ``usage`` subcommand and
    fail closed here.

    The caller's concurrency slot follows the child, not the call: when this
    function ends (return or cancellation) while a detached owner (the spawn
    reclaimer or the background reaper) still holds a live child, ``lease`` is
    marked ``claimed`` and released only when that child is gone.

    Args:
        binary: ``agy`` executable.
        lease: Slot held by the caller, if any.

    Returns:
        The parsed envelope, or an empty dict on spawn failure, a
        non-zero exit, or unparseable output.

    Raises:
        asyncio.CancelledError: If the caller was cancelled meanwhile.
    """
    spawn = asyncio.create_task(_spawn_usage(binary))
    try:
        process = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        # Cancelled mid-spawn (route deadline): the spawn task keeps running
        # and a tracked reclaimer finishes acquiring the child and runs the
        # same bounded group cleanup, so it is never left untracked. The
        # reclaimer takes the slot synchronously, before any await, so no
        # second cancellation can return it while the spawn is pending.
        if lease is not None:
            lease.claimed = True
        reclaim = _start_reclaim(spawn, lease)
        await asyncio.wait(
            {reclaim}, timeout=RECLAIM_BOUND_FACTOR * TERMINATE_GRACE_SECONDS
        )
        raise
    except Exception:  # ruff: ignore[catch-exception-or-base-exception]  # unavailable usage fails closed
        return {}
    stdout: bytes | None
    try:
        stdout = await _read_capped(cast("asyncio.StreamReader", process.stdout))
        if stdout is not None:
            await process.wait()
    except BaseException:
        # Cancelled (route deadline) or failed: stop and reap the whole
        # group while it is still tracked, so no orphan outlives its slot.
        await _stop_child(process, lease)
        raise
    if stdout is None:
        # Output exceeded the cap: fail closed without buffering any more.
        await _stop_child(process, lease)
        return {}
    if _group_alive(process):
        # The leader exited but a same-group helper outlived it: stop the
        # group before ownership is dropped (the leader is already reaped, so
        # this does not wait). An empty group, the common case, skips this.
        await _stop_child(process, lease)
    else:
        _active.discard(process)
    if process.returncode != 0:
        return {}
    try:
        parsed = json.loads(stdout)
    except (ValueError, RecursionError):
        return {}
    return cast("dict[str, Any]", parsed) if isinstance(parsed, dict) else {}


async def shutdown() -> None:
    """Stop and reap any active agy children for app shutdown.

    Pending spawn reclaimers are awaited concurrently under one shared
    ``RECLAIM_BOUND_FACTOR`` grace deadline, however many there are; those
    still running at the deadline keep their tracking and ownership. The
    active children are then stopped concurrently, so the whole call is
    bounded by ``(RECLAIM_BOUND_FACTOR + 3)`` graces plus one more only when
    a reaper-owned leader is joined. Each owner is retained synchronously
    during the snapshot and joined directly, so an owner that finishes and
    unregisters first is never replaced by a second group sweep.
    """
    if _reclaims:
        await asyncio.wait(
            set(_reclaims), timeout=RECLAIM_BOUND_FACTOR * TERMINATE_GRACE_SECONDS
        )
    # No await between the snapshot and the owner lookups.
    owners = [_ensure_owner(process, drain=False) for process in list(_active)]
    await asyncio.gather(*(_shielded(_join_owner(owner)) for owner in owners))
