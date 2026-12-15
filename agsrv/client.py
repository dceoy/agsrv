"""Typer HTTP client CLI for agsrv."""

from __future__ import annotations

import http.client
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast
from urllib.parse import quote, urlencode, urlsplit

import typer

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_STDOUT_CHARS = 6000
DEFAULT_TIMEOUT = 60.0
DEFAULT_QUERY_TIMEOUT = 1800.0
DEFAULT_POLL_INTERVAL = 5.0
DEFAULT_WAIT_TIMEOUT = 1800.0
HTTP_ERROR_MIN = 400
_QUOTED_MIN_LEN = 2
_REPO_PARTS = 2


class Agent(StrEnum):
    """Supported agsrv agent backends."""

    CLAUDE = "claude"
    CODEX = "codex"
    MUSE = "muse"
    AGY = "agy"


class JobStatus(StrEnum):
    """Supported agsrv durable job statuses."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class CodexSandbox(StrEnum):
    """Supported Codex sandbox modes."""

    READ_ONLY = "read-only"
    WORKSPACE_WRITE = "workspace-write"


class ServiceTier(StrEnum):
    """Supported Codex service tiers."""

    FAST = "fast"
    PRIORITY = "priority"
    FLEX = "flex"
    ULTRAFAST = "ultrafast"
    DEFAULT = "default"


AGENTS = tuple(agent.value for agent in Agent)
JOB_STATUSES = tuple(status.value for status in JobStatus)
TERMINAL_STATUSES = frozenset({
    JobStatus.SUCCEEDED.value,
    JobStatus.FAILED.value,
    JobStatus.CANCELLED.value,
    JobStatus.INTERRUPTED.value,
})
_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_sleep = time.sleep
_monotonic = time.monotonic

app = typer.Typer(
    name="client",
    help="HTTP client CLI for agsrv.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

_VALUE_OPTIONS = frozenset({
    "--agent",
    "--allowed-tool",
    "--api-key",
    "--base-url",
    "--codex-sandbox",
    "--cwd",
    "--effort",
    "--env-file",
    "--host",
    "--idempotency-key",
    "--limit",
    "--max-stdout-chars",
    "--max-turns",
    "--model",
    "--out-file",
    "--permission-mode",
    "--poll-interval",
    "--port",
    "--prompt",
    "--prompt-file",
    "--repo",
    "--service-tier",
    "--status",
    "--timeout",
    "--timeout-seconds",
    "--wait-timeout",
    "--workspace-root",
})

_KNOWN_SHORT_FLAGS = frozenset({"-h"})

_KNOWN_OPTIONS = _VALUE_OPTIONS | {
    "--fast-mode",
    "--help",
    "--network-access",
    "--no-messages",
    "--no-sandbox",
}


_CLIENT_COMMANDS = frozenset({
    "activity",
    "agents",
    "health",
    "info",
    "job",
    "job-cancel",
    "job-status",
    "job-wait",
    "jobs",
    "query",
    "rate-limits",
})
# Plain tokens that descend from the root group (depth 0) or the client
# group (depth 1) to the next depth; leaf commands land at depth 2. Client
# leaf names are also recognised at the root so a client-level argument
# vector scans the same way as the full top-level one.
_COMMAND_DEPTHS: list[dict[str, int]] = [
    {"client": 1, "server": 2, **dict.fromkeys(_CLIENT_COMMANDS, 2)},
    dict.fromkeys(_CLIENT_COMMANDS, 2),
]
_LEAF_DEPTH = 2


def _is_option_like(token: str) -> bool:
    """Return whether *token* looks like a flag rather than a value.

    A token is option-like only when it starts with ``--`` and contains
    no whitespace, mirroring the rule argparse applies to the token
    after a value-taking option. Single-token flags (known options such
    as ``--help`` or ``--no-messages`` and unknown ones alike) stay
    option-like, while a multi-word value such as ``--- Review the
    diff`` or a front-matter document starting with ``---`` is a plain
    value that the previous argparse CLI accepted.

    A token whose name before the first ``=`` is a known option (for
    example ``--cwd=my project``) is option-like even when the attached
    value contains whitespace, so a missing value cannot swallow it.

    The exact token ``-h`` is also option-like: it is the only short
    flag this CLI has ever defined (the automatic help flag), so a
    wrapper appending ``-h`` after an unset option must not turn a
    help request into a submitted job. Unknown single-dash tokens are
    not flags of this CLI and stay plain values, as does the bare
    ``-`` that ``--prompt-file`` uses for stdin.
    """
    if token in _KNOWN_SHORT_FLAGS:
        return True
    if not token.startswith("--"):
        return False
    name, separator, _value = token.partition("=")
    if separator and name in _KNOWN_OPTIONS:
        return True
    return not any(char.isspace() for char in token)


def find_missing_option_value(args: Sequence[str]) -> str | None:
    """Find a value-taking option whose value is a following flag.

    Typer/Click consumes the next token as the value even when it is a
    recognized flag (for example ``--idempotency-key --no-messages``),
    which can silently submit work with a mangled value. An explicit
    ``--option=value`` token is never matched here, so literal values
    such as ``--prompt=--help`` and ``--prompt=-h`` stay valid, as does
    ``--prompt-file -``
    and any multi-word value starting with ``--`` (see
    :func:`_is_option_like`), except a known ``--name=value`` option
    whose attached value contains whitespace.

    A ``--`` terminator ends option parsing only for the current command
    group: at the root or client group the following subcommand resumes
    normal option parsing, so validation continues in the child. At a
    leaf command ``--`` ends the scan entirely, preserving positionals
    such as ``job-status -- --help``.

    Args:
        args: Argument vector to scan (excluding the program name).

    Returns:
        The first option missing its value, or ``None`` when every
            value-taking option is followed by a plain value.
    """
    depth = 0
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            if depth == _LEAF_DEPTH:
                break
            index += 1
            continue
        if arg in _VALUE_OPTIONS:
            if index + 1 >= len(args) or _is_option_like(args[index + 1]):
                return arg
            index += 2
            continue
        if depth < _LEAF_DEPTH and not arg.startswith("-"):
            depth = _COMMAND_DEPTHS[depth].get(arg, depth)
        index += 1
    return None


class ClientError(Exception):
    """Raised on client configuration, validation, or transport failures."""


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Raw HTTP status and response payload."""

    status: int
    body: bytes

    def json(self) -> object:
        """Decode the response body as JSON.

        Returns:
            The decoded JSON value.

        Raises:
            ClientError: If the body is not valid UTF-8 JSON.
        """
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            msg = f"invalid JSON response: {exc}"
            raise ClientError(msg) from exc


@dataclass(frozen=True, slots=True)
class _GlobalOptions:
    base_url: str | None = None
    api_key: str | None = None
    env_file: Path | None = None
    timeout: float | None = None
    out_file: Path | None = None
    max_stdout_chars: int = DEFAULT_STDOUT_CHARS


@dataclass(frozen=True, slots=True)
class _Context:
    base_url: str
    api_key: str | None
    workspace_root: str | None
    timeout: float


@dataclass(frozen=True, slots=True)
class _TurnOptions:
    agent: Agent
    prompt: str | None
    prompt_file: str | None
    cwd: str | None
    repo: str | None
    workspace_root: str | None
    model: str | None
    effort: str | None
    max_turns: int | None
    permission_mode: str | None
    allowed_tool: list[str] | None
    fast_mode: bool
    no_sandbox: bool
    codex_sandbox: CodexSandbox | None
    network_access: bool
    service_tier: ServiceTier | None
    timeout_seconds: float | None
    no_messages: bool


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a simple ``KEY=VALUE`` environment file.

    Blank lines and lines starting with ``#`` are ignored. Matching single or
    double quotes around values are stripped.

    Args:
        path: Path to the environment file.

    Returns:
        Mapping of parsed variable names to values.

    Raises:
        ClientError: If the file cannot be read or contains a malformed line.
    """
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        msg = f"cannot read env file {path}: {exc}"
        raise ClientError(msg) from exc

    values: dict[str, str] = {}
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            msg = f"malformed env file {path}:{line_no}: expected KEY=VALUE"
            raise ClientError(msg)
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if (
            len(value) >= _QUOTED_MIN_LEN
            and value[0] == value[-1]
            and value[0] in {"'", '"'}
        ):
            value = value[1:-1]
        values[key] = value
    return values


def resolve_repo_cwd(repo: str, workspace_root: str | None = None) -> str:
    """Convert an ``owner/name`` repository slug into a workspace path.

    Args:
        repo: Repository slug in ``owner/name`` form.
        workspace_root: Optional workspace root prefix. When omitted, returns a
            relative ``repos/<owner>__<name>`` path.

    Returns:
        Normalized working directory path for the repository.

    Raises:
        ClientError: If ``repo`` is not a valid ``owner/name`` slug.
    """
    parts = repo.split("/")
    if len(parts) != _REPO_PARTS:
        msg = f"invalid --repo {repo!r}: expected owner/name"
        raise ClientError(msg)
    owner, name = parts
    for segment in (owner, name):
        if segment in {".", ".."} or not _REPO_SEGMENT_RE.match(segment):
            msg = f"invalid --repo {repo!r}: unsafe path segment"
            raise ClientError(msg)
    relative = f"repos/{owner}__{name}"
    if workspace_root:
        return f"{workspace_root.rstrip('/')}/{relative}"
    return relative


def new_idempotency_key() -> str:
    """Generate a fresh random ``Idempotency-Key`` for one job submission.

    A new key per invocation keeps intentional re-runs of an identical
    request from replaying the retained job; callers that need retry-safe
    submission pass an explicit ``--idempotency-key`` instead.

    Returns:
        Random ASCII idempotency key prefixed with ``agsrv-``.
    """
    return f"agsrv-{uuid.uuid4().hex}"


def request_json(
    base_url: str,
    method: str,
    path: str,
    *,
    api_key: str | None = None,
    body: dict[str, object] | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> HttpResponse:
    """Send an HTTP/HTTPS request to agsrv using ``http.client``.

    Only ``http`` and ``https`` URLs are accepted.

    Args:
        base_url: Base URL of the agsrv server (e.g. ``http://127.0.0.1:8000``).
        method: HTTP method (``GET`` or ``POST``).
        path: Request path starting with ``/`` (may include a query string).
        api_key: Optional bearer token for ``Authorization``.
        body: Optional JSON request payload.
        extra_headers: Additional HTTP headers to include.
        timeout: Socket timeout in seconds.

    Returns:
        The HTTP status code and raw response body.

    Raises:
        ClientError: On invalid URL scheme/host or network/HTTP transport errors.
    """
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        msg = f"invalid base URL {base_url!r}: expected http:// or https:// URL"
        raise ClientError(msg)
    target = f"{parsed.path.rstrip('/')}{path}"
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: bytes | None = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)

    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.hostname, port=parsed.port, timeout=timeout)
    try:
        conn.request(method, target, body=payload, headers=headers)
        resp = conn.getresponse()
        return HttpResponse(status=resp.status, body=resp.read())
    except (http.client.HTTPException, OSError) as exc:
        msg = f"request {method} {path} failed: {exc}"
        raise ClientError(msg) from exc
    finally:
        conn.close()


def _validate_turn_options(
    prompt: str | None,
    prompt_file: str | None,
    cwd: str | None,
    repo: str | None,
) -> None:
    """Reject conflicting or missing turn options as Typer usage errors.

    Runs before any prompt input is read so an invocation that cannot
    succeed never blocks on stdin, and exits with status 2 like other
    usage errors instead of the request-failure status 1.

    Raises:
        typer.BadParameter: If prompt options conflict or are missing,
            or if ``cwd`` and ``repo`` are both given.
    """
    if prompt is not None and prompt_file is not None:
        msg = "--prompt and --prompt-file are mutually exclusive"
        raise typer.BadParameter(msg)
    if prompt is None and prompt_file is None:
        msg = "one of --prompt or --prompt-file is required"
        raise typer.BadParameter(msg)
    if cwd is not None and repo is not None:
        msg = "--cwd and --repo are mutually exclusive"
        raise typer.BadParameter(msg)


def _read_prompt(prompt: str | None, prompt_file: str | None) -> str:
    if prompt is not None:
        text = prompt
    elif prompt_file == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(cast("str", prompt_file)).read_text(encoding="utf-8")
        except OSError as exc:
            msg = f"cannot read prompt file {prompt_file}: {exc}"
            raise ClientError(msg) from exc
    if not text:
        msg = "prompt must not be empty"
        raise ClientError(msg)
    return text


def _resolve_cwd(opts: _TurnOptions, workspace_root: str | None) -> str | None:
    if opts.repo:
        return resolve_repo_cwd(opts.repo, workspace_root)
    return opts.cwd


def _build_turn_body(
    opts: _TurnOptions, workspace_root: str | None
) -> dict[str, object]:
    agent = opts.agent.value
    body: dict[str, object] = {
        "agent": agent,
        "prompt": _read_prompt(opts.prompt, opts.prompt_file),
    }
    if opts.model:
        body["model"] = opts.model
    cwd = _resolve_cwd(opts, workspace_root)
    if cwd:
        body["cwd"] = cwd
    if opts.timeout_seconds is not None:
        body["timeout_seconds"] = opts.timeout_seconds
    if opts.no_messages:
        body["include_messages"] = False
    if opts.effort and opts.agent in {Agent.CLAUDE, Agent.CODEX, Agent.MUSE}:
        body["effort"] = opts.effort
    if opts.no_sandbox and opts.agent in {Agent.CLAUDE, Agent.MUSE, Agent.AGY}:
        body["sandbox"] = False
    if opts.agent is Agent.CLAUDE:
        _apply_claude_args(body, opts)
    elif opts.agent is Agent.CODEX:
        _apply_codex_args(body, opts)
    return body


def _apply_claude_args(body: dict[str, object], opts: _TurnOptions) -> None:
    if opts.max_turns is not None:
        body["max_turns"] = opts.max_turns
    if opts.permission_mode:
        body["permission_mode"] = opts.permission_mode
    if opts.allowed_tool:
        body["allowed_tools"] = list(opts.allowed_tool)
    if opts.fast_mode:
        body["fast_mode"] = True


def _apply_codex_args(body: dict[str, object], opts: _TurnOptions) -> None:
    options: dict[str, object] = {}
    if opts.codex_sandbox:
        options["sandbox"] = opts.codex_sandbox.value
    if opts.network_access:
        options["network_access"] = True
    if opts.service_tier:
        options["service_tier"] = opts.service_tier.value
    if options:
        body["options"] = options


def _format_response(
    resp: HttpResponse, *, out_file: Path | None, max_stdout_chars: int
) -> str:
    raw_text = resp.body.decode("utf-8", errors="replace")
    try:
        formatted = json.dumps(json.loads(raw_text), indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        formatted = raw_text
    if out_file is not None:
        try:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(formatted + "\n", encoding="utf-8")
        except OSError as exc:
            msg = f"cannot write output file {out_file}: {exc}"
            raise ClientError(msg) from exc
    preview = formatted
    if max_stdout_chars > 0 and len(preview) > max_stdout_chars:
        preview = f"{preview[:max_stdout_chars]}\n... [truncated]"
    return f"HTTP {resp.status}\n{preview}"


def wait_for_job(
    base_url: str,
    job_id: str,
    *,
    api_key: str | None,
    timeout: float,
    poll_interval: float,
    wait_timeout: float,
) -> tuple[HttpResponse, str | None]:
    """Poll ``GET /v1/jobs/{job_id}`` until a terminal status or deadline.

    Args:
        base_url: Base URL of the agsrv server.
        job_id: Identifier of the job to poll.
        api_key: Optional bearer token.
        timeout: Per-request HTTP timeout in seconds.
        poll_interval: Seconds to wait between polls.
        wait_timeout: Maximum total wait time in seconds.

    Returns:
        Tuple of the last :class:`HttpResponse` and the terminal job status (or
        ``None`` on HTTP error or wait timeout).
    """
    deadline = _monotonic() + wait_timeout
    encoded_id = quote(job_id, safe="")
    last_resp: HttpResponse | None = None
    while True:
        remaining = deadline - _monotonic()
        if remaining <= 0 and last_resp is not None:
            return last_resp, None
        request_timeout = timeout if remaining <= 0 else min(timeout, remaining)
        resp = request_json(
            base_url,
            "GET",
            f"/v1/jobs/{encoded_id}",
            api_key=api_key,
            timeout=request_timeout,
        )
        last_resp = resp
        if resp.status >= HTTP_ERROR_MIN:
            return resp, None
        data = resp.json()
        status = (
            cast("dict[str, object]", data).get("status")
            if isinstance(data, dict)
            else None
        )
        if _monotonic() > deadline:
            return resp, None
        if isinstance(status, str) and status in TERMINAL_STATUSES:
            return resp, status
        remaining = deadline - _monotonic()
        if remaining <= 0:
            return resp, None
        _sleep(min(poll_interval, remaining))


def _resolve_context(
    opts: _GlobalOptions,
    *,
    command: str,
    workspace_root: str | None = None,
) -> _Context:
    env_file = opts.env_file or (
        Path(env_path) if (env_path := os.environ.get("AGSRV_ENV_FILE")) else None
    )
    file_vars = load_env_file(env_file) if env_file else {}
    base_url = (
        opts.base_url
        or os.environ.get("AGSRV_BASE_URL")
        or file_vars.get("AGSRV_BASE_URL")
        or DEFAULT_BASE_URL
    )
    api_key = (
        opts.api_key
        or os.environ.get("AGSRV_API_KEY")
        or file_vars.get("AGSRV_API_KEY")
    )
    resolved_workspace_root = (
        workspace_root
        or os.environ.get("AGSRV_WORKSPACE_ROOT")
        or file_vars.get("AGSRV_WORKSPACE_ROOT")
    )
    default_timeout = DEFAULT_QUERY_TIMEOUT if command == "query" else DEFAULT_TIMEOUT
    timeout = opts.timeout if opts.timeout is not None else default_timeout
    return _Context(
        base_url=base_url,
        api_key=api_key,
        workspace_root=resolved_workspace_root,
        timeout=timeout,
    )


def _execute(
    ctx: typer.Context,
    command: str,
    action: Callable[[_Context], tuple[HttpResponse, bool]],
    *,
    workspace_root: str | None = None,
) -> None:
    opts = cast("_GlobalOptions", ctx.obj)
    try:
        resolved = _resolve_context(
            opts, command=command, workspace_root=workspace_root
        )
        resp, ok = action(resolved)
        output = _format_response(
            resp, out_file=opts.out_file, max_stdout_chars=opts.max_stdout_chars
        )
    except ClientError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(output)
    if not ok:
        raise typer.Exit(code=1)


@app.callback()
def _callback(
    ctx: typer.Context,
    base_url: Annotated[
        str | None,
        typer.Option(
            "--base-url",
            help=f"agsrv base URL (default: AGSRV_BASE_URL or {DEFAULT_BASE_URL}).",
        ),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            help="Bearer token (default: AGSRV_API_KEY). Discouraged: other "
            "local users can read process arguments; prefer AGSRV_API_KEY or "
            "--env-file.",
        ),
    ] = None,
    env_file: Annotated[
        Path | None,
        typer.Option(
            "--env-file",
            help="Optional KEY=VALUE file for AGSRV_BASE_URL / AGSRV_API_KEY "
            "(default: AGSRV_ENV_FILE).",
        ),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="HTTP socket timeout in seconds."),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            "--out-file", help="Write the full formatted response to this path."
        ),
    ] = None,
    max_stdout_chars: Annotated[
        int,
        typer.Option(
            "--max-stdout-chars",
            help="Truncate stdout response preview to N characters (0 for unlimited).",
        ),
    ] = DEFAULT_STDOUT_CHARS,
) -> None:
    """Configure shared client options."""
    if api_key is not None:
        typer.echo(
            "warning: --api-key exposes the key in the process list and shell "
            "history; use AGSRV_API_KEY or --env-file instead",
            err=True,
        )
    ctx.obj = _GlobalOptions(
        base_url=base_url,
        api_key=api_key,
        env_file=env_file,
        timeout=timeout,
        out_file=out_file,
        max_stdout_chars=max_stdout_chars,
    )


@app.command("health")
def cmd_health(ctx: typer.Context) -> None:
    """Check GET /health."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        resp = request_json(
            resolved.base_url, "GET", "/health", timeout=resolved.timeout
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "health", _run)


@app.command("info")
def cmd_info(ctx: typer.Context) -> None:
    """Fetch GET /v1/info."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        resp = request_json(
            resolved.base_url,
            "GET",
            "/v1/info",
            api_key=resolved.api_key,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "info", _run)


@app.command("activity")
def cmd_activity(ctx: typer.Context) -> None:
    """Fetch GET /v1/activity."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        resp = request_json(
            resolved.base_url,
            "GET",
            "/v1/activity",
            api_key=resolved.api_key,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "activity", _run)


@app.command("agents")
def cmd_agents(ctx: typer.Context) -> None:
    """Fetch GET /v1/agents."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        resp = request_json(
            resolved.base_url,
            "GET",
            "/v1/agents",
            api_key=resolved.api_key,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "agents", _run)


@app.command("rate-limits")
def cmd_rate_limits(
    ctx: typer.Context,
    agent: Annotated[Agent, typer.Argument(help="Agent name.")],
) -> None:
    """Fetch GET /v1/agents/<agent>/rate-limits."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        resp = request_json(
            resolved.base_url,
            "GET",
            f"/v1/agents/{agent.value}/rate-limits",
            api_key=resolved.api_key,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "rate-limits", _run)


@app.command("query")
def cmd_query(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    ctx: typer.Context,
    agent: Annotated[Agent, typer.Option("--agent", help="Target agent backend.")],
    prompt: Annotated[str | None, typer.Option("--prompt", help="Prompt text.")] = None,
    prompt_file: Annotated[
        str | None,
        typer.Option(
            "--prompt-file", help="Path to a UTF-8 prompt file, or '-' for stdin."
        ),
    ] = None,
    cwd: Annotated[
        str | None,
        typer.Option(
            "--cwd", help="Working directory (relative to server workspace root)."
        ),
    ] = None,
    repo: Annotated[
        str | None,
        typer.Option(
            "--repo",
            help="Repository slug (owner/name), mapped to repos/<owner>__<name>.",
        ),
    ] = None,
    workspace_root: Annotated[
        str | None,
        typer.Option(
            "--workspace-root",
            help="Optional workspace root prefix used with --repo "
            "(defaults to AGSRV_WORKSPACE_ROOT when set).",
        ),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Override agent model.")
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option("--effort", help="Reasoning effort level (claude/codex/muse)."),
    ] = None,
    max_turns: Annotated[
        int | None,
        typer.Option("--max-turns", help="Maximum turns for Claude requests."),
    ] = None,
    permission_mode: Annotated[
        str | None,
        typer.Option("--permission-mode", help="Permission mode for Claude requests."),
    ] = None,
    allowed_tool: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-tool", help="Auto-approved tool name for Claude (repeatable)."
        ),
    ] = None,
    fast_mode: Annotated[
        bool, typer.Option("--fast-mode", help="Enable Claude fast mode.")
    ] = False,
    no_sandbox: Annotated[
        bool,
        typer.Option(
            "--no-sandbox",
            help="Request sandbox=false (claude/muse/agy; requires server opt-in).",
        ),
    ] = False,
    codex_sandbox: Annotated[
        CodexSandbox | None,
        typer.Option("--codex-sandbox", help="Codex sandbox mode."),
    ] = None,
    network_access: Annotated[
        bool,
        typer.Option("--network-access", help="Enable Codex sandbox network access."),
    ] = False,
    service_tier: Annotated[
        ServiceTier | None,
        typer.Option("--service-tier", help="Codex service tier."),
    ] = None,
    timeout_seconds: Annotated[
        float | None,
        typer.Option(
            "--timeout-seconds",
            help="Per-turn timeout_seconds passed in the request body.",
        ),
    ] = None,
    no_messages: Annotated[
        bool,
        typer.Option(
            "--no-messages",
            help="Set include_messages=false to omit transcript messages.",
        ),
    ] = False,
) -> None:
    """Run a synchronous POST /v1/query turn."""
    _validate_turn_options(prompt, prompt_file, cwd, repo)
    turn_opts = _TurnOptions(
        agent=agent,
        prompt=prompt,
        prompt_file=prompt_file,
        cwd=cwd,
        repo=repo,
        workspace_root=workspace_root,
        model=model,
        effort=effort,
        max_turns=max_turns,
        permission_mode=permission_mode,
        allowed_tool=allowed_tool,
        fast_mode=fast_mode,
        no_sandbox=no_sandbox,
        codex_sandbox=codex_sandbox,
        network_access=network_access,
        service_tier=service_tier,
        timeout_seconds=timeout_seconds,
        no_messages=no_messages,
    )

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        body = _build_turn_body(turn_opts, resolved.workspace_root)
        resp = request_json(
            resolved.base_url,
            "POST",
            "/v1/query",
            api_key=resolved.api_key,
            body=body,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "query", _run, workspace_root=workspace_root)


@app.command("job")
def cmd_job(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    ctx: typer.Context,
    agent: Annotated[Agent, typer.Option("--agent", help="Target agent backend.")],
    prompt: Annotated[str | None, typer.Option("--prompt", help="Prompt text.")] = None,
    prompt_file: Annotated[
        str | None,
        typer.Option(
            "--prompt-file", help="Path to a UTF-8 prompt file, or '-' for stdin."
        ),
    ] = None,
    cwd: Annotated[
        str | None,
        typer.Option(
            "--cwd", help="Working directory (relative to server workspace root)."
        ),
    ] = None,
    repo: Annotated[
        str | None,
        typer.Option(
            "--repo",
            help="Repository slug (owner/name), mapped to repos/<owner>__<name>.",
        ),
    ] = None,
    workspace_root: Annotated[
        str | None,
        typer.Option(
            "--workspace-root",
            help="Optional workspace root prefix used with --repo "
            "(defaults to AGSRV_WORKSPACE_ROOT when set).",
        ),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="Override agent model.")
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option("--effort", help="Reasoning effort level (claude/codex/muse)."),
    ] = None,
    max_turns: Annotated[
        int | None,
        typer.Option("--max-turns", help="Maximum turns for Claude requests."),
    ] = None,
    permission_mode: Annotated[
        str | None,
        typer.Option("--permission-mode", help="Permission mode for Claude requests."),
    ] = None,
    allowed_tool: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-tool", help="Auto-approved tool name for Claude (repeatable)."
        ),
    ] = None,
    fast_mode: Annotated[
        bool, typer.Option("--fast-mode", help="Enable Claude fast mode.")
    ] = False,
    no_sandbox: Annotated[
        bool,
        typer.Option(
            "--no-sandbox",
            help="Request sandbox=false (claude/muse/agy; requires server opt-in).",
        ),
    ] = False,
    codex_sandbox: Annotated[
        CodexSandbox | None,
        typer.Option("--codex-sandbox", help="Codex sandbox mode."),
    ] = None,
    network_access: Annotated[
        bool,
        typer.Option("--network-access", help="Enable Codex sandbox network access."),
    ] = False,
    service_tier: Annotated[
        ServiceTier | None,
        typer.Option("--service-tier", help="Codex service tier."),
    ] = None,
    timeout_seconds: Annotated[
        float | None,
        typer.Option(
            "--timeout-seconds",
            help="Per-turn timeout_seconds passed in the request body.",
        ),
    ] = None,
    no_messages: Annotated[
        bool,
        typer.Option(
            "--no-messages",
            help="Set include_messages=false to omit transcript messages.",
        ),
    ] = False,
    idempotency_key: Annotated[
        str | None,
        typer.Option(
            "--idempotency-key",
            help="Explicit Idempotency-Key header (defaults to a fresh random key "
            "per invocation, echoed to stderr).",
        ),
    ] = None,
) -> None:
    """Submit an asynchronous POST /v1/jobs job."""
    _validate_turn_options(prompt, prompt_file, cwd, repo)
    turn_opts = _TurnOptions(
        agent=agent,
        prompt=prompt,
        prompt_file=prompt_file,
        cwd=cwd,
        repo=repo,
        workspace_root=workspace_root,
        model=model,
        effort=effort,
        max_turns=max_turns,
        permission_mode=permission_mode,
        allowed_tool=allowed_tool,
        fast_mode=fast_mode,
        no_sandbox=no_sandbox,
        codex_sandbox=codex_sandbox,
        network_access=network_access,
        service_tier=service_tier,
        timeout_seconds=timeout_seconds,
        no_messages=no_messages,
    )

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        body = _build_turn_body(turn_opts, resolved.workspace_root)
        key = idempotency_key or new_idempotency_key()
        if not idempotency_key:
            typer.echo(f"Idempotency-Key: {key}", err=True)
        resp = request_json(
            resolved.base_url,
            "POST",
            "/v1/jobs",
            api_key=resolved.api_key,
            body=body,
            extra_headers={"Idempotency-Key": key},
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "job", _run, workspace_root=workspace_root)


@app.command("jobs")
def cmd_jobs(
    ctx: typer.Context,
    status: Annotated[
        JobStatus | None, typer.Option("--status", help="Filter by job status.")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Maximum number of jobs to return.")
    ] = None,
) -> None:
    """List jobs via GET /v1/jobs."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        params: dict[str, str] = {}
        if status:
            params["status"] = status.value
        if limit is not None:
            params["limit"] = str(limit)
        qs = f"?{urlencode(params)}" if params else ""
        resp = request_json(
            resolved.base_url,
            "GET",
            f"/v1/jobs{qs}",
            api_key=resolved.api_key,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "jobs", _run)


@app.command("job-status")
def cmd_job_status(
    ctx: typer.Context,
    job_id: Annotated[str, typer.Argument(help="Job identifier.")],
) -> None:
    """Fetch GET /v1/jobs/<job_id>."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        encoded = quote(job_id, safe="")
        resp = request_json(
            resolved.base_url,
            "GET",
            f"/v1/jobs/{encoded}",
            api_key=resolved.api_key,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "job-status", _run)


@app.command("job-wait")
def cmd_job_wait(
    ctx: typer.Context,
    job_id: Annotated[str, typer.Argument(help="Job identifier.")],
    poll_interval: Annotated[
        float, typer.Option("--poll-interval", help="Seconds between status polls.")
    ] = DEFAULT_POLL_INTERVAL,
    wait_timeout: Annotated[
        float, typer.Option("--wait-timeout", help="Maximum total seconds to wait.")
    ] = DEFAULT_WAIT_TIMEOUT,
) -> None:
    """Poll GET /v1/jobs/<job_id> until done."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        resp, terminal = wait_for_job(
            resolved.base_url,
            job_id,
            api_key=resolved.api_key,
            timeout=resolved.timeout,
            poll_interval=poll_interval,
            wait_timeout=wait_timeout,
        )
        return resp, terminal == JobStatus.SUCCEEDED.value

    _execute(ctx, "job-wait", _run)


@app.command("job-cancel")
def cmd_job_cancel(
    ctx: typer.Context,
    job_id: Annotated[str, typer.Argument(help="Job identifier.")],
) -> None:
    """Cancel a job via POST /v1/jobs/<job_id>/cancel."""

    def _run(resolved: _Context) -> tuple[HttpResponse, bool]:
        encoded = quote(job_id, safe="")
        resp = request_json(
            resolved.base_url,
            "POST",
            f"/v1/jobs/{encoded}/cancel",
            api_key=resolved.api_key,
            timeout=resolved.timeout,
        )
        return resp, resp.status < HTTP_ERROR_MIN

    _execute(ctx, "job-cancel", _run)
