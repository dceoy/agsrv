"""Stdlib-only HTTP client CLI for agsrv."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.parse import quote, urlencode, urlsplit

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
AGENTS = ("claude", "codex", "muse", "agy")
JOB_STATUSES = (
    "queued",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "interrupted",
)
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "interrupted"})
_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_sleep = time.sleep
_monotonic = time.monotonic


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


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None:
        prompt = str(args.prompt)
    elif args.prompt_file == "-":
        prompt = sys.stdin.read()
    else:
        try:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        except OSError as exc:
            msg = f"cannot read prompt file {args.prompt_file}: {exc}"
            raise ClientError(msg) from exc
    if not prompt:
        msg = "prompt must not be empty"
        raise ClientError(msg)
    return prompt


def _build_turn_body(
    args: argparse.Namespace, workspace_root: str | None
) -> dict[str, object]:
    agent: str = args.agent
    body: dict[str, object] = {
        "agent": agent,
        "prompt": _read_prompt(args),
    }
    if args.model:
        body["model"] = args.model
    if args.repo:
        body["cwd"] = resolve_repo_cwd(args.repo, workspace_root)
    elif args.cwd:
        body["cwd"] = args.cwd
    if args.timeout_seconds is not None:
        body["timeout_seconds"] = args.timeout_seconds
    if args.no_messages:
        body["include_messages"] = False
    if args.effort and agent in {"claude", "codex", "muse"}:
        body["effort"] = args.effort
    if args.no_sandbox and agent in {"claude", "muse", "agy"}:
        body["sandbox"] = False
    if agent == "claude":
        _apply_claude_args(body, args)
    elif agent == "codex":
        _apply_codex_args(body, args)
    return body


def _apply_claude_args(body: dict[str, object], args: argparse.Namespace) -> None:
    if args.max_turns is not None:
        body["max_turns"] = args.max_turns
    if args.permission_mode:
        body["permission_mode"] = args.permission_mode
    if args.allowed_tool:
        body["allowed_tools"] = list(args.allowed_tool)
    if args.fast_mode:
        body["fast_mode"] = True


def _apply_codex_args(body: dict[str, object], args: argparse.Namespace) -> None:
    options: dict[str, object] = {}
    if args.codex_sandbox:
        options["sandbox"] = args.codex_sandbox
    if args.network_access:
        options["network_access"] = True
    if args.service_tier:
        options["service_tier"] = args.service_tier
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


def _add_turn_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agent", required=True, choices=AGENTS, help="Target agent backend."
    )
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="Prompt text.")
    prompt_group.add_argument(
        "--prompt-file", help="Path to a UTF-8 prompt file, or '-' for stdin."
    )
    cwd_group = parser.add_mutually_exclusive_group()
    cwd_group.add_argument(
        "--cwd", help="Working directory (relative to server workspace root)."
    )
    cwd_group.add_argument(
        "--repo",
        help="Repository slug (owner/name), mapped to repos/<owner>__<name>.",
    )
    parser.add_argument(
        "--workspace-root",
        help="Optional workspace root prefix used with --repo "
        "(defaults to AGSRV_WORKSPACE_ROOT when set).",
    )
    parser.add_argument("--model", help="Override agent model.")
    parser.add_argument("--effort", help="Reasoning effort level (claude/codex/muse).")
    parser.add_argument(
        "--max-turns", type=int, help="Maximum turns for Claude requests."
    )
    parser.add_argument(
        "--permission-mode", help="Permission mode for Claude requests."
    )
    parser.add_argument(
        "--allowed-tool",
        action="append",
        help="Auto-approved tool name for Claude (repeatable).",
    )
    parser.add_argument(
        "--fast-mode", action="store_true", help="Enable Claude fast mode."
    )
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Request sandbox=false (claude/muse/agy; requires server opt-in).",
    )
    parser.add_argument(
        "--codex-sandbox",
        choices=("read-only", "workspace-write"),
        help="Codex sandbox mode.",
    )
    parser.add_argument(
        "--network-access",
        action="store_true",
        help="Enable Codex sandbox network access.",
    )
    parser.add_argument(
        "--service-tier",
        choices=("fast", "priority", "flex", "ultrafast", "default"),
        help="Codex service tier.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        help="Per-turn timeout_seconds passed in the request body.",
    )
    parser.add_argument(
        "--no-messages",
        action="store_true",
        help="Set include_messages=false to omit transcript messages.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``agsrv-client``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="agsrv-client",
        description="Stdlib-only HTTP client for agsrv.",
    )
    parser.add_argument(
        "--base-url",
        help=f"agsrv base URL (default: AGSRV_BASE_URL or {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--api-key",
        help="Bearer token (default: AGSRV_API_KEY).",
    )
    parser.add_argument(
        "--env-file",
        help="Optional KEY=VALUE file for AGSRV_BASE_URL / AGSRV_API_KEY "
        "(default: AGSRV_ENV_FILE).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="HTTP socket timeout in seconds.",
    )
    parser.add_argument(
        "--out-file",
        help="Write the full formatted response to this path.",
    )
    parser.add_argument(
        "--max-stdout-chars",
        type=int,
        default=DEFAULT_STDOUT_CHARS,
        help="Truncate stdout response preview to N characters (0 for unlimited).",
    )

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="Check GET /health.")
    sub.add_parser("info", help="Fetch GET /v1/info.")
    sub.add_parser("agents", help="Fetch GET /v1/agents.")

    rl = sub.add_parser("rate-limits", help="Fetch GET /v1/agents/<agent>/rate-limits.")
    rl.add_argument("agent", choices=AGENTS, help="Agent name.")

    query = sub.add_parser("query", help="Run a synchronous POST /v1/query turn.")
    _add_turn_arguments(query)

    job = sub.add_parser("job", help="Submit an asynchronous POST /v1/jobs job.")
    _add_turn_arguments(job)
    job.add_argument(
        "--idempotency-key",
        help="Explicit Idempotency-Key header (defaults to a fresh random key "
        "per invocation, echoed to stderr).",
    )

    jobs = sub.add_parser("jobs", help="List jobs via GET /v1/jobs.")
    jobs.add_argument("--status", choices=JOB_STATUSES, help="Filter by job status.")
    jobs.add_argument("--limit", type=int, help="Maximum number of jobs to return.")

    status_cmd = sub.add_parser("job-status", help="Fetch GET /v1/jobs/<job_id>.")
    status_cmd.add_argument("job_id", help="Job identifier.")

    wait_cmd = sub.add_parser("job-wait", help="Poll GET /v1/jobs/<job_id> until done.")
    wait_cmd.add_argument("job_id", help="Job identifier.")
    wait_cmd.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL,
        help="Seconds between status polls.",
    )
    wait_cmd.add_argument(
        "--wait-timeout",
        type=float,
        default=DEFAULT_WAIT_TIMEOUT,
        help="Maximum total seconds to wait.",
    )

    cancel = sub.add_parser(
        "job-cancel", help="Cancel a job via POST /v1/jobs/<job_id>/cancel."
    )
    cancel.add_argument("job_id", help="Job identifier.")
    return parser


@dataclass(frozen=True, slots=True)
class _Context:
    base_url: str
    api_key: str | None
    workspace_root: str | None
    timeout: float


def _resolve_context(args: argparse.Namespace) -> _Context:
    env_file = args.env_file or os.environ.get("AGSRV_ENV_FILE")
    file_vars = load_env_file(Path(env_file)) if env_file else {}
    base_url = (
        args.base_url
        or os.environ.get("AGSRV_BASE_URL")
        or file_vars.get("AGSRV_BASE_URL")
        or DEFAULT_BASE_URL
    )
    api_key = (
        args.api_key
        or os.environ.get("AGSRV_API_KEY")
        or file_vars.get("AGSRV_API_KEY")
    )
    workspace_root = (
        getattr(args, "workspace_root", None)
        or os.environ.get("AGSRV_WORKSPACE_ROOT")
        or file_vars.get("AGSRV_WORKSPACE_ROOT")
    )
    default_timeout = (
        DEFAULT_QUERY_TIMEOUT if args.command == "query" else DEFAULT_TIMEOUT
    )
    timeout = args.timeout if args.timeout is not None else default_timeout
    return _Context(
        base_url=base_url,
        api_key=api_key,
        workspace_root=workspace_root,
        timeout=timeout,
    )


def _cmd_health(_args: argparse.Namespace, ctx: _Context) -> tuple[HttpResponse, bool]:
    resp = request_json(ctx.base_url, "GET", "/health", timeout=ctx.timeout)
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_info(_args: argparse.Namespace, ctx: _Context) -> tuple[HttpResponse, bool]:
    resp = request_json(
        ctx.base_url, "GET", "/v1/info", api_key=ctx.api_key, timeout=ctx.timeout
    )
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_agents(_args: argparse.Namespace, ctx: _Context) -> tuple[HttpResponse, bool]:
    resp = request_json(
        ctx.base_url, "GET", "/v1/agents", api_key=ctx.api_key, timeout=ctx.timeout
    )
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_rate_limits(
    args: argparse.Namespace, ctx: _Context
) -> tuple[HttpResponse, bool]:
    resp = request_json(
        ctx.base_url,
        "GET",
        f"/v1/agents/{args.agent}/rate-limits",
        api_key=ctx.api_key,
        timeout=ctx.timeout,
    )
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_query(args: argparse.Namespace, ctx: _Context) -> tuple[HttpResponse, bool]:
    body = _build_turn_body(args, ctx.workspace_root)
    resp = request_json(
        ctx.base_url,
        "POST",
        "/v1/query",
        api_key=ctx.api_key,
        body=body,
        timeout=ctx.timeout,
    )
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_job(args: argparse.Namespace, ctx: _Context) -> tuple[HttpResponse, bool]:
    body = _build_turn_body(args, ctx.workspace_root)
    key = args.idempotency_key or new_idempotency_key()
    if not args.idempotency_key:
        sys.stderr.write(f"Idempotency-Key: {key}\n")
    resp = request_json(
        ctx.base_url,
        "POST",
        "/v1/jobs",
        api_key=ctx.api_key,
        body=body,
        extra_headers={"Idempotency-Key": key},
        timeout=ctx.timeout,
    )
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_jobs(args: argparse.Namespace, ctx: _Context) -> tuple[HttpResponse, bool]:
    params: dict[str, str] = {}
    if args.status:
        params["status"] = args.status
    if args.limit is not None:
        params["limit"] = str(args.limit)
    qs = f"?{urlencode(params)}" if params else ""
    resp = request_json(
        ctx.base_url, "GET", f"/v1/jobs{qs}", api_key=ctx.api_key, timeout=ctx.timeout
    )
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_job_status(
    args: argparse.Namespace, ctx: _Context
) -> tuple[HttpResponse, bool]:
    encoded = quote(args.job_id, safe="")
    resp = request_json(
        ctx.base_url,
        "GET",
        f"/v1/jobs/{encoded}",
        api_key=ctx.api_key,
        timeout=ctx.timeout,
    )
    return resp, resp.status < HTTP_ERROR_MIN


def _cmd_job_wait(args: argparse.Namespace, ctx: _Context) -> tuple[HttpResponse, bool]:
    resp, terminal = wait_for_job(
        ctx.base_url,
        args.job_id,
        api_key=ctx.api_key,
        timeout=ctx.timeout,
        poll_interval=args.poll_interval,
        wait_timeout=args.wait_timeout,
    )
    return resp, terminal == "succeeded"


def _cmd_job_cancel(
    args: argparse.Namespace, ctx: _Context
) -> tuple[HttpResponse, bool]:
    encoded = quote(args.job_id, safe="")
    resp = request_json(
        ctx.base_url,
        "POST",
        f"/v1/jobs/{encoded}/cancel",
        api_key=ctx.api_key,
        timeout=ctx.timeout,
    )
    return resp, resp.status < HTTP_ERROR_MIN


_HANDLERS: dict[
    str, Callable[[argparse.Namespace, _Context], tuple[HttpResponse, bool]]
] = {
    "health": _cmd_health,
    "info": _cmd_info,
    "agents": _cmd_agents,
    "rate-limits": _cmd_rate_limits,
    "query": _cmd_query,
    "job": _cmd_job,
    "jobs": _cmd_jobs,
    "job-status": _cmd_job_status,
    "job-wait": _cmd_job_wait,
    "job-cancel": _cmd_job_cancel,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``agsrv-client`` CLI.

    Args:
        argv: Optional argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success, ``1`` on HTTP or client error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        ctx = _resolve_context(args)
        resp, ok = _HANDLERS[args.command](args, ctx)
        out_file = Path(args.out_file) if args.out_file else None
        output = _format_response(
            resp, out_file=out_file, max_stdout_chars=args.max_stdout_chars
        )
    except ClientError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(output + "\n")
    return 0 if ok else 1
