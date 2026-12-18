"""Tests for the Typer agsrv.client CLI."""

from __future__ import annotations

import http.client
import io
import json
import re
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from agsrv import cli, client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class _RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


class _StubServer:
    """In-process stub HTTP server for testing agsrv.client end-to-end."""

    def __init__(self) -> None:
        self.requests: list[_RecordedRequest] = []
        self.responses: list[tuple[int, bytes, str]] = []
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                server_ref.requests.append(
                    _RecordedRequest(
                        self.command,
                        self.path,
                        {k.lower(): v for k, v in self.headers.items()},
                        raw,
                    )
                )
                status, body, content_type = (
                    server_ref.responses.pop(0)
                    if server_ref.responses
                    else (200, b'{"ok": true}', "application/json")
                )
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._handle()

            def do_POST(self) -> None:
                self._handle()

            def log_message(
                self,
                format: str,  # ruff: ignore[builtin-parameter-shadowing]
                *args: object,
            ) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"

    def enqueue(
        self,
        status: int,
        payload: object,
        *,
        content_type: str = "application/json",
    ) -> None:
        raw = (
            payload.encode("utf-8")
            if isinstance(payload, str)
            else json.dumps(payload).encode("utf-8")
        )
        self.responses.append((status, raw, content_type))

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def stub_server() -> Iterator[_StubServer]:
    """Start and tear down a local stub HTTP server.

    Yields:
        Running stub server instance.
    """
    server = _StubServer()
    try:
        yield server
    finally:
        server.close()


def _run_client(args: list[str]) -> int:
    """Invoke ``agsrv client <args>`` via the top-level CLI entry point."""
    return cli.main(["client", *args])


def test_http_response_json_valid_and_invalid() -> None:
    """HttpResponse.json decodes UTF-8 JSON and raises ClientError otherwise."""
    resp = client.HttpResponse(status=200, body=b'{"a": 1}')
    assert resp.json() == {"a": 1}

    bad = client.HttpResponse(status=200, body=b"not json")
    with pytest.raises(client.ClientError, match="invalid JSON response"):
        bad.json()


def test_load_env_file_parsing_and_errors(tmp_path: Path) -> None:
    """load_env_file parses comments, quotes, and rejects malformed or missing files."""
    env_file = tmp_path / "agsrv.env"
    env_file.write_text(
        "\n# comment\n"
        "AGSRV_BASE_URL=http://127.0.0.1:8422\n"
        'AGSRV_API_KEY="secret-double"\n'
        "SINGLE='secret-single'\n"
        "SHORT=x\n"
        "MISMATCH=\"abc'\n"
        "PLAIN=ab\n",
        encoding="utf-8",
    )
    parsed = client.load_env_file(env_file)
    assert parsed == {
        "AGSRV_BASE_URL": "http://127.0.0.1:8422",
        "AGSRV_API_KEY": "secret-double",
        "SINGLE": "secret-single",
        "SHORT": "x",
        "MISMATCH": "\"abc'",
        "PLAIN": "ab",
    }

    with pytest.raises(client.ClientError, match="cannot read env file"):
        client.load_env_file(tmp_path / "missing.env")

    bad_file = tmp_path / "bad.env"
    bad_file.write_text("NO_EQUALS_HERE\n", encoding="utf-8")
    with pytest.raises(client.ClientError, match="malformed env file"):
        client.load_env_file(bad_file)


def test_resolve_repo_cwd() -> None:
    """resolve_repo_cwd maps owner/name slugs and rejects invalid segments."""
    assert client.resolve_repo_cwd("dceoy/agsrv") == "repos/dceoy__agsrv"
    assert (
        client.resolve_repo_cwd("dceoy/agsrv", "/srv/workspaces/")
        == "/srv/workspaces/repos/dceoy__agsrv"
    )
    for bad in ("noslash", "a/b/c", "../repo", "owner/..", "./repo", "bad space/repo"):
        with pytest.raises(client.ClientError, match="invalid --repo"):
            client.resolve_repo_cwd(bad)


def test_new_idempotency_key_is_fresh_random() -> None:
    """new_idempotency_key returns a distinct agsrv- key on every call."""
    k1 = client.new_idempotency_key()
    k2 = client.new_idempotency_key()
    assert k1.startswith("agsrv-")
    assert k2.startswith("agsrv-")
    assert k1 != k2


def test_request_json_scheme_validation_https_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """request_json enforces http/https, supports https, and wraps transport errors."""
    for bad_url in ("file:///etc/passwd", "ftp://example.com", "http://"):
        with pytest.raises(client.ClientError, match="invalid base URL"):
            client.request_json(bad_url, "GET", "/health")

    fake_resp = MagicMock()
    fake_resp.status = 200
    fake_resp.read.return_value = b'{"status":"ok"}'
    fake_conn = MagicMock()
    fake_conn.getresponse.return_value = fake_resp
    https_cls = MagicMock(return_value=fake_conn)
    monkeypatch.setattr(http.client, "HTTPSConnection", https_cls)

    resp = client.request_json(
        "https://agsrv.example.net/prefix/",
        "GET",
        "/health",
        api_key="tok",
    )
    assert resp.status == 200
    https_cls.assert_called_once_with(
        "agsrv.example.net", port=None, timeout=client.DEFAULT_TIMEOUT
    )
    fake_conn.request.assert_called_once_with(
        "GET",
        "/prefix/health",
        body=None,
        headers={"Accept": "application/json", "Authorization": "Bearer tok"},
    )
    fake_conn.close.assert_called_once()

    failing_conn = MagicMock()
    failing_conn.request.side_effect = OSError("connection refused")
    monkeypatch.setattr(
        http.client, "HTTPConnection", MagicMock(return_value=failing_conn)
    )
    with pytest.raises(client.ClientError, match="request GET /health failed"):
        client.request_json("http://127.0.0.1:9", "GET", "/health")
    failing_conn.close.assert_called_once()


def test_main_simple_endpoints_and_env_file(
    stub_server: _StubServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Health, info, agents, rate-limits, and --env-file work end-to-end."""
    for var in ("AGSRV_BASE_URL", "AGSRV_API_KEY", "AGSRV_ENV_FILE"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / "agsrv.env"
    env_file.write_text(
        f"AGSRV_BASE_URL={stub_server.base_url}\nAGSRV_API_KEY=from-file\n",
        encoding="utf-8",
    )

    stub_server.enqueue(200, {"status": "ok"})
    assert _run_client(["--env-file", str(env_file), "health"]) == 0
    assert "HTTP 200" in capsys.readouterr().out
    assert "authorization" not in stub_server.requests[-1].headers

    stub_server.enqueue(503, {"detail": "down"})
    assert _run_client(["--env-file", str(env_file), "health"]) == 1
    capsys.readouterr()

    stub_server.enqueue(200, {"version": "0.8.0"})
    assert _run_client(["--env-file", str(env_file), "info"]) == 0
    assert stub_server.requests[-1].path == "/v1/info"
    assert stub_server.requests[-1].headers["authorization"] == "Bearer from-file"
    capsys.readouterr()

    stub_server.enqueue(200, {"claude": {"enabled": True}})
    assert _run_client(["--env-file", str(env_file), "agents"]) == 0
    assert stub_server.requests[-1].path == "/v1/agents"
    capsys.readouterr()

    stub_server.enqueue(200, {"available": True})
    assert _run_client(["--env-file", str(env_file), "rate-limits", "claude"]) == 0
    assert stub_server.requests[-1].path == "/v1/agents/claude/rate-limits"
    capsys.readouterr()


def test_main_query_all_agents_and_prompt_sources(
    stub_server: _StubServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Query builds agent-specific payloads from --prompt, --prompt-file, and stdin."""
    monkeypatch.delenv("AGSRV_WORKSPACE_ROOT", raising=False)

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("inspect repo", encoding="utf-8")
    stub_server.enqueue(200, {"agent": "claude", "result": "ok"})
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--api-key",
        "k",
        "--timeout",
        "30",
        "query",
        "--agent",
        "claude",
        "--prompt-file",
        str(prompt_file),
        "--repo",
        "dceoy/agsrv",
        "--workspace-root",
        "/srv/ws",
        "--model",
        "claude-sonnet",
        "--effort",
        "medium",
        "--max-turns",
        "5",
        "--permission-mode",
        "default",
        "--allowed-tool",
        "Read",
        "--allowed-tool",
        "Glob",
        "--fast-mode",
        "--no-sandbox",
        "--timeout-seconds",
        "120",
        "--no-messages",
    ])
    assert rc == 0
    assert "warning: --api-key exposes the key" in capsys.readouterr().err
    sent = json.loads(stub_server.requests[-1].body.decode("utf-8"))
    assert sent == {
        "agent": "claude",
        "prompt": "inspect repo",
        "model": "claude-sonnet",
        "cwd": "/srv/ws/repos/dceoy__agsrv",
        "timeout_seconds": 120.0,
        "include_messages": False,
        "effort": "medium",
        "sandbox": False,
        "max_turns": 5,
        "permission_mode": "default",
        "allowed_tools": ["Read", "Glob"],
        "fast_mode": True,
    }

    monkeypatch.setattr("sys.stdin", io.StringIO("from stdin"))
    stub_server.enqueue(200, {"agent": "codex", "result": "ok"})
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "codex",
        "--prompt-file",
        "-",
        "--cwd",
        "myproj",
        "--effort",
        "high",
        "--codex-sandbox",
        "workspace-write",
        "--network-access",
        "--service-tier",
        "fast",
    ])
    assert rc == 0
    capsys.readouterr()
    sent = json.loads(stub_server.requests[-1].body.decode("utf-8"))
    assert sent == {
        "agent": "codex",
        "prompt": "from stdin",
        "cwd": "myproj",
        "effort": "high",
        "options": {
            "sandbox": "workspace-write",
            "network_access": True,
            "service_tier": "fast",
        },
    }

    stub_server.enqueue(200, {"agent": "codex", "result": "ok"})
    assert (
        _run_client([
            "--base-url",
            stub_server.base_url,
            "query",
            "--agent",
            "codex",
            "--prompt",
            "minimal codex",
        ])
        == 0
    )
    assert "options" not in json.loads(stub_server.requests[-1].body.decode("utf-8"))

    stub_server.enqueue(200, {"agent": "claude", "result": "ok"})
    assert (
        _run_client([
            "--base-url",
            stub_server.base_url,
            "query",
            "--agent",
            "claude",
            "--prompt",
            "minimal claude",
        ])
        == 0
    )

    stub_server.enqueue(200, {"agent": "muse", "result": "ok"})
    assert (
        _run_client([
            "--base-url",
            stub_server.base_url,
            "query",
            "--agent",
            "muse",
            "--prompt",
            "hello",
            "--effort",
            "low",
            "--no-sandbox",
        ])
        == 0
    )
    sent = json.loads(stub_server.requests[-1].body.decode("utf-8"))
    assert sent == {
        "agent": "muse",
        "prompt": "hello",
        "effort": "low",
        "sandbox": False,
    }

    stub_server.enqueue(200, {"agent": "agy", "result": "ok"})
    assert (
        _run_client([
            "--base-url",
            stub_server.base_url,
            "query",
            "--agent",
            "agy",
            "--prompt",
            "hello agy",
        ])
        == 0
    )
    capsys.readouterr()


def test_main_prompt_errors(
    stub_server: _StubServer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing prompt file or empty prompt exits 1 with an error on stderr."""
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt-file",
        str(tmp_path / "missing.txt"),
    ])
    assert rc == 1
    assert "cannot read prompt file" in capsys.readouterr().err

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "",
    ])
    assert rc == 1
    assert "prompt must not be empty" in capsys.readouterr().err


def test_out_file_truncation_and_non_json(
    stub_server: _StubServer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--out-file writes full output while stdout truncates; non-JSON passes through."""
    big_payload = {"result": "x" * 200}
    out_file = tmp_path / "sub" / "resp.json"
    stub_server.enqueue(200, big_payload)
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--out-file",
        str(out_file),
        "--max-stdout-chars",
        "40",
        "health",
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "... [truncated]" in stdout
    assert json.loads(out_file.read_text(encoding="utf-8")) == big_payload

    stub_server.enqueue(200, "plain-text-body", content_type="text/plain")
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--max-stdout-chars",
        "0",
        "health",
    ])
    assert rc == 0
    assert "plain-text-body" in capsys.readouterr().out

    stub_server.enqueue(200, {"status": "ok"})
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--out-file",
        str(tmp_path),
        "health",
    ])
    assert rc == 1
    assert "cannot write output file" in capsys.readouterr().err


def test_main_jobs_lifecycle(
    stub_server: _StubServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Job submission, listing, polling, and cancellation exercise all paths."""
    stub_server.enqueue(202, {"job_id": "j-1"})
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt",
        "do work",
    ])
    assert rc == 0
    default_key = stub_server.requests[-1].headers["idempotency-key"]
    assert default_key.startswith("agsrv-")
    assert f"Idempotency-Key: {default_key}" in capsys.readouterr().err

    stub_server.enqueue(202, {"job_id": "j-1b"})
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt",
        "do work",
    ])
    assert rc == 0
    capsys.readouterr()
    assert stub_server.requests[-1].headers["idempotency-key"] != default_key

    stub_server.enqueue(202, {"job_id": "j-2"})
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt",
        "do work",
        "--idempotency-key",
        "custom-key-1",
    ])
    assert rc == 0
    assert stub_server.requests[-1].headers["idempotency-key"] == "custom-key-1"

    stub_server.enqueue(200, {"jobs": []})
    assert _run_client(["--base-url", stub_server.base_url, "jobs"]) == 0
    assert stub_server.requests[-1].path == "/v1/jobs"

    stub_server.enqueue(200, {"jobs": []})
    assert (
        _run_client([
            "--base-url",
            stub_server.base_url,
            "jobs",
            "--status",
            "running",
            "--limit",
            "10",
        ])
        == 0
    )
    assert stub_server.requests[-1].path == "/v1/jobs?status=running&limit=10"

    stub_server.enqueue(200, {"job_id": "j-1", "status": "running"})
    assert _run_client(["--base-url", stub_server.base_url, "job-status", "j-1"]) == 0
    assert stub_server.requests[-1].path == "/v1/jobs/j-1"

    stub_server.enqueue(200, {"job_id": "j-1", "status": "cancelled"})
    assert _run_client(["--base-url", stub_server.base_url, "job-cancel", "j-1"]) == 0
    assert stub_server.requests[-1].path == "/v1/jobs/j-1/cancel"
    assert stub_server.requests[-1].method == "POST"

    def _noop(_seconds: float) -> None:
        pass

    monkeypatch.setattr(client, "_sleep", _noop)
    stub_server.enqueue(200, {"job_id": "j-1", "status": "queued"})
    stub_server.enqueue(200, {"job_id": "j-1", "status": "succeeded"})
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job-wait",
        "j-1",
        "--poll-interval",
        "0.1",
        "--wait-timeout",
        "10",
    ])
    assert rc == 0

    stub_server.enqueue(200, {"job_id": "j-1", "status": "failed"})
    rc = _run_client(["--base-url", stub_server.base_url, "job-wait", "j-1"])
    assert rc == 1

    stub_server.enqueue(404, {"detail": "not found"})
    rc = _run_client(["--base-url", stub_server.base_url, "job-wait", "missing"])
    assert rc == 1

    stub_server.enqueue(200, ["not-a-dict"])
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job-wait",
        "j-1",
        "--wait-timeout",
        "0",
    ])
    assert rc == 1
    capsys.readouterr()


def test_wait_for_job_stops_polling_at_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wait_for_job bounds each request by the remaining budget and stops polling.

    When the sleep lands on the deadline, no extra GET is issued after it.
    """
    now = [100.0]
    timeouts: list[float] = []

    def _fake_monotonic() -> float:
        return now[0]

    def _fake_sleep(seconds: float) -> None:
        now[0] += seconds

    def _fake_request_json(
        _base_url: str,
        _method: str,
        _path: str,
        *,
        api_key: str | None = None,
        timeout: float = 0.0,
    ) -> client.HttpResponse:
        assert api_key is None
        timeouts.append(timeout)
        return client.HttpResponse(status=200, body=b'{"status": "running"}')

    monkeypatch.setattr(client, "_monotonic", _fake_monotonic)
    monkeypatch.setattr(client, "_sleep", _fake_sleep)
    monkeypatch.setattr(client, "request_json", _fake_request_json)

    _resp, terminal = client.wait_for_job(
        "http://127.0.0.1:8000",
        "j-1",
        api_key=None,
        timeout=60.0,
        poll_interval=1.0,
        wait_timeout=2.0,
    )
    assert terminal is None
    assert timeouts == [2.0, 1.0]


def test_wait_for_job_rejects_late_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wait_for_job does not accept a terminal status arriving past the deadline."""
    now = [100.0]
    seen_timeouts: list[float] = []

    def _fake_monotonic() -> float:
        return now[0]

    def _fake_sleep(seconds: float) -> None:
        now[0] += seconds

    def _fake_request_json(
        _base_url: str,
        _method: str,
        _path: str,
        *,
        api_key: str | None = None,
        timeout: float = 0.0,
    ) -> client.HttpResponse:
        assert api_key is None
        seen_timeouts.append(timeout)
        now[0] += 10.0
        return client.HttpResponse(status=200, body=b'{"status": "succeeded"}')

    monkeypatch.setattr(client, "_monotonic", _fake_monotonic)
    monkeypatch.setattr(client, "_sleep", _fake_sleep)
    monkeypatch.setattr(client, "request_json", _fake_request_json)

    resp, terminal = client.wait_for_job(
        "http://127.0.0.1:8000",
        "j-1",
        api_key=None,
        timeout=60.0,
        poll_interval=1.0,
        wait_timeout=2.0,
    )
    assert terminal is None
    assert seen_timeouts == [2.0]
    assert resp.json() == {"status": "succeeded"}


def test_wait_for_job_times_out_at_exact_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wait_for_job times out on a non-terminal response arriving at the deadline."""
    now = [100.0]
    seen_timeouts: list[float] = []

    def _fake_monotonic() -> float:
        return now[0]

    def _fake_sleep(seconds: float) -> None:
        now[0] += seconds

    def _fake_request_json(
        _base_url: str,
        _method: str,
        _path: str,
        *,
        api_key: str | None = None,
        timeout: float = 0.0,
    ) -> client.HttpResponse:
        assert api_key is None
        seen_timeouts.append(timeout)
        now[0] += 2.0
        return client.HttpResponse(status=200, body=b'{"status": "running"}')

    monkeypatch.setattr(client, "_monotonic", _fake_monotonic)
    monkeypatch.setattr(client, "_sleep", _fake_sleep)
    monkeypatch.setattr(client, "request_json", _fake_request_json)

    _resp, terminal = client.wait_for_job(
        "http://127.0.0.1:8000",
        "j-1",
        api_key=None,
        timeout=60.0,
        poll_interval=1.0,
        wait_timeout=2.0,
    )
    assert terminal is None
    assert seen_timeouts == [2.0]


def _plain_stderr(capsys: pytest.CaptureFixture[str]) -> str:
    """Return captured stderr with ANSI escapes stripped and space collapsed."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err)
    return " ".join(plain.split())


class _ExplodingStdin:
    """Stdin stand-in that fails the test if anything reads from it."""

    def read(self, *_args: object) -> str:
        msg = "stdin must not be read when option validation fails"
        raise AssertionError(msg)


def test_main_option_validation_and_click_errors(
    stub_server: _StubServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Usage errors exit 2 before any input read; invalid args exit 2 too."""
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("hello", encoding="utf-8")

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "hi",
        "--prompt-file",
        str(prompt_file),
    ])
    assert rc == 2
    assert "--prompt and --prompt-file are mutually exclusive" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
    ])
    assert rc == 2
    assert "one of --prompt or --prompt-file is required" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "hi",
        "--cwd",
        "myproj",
        "--repo",
        "dceoy/agsrv",
    ])
    assert rc == 2
    assert "--cwd and --repo are mutually exclusive" in _plain_stderr(capsys)

    monkeypatch.setattr("sys.stdin", _ExplodingStdin())
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt-file",
        "-",
        "--cwd",
        "myproj",
        "--repo",
        "dceoy/agsrv",
    ])
    assert rc == 2
    assert "--cwd and --repo are mutually exclusive" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt",
        "hi",
        "--prompt-file",
        "-",
    ])
    assert rc == 2
    assert "--prompt and --prompt-file are mutually exclusive" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
    ])
    assert rc == 2
    assert "one of --prompt or --prompt-file is required" in _plain_stderr(capsys)

    rc = _run_client(["query", "--agent", "invalid-agent", "--prompt", "hi"])
    assert rc == 2
    assert "invalid-agent" in _plain_stderr(capsys)


def test_main_empty_cwd_repo_conflict_exits_2_without_request(
    stub_server: _StubServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Empty --cwd/--repo values still conflict in job and query (exit 2)."""
    monkeypatch.setattr("sys.stdin", _ExplodingStdin())
    permutations = [("work", ""), ("", "dceoy/agsrv")]
    for command in ("job", "query"):
        for cwd_value, repo_value in permutations:
            rc = _run_client([
                "--base-url",
                stub_server.base_url,
                command,
                "--agent",
                "claude",
                "--prompt-file",
                "-",
                "--cwd",
                cwd_value,
                "--repo",
                repo_value,
            ])
            assert rc == 2
            assert "--cwd and --repo are mutually exclusive" in _plain_stderr(capsys)
    assert stub_server.requests == []


def test_main_flag_in_value_position_exits_2_without_stdin_or_request(
    stub_server: _StubServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A flag where an option value belongs is a usage error (exit 2).

    Typer would otherwise consume the flag as the value, read stdin via
    ``--prompt-file -``, and submit work with a mangled option.
    """
    monkeypatch.setattr("sys.stdin", _ExplodingStdin())

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt-file",
        "-",
        "--idempotency-key",
        "--no-messages",
    ])
    assert rc == 2
    assert "argument --idempotency-key: expected one argument" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--help",
    ])
    assert rc == 2
    assert "argument --prompt: expected one argument" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt",
        "hi",
        "--idempotency-key",
    ])
    assert rc == 2
    assert "argument --idempotency-key: expected one argument" in _plain_stderr(capsys)
    assert stub_server.requests == []

    # A known ``--name=value`` option is still a flag in value position
    # even when its attached value contains whitespace.
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt-file",
        "-",
        "--idempotency-key",
        "--cwd=my project",
    ])
    assert rc == 2
    assert "argument --idempotency-key: expected one argument" in _plain_stderr(capsys)
    assert stub_server.requests == []

    # The short help flag ``-h`` (the only short flag this CLI defines)
    # in value position is likewise a missing value: exit 2 with stdin
    # unread and no request, matching the previous argparse CLI.
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt-file",
        "-",
        "--idempotency-key",
        "-h",
    ])
    assert rc == 2
    assert "argument --idempotency-key: expected one argument" in _plain_stderr(capsys)
    assert stub_server.requests == []

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "-h",
    ])
    assert rc == 2
    assert "argument --prompt: expected one argument" in _plain_stderr(capsys)
    assert stub_server.requests == []

    # Explicit ``--option=value`` literals stay valid values.
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt=--help",
    ])
    assert rc == 0
    body = json.loads(stub_server.requests[-1].body)
    assert body["prompt"] == "--help"

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt=-h",
    ])
    assert rc == 0
    body = json.loads(stub_server.requests[-1].body)
    assert body["prompt"] == "-h"

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt",
        "hi",
        "--idempotency-key=--no-messages",
        "--no-messages",
    ])
    assert rc == 0
    last = stub_server.requests[-1]
    assert last.headers["idempotency-key"] == "--no-messages"
    assert json.loads(last.body)["include_messages"] is False

    # ``--`` ends option scanning; the next token stays a positional.
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "job-status",
        "--",
        "--help",
    ])
    assert rc == 0
    assert stub_server.requests[-1].path == "/v1/jobs/--help"


def test_main_multi_word_dash_prefixed_value_is_accepted(
    stub_server: _StubServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A multi-word value starting with ``--`` is a value, not a flag.

    argparse accepts a ``-``-prefixed token containing whitespace as an
    option value, so prompts such as ``--- Review the diff`` or a
    front-matter document must still submit. A single-token flag-like
    value keeps failing as a missing option value.
    """
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--- Review the diff below",
    ])
    assert rc == 0
    body = json.loads(stub_server.requests[-1].body)
    assert body["prompt"] == "--- Review the diff below"

    front_matter = "---\ntitle: example\n---\nReview the diff below."
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        front_matter,
    ])
    assert rc == 0
    body = json.loads(stub_server.requests[-1].body)
    assert body["prompt"] == front_matter

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--help me",
    ])
    assert rc == 0
    body = json.loads(stub_server.requests[-1].body)
    assert body["prompt"] == "--help me"

    # An unknown ``--name=value`` token with whitespace stays a value.
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--custom=value with spaces",
    ])
    assert rc == 0
    body = json.loads(stub_server.requests[-1].body)
    assert body["prompt"] == "--custom=value with spaces"

    request_count = len(stub_server.requests)
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--unknown-flag",
    ])
    assert rc == 2
    assert "argument --prompt: expected one argument" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--",
    ])
    assert rc == 2
    assert "argument --prompt: expected one argument" in _plain_stderr(capsys)
    assert len(stub_server.requests) == request_count


def test_main_group_terminator_resumes_child_validation(
    stub_server: _StubServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A group ``--`` resumes validation in the child command (exit 2).

    Typer treats ``--`` at the root or client group as ending only that
    group's options, so a flag in a value position in the child must
    still fail before stdin is read or any request is sent. A leaf
    ``--`` still ends option scanning for its positionals.
    """
    monkeypatch.setattr("sys.stdin", _ExplodingStdin())

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--",
        "job",
        "--agent",
        "claude",
        "--prompt-file",
        "-",
        "--idempotency-key",
        "--no-messages",
    ])
    assert rc == 2
    assert "argument --idempotency-key: expected one argument" in _plain_stderr(capsys)

    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--",
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--help",
    ])
    assert rc == 2
    assert "argument --prompt: expected one argument" in _plain_stderr(capsys)

    rc = cli.main([
        "--",
        "client",
        "--base-url",
        stub_server.base_url,
        "job",
        "--agent",
        "claude",
        "--prompt-file",
        "-",
        "--idempotency-key",
        "--no-messages",
    ])
    assert rc == 2
    assert "argument --idempotency-key: expected one argument" in _plain_stderr(capsys)

    rc = cli.main([
        "--",
        "client",
        "--base-url",
        stub_server.base_url,
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--help",
    ])
    assert rc == 2
    assert "argument --prompt: expected one argument" in _plain_stderr(capsys)

    rc = cli.main([
        "--",
        "client",
        "--base-url",
        stub_server.base_url,
        "--",
        "query",
        "--agent",
        "claude",
        "--prompt",
        "--help",
    ])
    assert rc == 2
    assert "argument --prompt: expected one argument" in _plain_stderr(capsys)
    assert stub_server.requests == []

    # Valid options after a group ``--`` still submit.
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--",
        "query",
        "--agent",
        "claude",
        "--prompt",
        "hi",
    ])
    assert rc == 0
    body = json.loads(stub_server.requests[-1].body)
    assert body["prompt"] == "hi"

    # A leaf ``--`` after a group ``--`` keeps the positional literal.
    rc = _run_client([
        "--base-url",
        stub_server.base_url,
        "--",
        "job-status",
        "--",
        "--help",
    ])
    assert rc == 0
    assert stub_server.requests[-1].path == "/v1/jobs/--help"
