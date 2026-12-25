"""Tests for the agy ACP backend with a scripted stdio peer."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import pwd
import signal
import sys
import threading
import time
from collections import UserDict
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from agsrv import agy, main, sandbox
from agsrv.config import Settings
from agsrv.main import create_app
from agsrv.schemas import AgyQueryRequest

if TYPE_CHECKING:
    from collections.abc import Coroutine

FAKE = Path(__file__).with_name("fake_agy.py")
HEADERS = {"Authorization": "Bearer key"}
REAL_HOME = pwd.getpwuid(os.geteuid()).pw_dir


def _init(**overrides: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
    result: dict[str, Any] = {
        "protocolVersion": 1,
        "agentCapabilities": {
            "loadSession": True,
            "sessionCapabilities": {"close": {}, "resume": {}},
        },
        "agentInfo": {"name": "Antigravity ACP Server", "version": "1.5.21"},
    }
    result.update(overrides)
    return result


class Fake:
    """Scripted ``agy`` executable and its observations."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Write the executable wrapper and private directories."""
        self.monkeypatch = monkeypatch
        self.record = tmp_path / "record.jsonl"
        self.binary = tmp_path / "agy"
        self.binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
        self.binary.chmod(0o700)
        self.cwd = tmp_path / "work"
        self.cwd.mkdir()
        self.tmpdir = tmp_path / "turn"
        self.tmpdir.mkdir()
        monkeypatch.setenv("FAKE_AGY_RECORD", str(self.record))

    def scenario(self, name: str, **env: str) -> None:
        """Select the peer behavior."""
        self.monkeypatch.setenv("FAKE_AGY_SCENARIO", name)
        for key, value in env.items():
            self.monkeypatch.setenv(f"FAKE_AGY_{key.upper()}", value)

    def entries(self, kind: str) -> list[Any]:
        """Return recorded payloads of one kind."""
        if not self.record.exists():
            return []
        lines = self.record.read_text(encoding="utf-8").splitlines()
        return [
            entry["payload"]
            for entry in map(json.loads, lines)
            if entry["kind"] == kind
        ]

    def methods(self) -> list[str]:
        """Return the methods agsrv sent, in order."""
        return [f["method"] for f in self.entries("frame") if "method" in f]

    async def run(self, **kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        """Run one turn against the fake."""
        options: dict[str, Any] = {
            "prompt": "say hello",
            "cwd": str(self.cwd),
            "model": None,
            "binary": str(self.binary),
            "tmpdir": str(self.tmpdir),
        }
        options.update(kwargs)
        return await agy.run_agy(**options)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fake:
    """Provide a scripted agy peer."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 2.0)
    return Fake(tmp_path, monkeypatch)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# --- handshake -----------------------------------------------------------------


def test_version_drift_is_accepted_and_recorded() -> None:
    """Installed 1.5.21 against recorded 1.5.18 passes and is flagged as drift."""
    assert agy.RECORDED_AGENT_VERSION == "1.5.18"
    handshake = agy.check_initialize(_init())
    assert handshake.agent_version == "1.5.21"
    assert handshake.version_drift is True
    assert handshake.protocol_version == 1
    same = agy.check_initialize(
        _init(agentInfo={"name": "x", "version": agy.RECORDED_AGENT_VERSION})
    )
    assert same.version_drift is False
    for version in ("1.6.0", "2.0.0"):
        drifted = agy.check_initialize(_init(agentInfo={"version": version}))
        assert drifted.agent_version == version


def test_missing_agent_info_is_recorded_as_unknown() -> None:
    """A missing version is recorded as unknown, not rejected."""
    handshake = agy.check_initialize(_init(agentInfo="bad"))
    assert handshake.agent_version is None
    assert handshake.agent_name is None
    assert handshake.version_drift is True


@pytest.mark.parametrize("version", [2, 0, "1", 1.0, True, None])
def test_protocol_mismatch_is_rejected(version: object) -> None:
    """Any protocol version other than integer 1 fails closed."""
    with pytest.raises(agy.AgyIncompatibleError, match="protocol version"):
        agy.check_initialize(_init(protocolVersion=version))


@pytest.mark.parametrize(
    "capabilities",
    [
        None,
        {},
        {"sessionCapabilities": None},
        {"sessionCapabilities": {"resume": {}}},
        {"sessionCapabilities": {"close": True}},
    ],
)
def test_missing_required_capability_is_rejected(capabilities: object) -> None:
    """A missing ``sessionCapabilities.close`` fails closed."""
    with pytest.raises(agy.AgyIncompatibleError, match="capabilities"):
        agy.check_initialize(_init(agentCapabilities=capabilities))


# --- permission policy --------------------------------------------------------


def _option(option_id: object, kind: object) -> dict[str, object]:
    return {"optionId": option_id, "name": "Reject", "kind": kind}


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            [_option("allow", "allow_once"), _option("deny", "reject_once")],
            "deny",
        ),
        (
            [_option("always", "reject_always"), _option("once", "reject_once")],
            "once",
        ),
        ([_option("a", "allow_always"), _option("r", "reject_always")], "r"),
        # An ID shared by an approval is never selected.
        ([_option("x", "allow_once"), _option("x", "reject_once")], None),
        # Names and positions are ignored.
        ([{"optionId": "y", "name": "Reject", "kind": "allow_once"}], None),
        ([_option(7, "reject_once"), "junk", None], None),
        ([], None),
    ],
)
def test_deny_permission(options: list[object], expected: str | None) -> None:
    """Only an unambiguous reject ID is selected; otherwise cancelled."""
    response = agy.deny_permission({"options": options})
    if expected is None:
        assert response == {"outcome": {"outcome": "cancelled"}}
    else:
        assert response == {"outcome": {"outcome": "selected", "optionId": expected}}


@pytest.mark.parametrize("params", [None, "x", {"options": "x"}, {}])
def test_deny_permission_malformed(params: object) -> None:
    """Malformed requests get the cancelled outcome."""
    assert agy.deny_permission(params) == {"outcome": {"outcome": "cancelled"}}


# --- helpers -------------------------------------------------------------------


def test_normalize_usage() -> None:
    """Usage keeps only integer token counts, in snake case."""
    assert agy.normalize_usage({
        "inputTokens": 1,
        "outputTokens": 2,
        "thoughtTokens": 3,
        "totalTokens": 6,
        "cachedReadTokens": True,
        "extra": 9,
    }) == {
        "input_tokens": 1,
        "output_tokens": 2,
        "thought_tokens": 3,
        "total_tokens": 6,
    }
    assert agy.normalize_usage(None) is None
    assert agy.normalize_usage({"inputTokens": "1"}) is None


def test_models_and_meta_model() -> None:
    """Model discovery tolerates malformed shapes."""
    assert agy._models({}) == (None, [])
    assert agy._models({"models": {"currentModelId": 3, "availableModels": "x"}}) == (
        None,
        [],
    )
    assert agy._models({
        "models": {
            "currentModelId": "a",
            "availableModels": [{"modelId": "a"}, {"modelId": 1}, "b"],
        }
    }) == ("a", ["a"])
    assert agy._meta_model({}) is None
    assert agy._meta_model({"_meta": {"model": "m"}}) == "m"
    assert agy._meta_model({"_meta": {"antigravity": {"model": "n"}}}) == "n"
    assert agy._meta_model({"_meta": {"antigravity": "x", "model": ""}}) is None


def test_acp_args_never_auto_approve() -> None:
    """The argv carries the private log file and never skips permissions."""
    assert agy.acp_args("/p/log") == ["acp", "--log-file", "/p/log", "--sandbox"]
    assert agy.acp_args("/p/log", sandbox=False) == ["acp", "--log-file", "/p/log"]
    assert "--dangerously-skip-permissions" not in agy.acp_args("/p/log")


def test_child_env_uses_real_home_without_service_home_redirection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child gets the passwd HOME even if the server's HOME is redirected."""

    def forbidden(*_args: object) -> object:
        msg = "agy must not use the Claude HOME redirection"
        raise AssertionError(msg)

    monkeypatch.setattr(sandbox, "service_home", forbidden)
    monkeypatch.setattr(sandbox, "sandbox_env", forbidden)
    monkeypatch.setenv("HOME", "/redirected/home")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/c.json")
    monkeypatch.setenv("AGSRV_API_KEY", "k")
    env = agy.child_env("/private/tmp")
    assert env["HOME"] == REAL_HOME
    assert env["TMPDIR"] == "/private/tmp"
    for name in ("GEMINI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "AGSRV_API_KEY"):
        assert name not in env
    assert "TMPDIR" not in agy.child_env(None) or os.environ.get("TMPDIR")


def test_real_home_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown or relative passwd home fails closed."""

    def missing(_uid: int) -> object:
        raise KeyError(_uid)

    monkeypatch.setattr(pwd, "getpwuid", missing)
    with pytest.raises(agy.AgyUnavailableError, match="unknown"):
        agy.real_home()

    class Entry:
        pw_dir = "relative"

    def relative(_uid: int) -> Entry:
        return Entry()

    monkeypatch.setattr(pwd, "getpwuid", relative)
    with pytest.raises(agy.AgyUnavailableError, match="absolute"):
        agy.real_home()


# --- full turns over stdio -------------------------------------------------------


@pytest.mark.asyncio
async def test_happy_path_turn_with_usage(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run initialize -> session/new -> session/prompt -> session/close, then reap."""
    monkeypatch.setenv("HOME", "/redirected/home")
    monkeypatch.setenv("GEMINI_API_KEY", "should-not-pass")
    fake.scenario("ok")
    result = await fake.run()
    assert result == {
        "agent": "agy",
        "result": "Hello, world",
        "model": "gemini-4-hydrogen-high",
        "is_error": False,
        "error_code": None,
        "permission_denials": 0,
        "duration_ms": result["duration_ms"],
        "usage": {
            "input_tokens": 11,
            "output_tokens": 7,
            "thought_tokens": 3,
            "total_tokens": 21,
        },
        "backend": {
            "transport": "acp-stdio",
            "stop_reason": "end_turn",
            "error_code": None,
            "requested_model": None,
            "reported_model": "gemini-4-hydrogen-high",
            "model_source": "session/new",
            "agent_version": "1.5.21",
            "recorded_agent_version": "1.5.18",
            "version_drift": True,
            "protocol_version": 1,
            "permission_denials": 0,
            "sandbox": True,
        },
    }
    assert fake.methods() == [
        "initialize",
        "session/new",
        "session/prompt",
        "session/close",
    ]
    frames = fake.entries("frame")
    init = frames[0]["params"]
    assert init["protocolVersion"] == 1
    assert init["clientCapabilities"] == {
        "fs": {"readTextFile": False, "writeTextFile": False},
        "terminal": False,
    }
    assert frames[1]["params"] == {"cwd": str(fake.cwd), "mcpServers": []}
    assert frames[2]["params"]["prompt"] == [{"type": "text", "text": "say hello"}]
    # Unadvertised client services are refused.
    assert fake.entries("fs_response")[0]["error"]["code"] == -32601
    (start,) = fake.entries("start")
    assert start["argv"] == [
        "acp",
        "--log-file",
        str(fake.tmpdir / "agy-acp.log"),
        "--sandbox",
    ]
    assert start["cwd"] == str(fake.cwd)
    assert start["home"] == REAL_HOME
    assert start["tmpdir"] == str(fake.tmpdir)
    assert start["gemini_api_key"] is None
    assert start["pgid"] == start["pid"]  # own process group
    assert not _alive(start["pid"])
    assert not agy._active
    assert agy.last_agent_version == "1.5.21"


@pytest.mark.asyncio
async def test_child_runs_with_real_home_not_service_home(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn never consults the Claude backend's HOME redirection."""

    def forbidden(*_args: object) -> object:
        msg = "agy must not use service_home()"
        raise AssertionError(msg)

    monkeypatch.setattr(sandbox, "service_home", forbidden)
    monkeypatch.setattr(sandbox, "sandbox_env", forbidden)
    monkeypatch.setattr("agsrv.main.service_home", forbidden)
    monkeypatch.setenv("HOME", str(fake.cwd))
    fake.scenario("ok")
    result = await fake.run(sandbox=False)
    assert result["is_error"] is False
    assert result["backend"]["sandbox"] is False
    (start,) = fake.entries("start")
    assert start["home"] == REAL_HOME
    assert start["home"] != str(fake.cwd)
    assert "--sandbox" not in start["argv"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            [
                {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
            ],
            {"outcome": {"outcome": "selected", "optionId": "deny"}},
        ),
        (
            [{"optionId": "allow", "name": "Reject", "kind": "allow_always"}],
            {"outcome": {"outcome": "cancelled"}},
        ),
        ("not-a-list", {"outcome": {"outcome": "cancelled"}}),
    ],
)
async def test_permission_request_is_denied(
    fake: Fake, options: object, expected: dict[str, Any]
) -> None:
    """Permission requests are answered negatively and the turn continues."""
    fake.scenario("permission", options=json.dumps(options))
    result = await fake.run()
    (response,) = fake.entries("permission_response")
    assert response["id"] == 900
    assert response["result"] == expected
    assert result["backend"]["permission_denials"] == 1
    assert result["is_error"] is False


@pytest.mark.asyncio
async def test_cancellation_sends_session_cancel_and_confirms(
    fake: Fake, caplog: pytest.LogCaptureFixture
) -> None:
    """Cancellation sends session/cancel, observes stopReason, then reaps."""
    fake.scenario("cancel")
    caplog.set_level("INFO", logger="agsrv.agy")
    task = asyncio.create_task(fake.run())
    for _ in range(200):
        if "session/prompt" in fake.methods():
            break
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert fake.methods()[-1] == "session/cancel"
    assert fake.entries("frame")[-1]["params"] == {"sessionId": "sess-1"}
    assert "stopReason 'cancelled'" in caplog.text
    (start,) = fake.entries("start")
    assert not _alive(start["pid"])


@pytest.mark.asyncio
async def test_ignored_cancellation_kills_after_grace(
    fake: Fake, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An agent ignoring session/cancel is killed after the grace period."""
    monkeypatch.setattr(agy, "CANCEL_GRACE_SECONDS", 0.2)
    fake.scenario("ignore_cancel")
    task = asyncio.create_task(fake.run())
    for _ in range(200):
        if "session/prompt" in fake.methods():
            break
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "did not confirm cancellation" in caplog.text
    (start,) = fake.entries("start")
    assert not _alive(start["pid"])


@pytest.mark.asyncio
async def test_terminal_failure_stop_reason_is_error(fake: Fake) -> None:
    """A non-end_turn stop reason is a terminal failure, not a transport error."""
    fake.scenario("ok", stop="max_tokens")
    result = await fake.run()
    assert result["is_error"] is True
    assert result["backend"]["stop_reason"] == "max_tokens"


@pytest.mark.asyncio
async def test_prompt_rpc_error_is_terminal_failure(fake: Fake) -> None:
    """A correlated JSON-RPC error is a terminal failure; messages are dropped."""
    fake.scenario("prompt_error")
    result = await fake.run()
    assert result["is_error"] is True
    assert result["backend"]["error_code"] == -32603
    assert result["error_code"] == "agy_rpc_error"  # not masked as empty_result
    assert result["backend"]["stop_reason"] is None
    assert result["usage"] is None
    assert "secret" not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["eof", "garbage", "no_stop"])
async def test_transport_failures_raise_protocol_error(
    fake: Fake, scenario: str
) -> None:
    """EOF, malformed frames and missing stop reasons are protocol errors."""
    fake.scenario(scenario)
    with pytest.raises(agy.AgyProtocolError):
        await fake.run()
    (start,) = fake.entries("start")
    assert not _alive(start["pid"])


@pytest.mark.asyncio
async def test_auth_required_is_unavailable(fake: Fake) -> None:
    """The structured auth-required code maps to unavailable; no prompt is sent."""
    fake.scenario("auth")
    with pytest.raises(agy.AgyUnavailableError, match="not logged in"):
        await fake.run()
    assert "session/prompt" not in fake.methods()


@pytest.mark.asyncio
async def test_protocol_mismatch_prevents_prompt_dispatch(fake: Fake) -> None:
    """An incompatible child never receives session/new or a prompt."""
    fake.scenario("ok", protocol="2")
    with pytest.raises(agy.AgyIncompatibleError):
        await fake.run()
    assert fake.methods() == ["initialize"]


@pytest.mark.asyncio
async def test_missing_close_capability_prevents_prompt(fake: Fake) -> None:
    """A child missing a required capability never receives a prompt."""
    fake.scenario("no_close")
    with pytest.raises(agy.AgyIncompatibleError):
        await fake.run()
    assert fake.methods() == ["initialize"]


@pytest.mark.asyncio
async def test_drifted_child_still_runs(fake: Fake) -> None:
    """A newer patch version than recorded is accepted on each child."""
    fake.scenario("ok", version="1.5.22")
    result = await fake.run()
    assert result["is_error"] is False
    assert result["backend"]["agent_version"] == "1.5.22"
    assert result["backend"]["version_drift"] is True


@pytest.mark.asyncio
async def test_model_override(fake: Fake) -> None:
    """A requested, offered model is applied with session/set_model."""
    fake.scenario("ok")
    result = await fake.run(model="gemini-4-hydrogen-low")
    assert "session/set_model" in fake.methods()
    assert result["model"] == "gemini-4-hydrogen-low"
    assert result["backend"]["requested_model"] == "gemini-4-hydrogen-low"
    assert result["backend"]["model_source"] == "session/set_model"


@pytest.mark.asyncio
async def test_current_model_request_skips_set_model(fake: Fake) -> None:
    """Requesting the current model needs no switch."""
    fake.scenario("ok")
    result = await fake.run(model="gemini-4-hydrogen-high")
    assert "session/set_model" not in fake.methods()
    assert result["backend"]["requested_model"] == "gemini-4-hydrogen-high"


@pytest.mark.asyncio
async def test_unoffered_model_is_rejected_before_prompt(fake: Fake) -> None:
    """An unsupported model fails before any prompt is dispatched."""
    fake.scenario("ok")
    with pytest.raises(agy.AgyModelError):
        await fake.run(model="gpt-9")
    assert "session/prompt" not in fake.methods()


@pytest.mark.asyncio
async def test_session_without_model_fails_closed_before_prompt(fake: Fake) -> None:
    """No current model (as observed without a login) dispatches no prompt."""
    fake.scenario("no_models")
    with pytest.raises(agy.AgyUnavailableError, match="no current model"):
        await fake.run()
    assert "session/prompt" not in fake.methods()


@pytest.mark.asyncio
async def test_prompt_meta_model_is_reported(fake: Fake) -> None:
    """A model in prompt metadata is the reported model."""
    fake.scenario("meta_model")
    result = await fake.run()
    assert result["model"] == "gemini-4-hydrogen-low"
    assert result["backend"]["requested_model"] is None
    assert result["backend"]["model_source"] == "session/prompt"


@pytest.mark.asyncio
async def test_helpers_in_process_group_are_reaped(fake: Fake) -> None:
    """Helpers left in the child's process group do not survive the turn."""
    fake.scenario("helper")
    result = await fake.run()
    assert result["is_error"] is False
    (helper,) = fake.entries("helper")
    for _ in range(100):
        if not _alive(helper):
            break
        await asyncio.sleep(0.02)
    assert not _alive(helper)


@pytest.mark.asyncio
async def test_probe(fake: Fake) -> None:
    """The probe initializes without a session or prompt."""
    fake.scenario("ok")
    assert await agy.probe(str(fake.binary)) is True
    assert fake.methods() == ["initialize"]
    (start,) = fake.entries("start")
    assert "--log-file" in start["argv"]
    assert not Path(start["argv"][2]).parent.exists()  # private dir removed
    fake.scenario("ok", protocol="2")
    assert await agy.probe(str(fake.binary)) is False
    assert await agy.probe(str(fake.binary.with_name("missing"))) is False


# --- peer edge cases -------------------------------------------------------------


class _Stdin:
    def __init__(self, *, closing: bool = False, error: bool = False) -> None:
        self.closing = closing
        self.error = error
        self.data = b""

    def is_closing(self) -> bool:
        return self.closing

    def write(self, data: bytes) -> None:
        self.data += data

    async def drain(self) -> None:
        if self.error:
            raise BrokenPipeError

    def close(self) -> None:
        self.closing = True


class _Process:
    def __init__(self, stdin: _Stdin | None, lines: list[bytes]) -> None:
        self.stdin = stdin
        self.stdout = asyncio.StreamReader()
        for line in lines:
            self.stdout.feed_data(line)
        self.stdout.feed_eof()


def _peer(stdin: _Stdin | None, lines: list[bytes] | None = None) -> agy._Peer:
    return agy._Peer(_Process(stdin, lines or []))  # pyright: ignore[reportArgumentType]


@pytest.mark.asyncio
async def test_peer_write_failures() -> None:
    """Closed or broken stdin is a protocol error."""
    for stdin in (None, _Stdin(closing=True), _Stdin(error=True)):
        with pytest.raises(agy.AgyProtocolError, match="stdin"):
            await _peer(stdin).notify("x", {})


def _line(message: dict[str, Any]) -> bytes:
    return json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n"


@pytest.mark.asyncio
async def test_peer_frames_and_failures() -> None:
    """Edge frames resolve, ignore or fail pending requests without escaping."""
    stdin = _Stdin()
    lines = [
        b"\n",
        b'{"jsonrpc":"2.0","method":"session/update","params":"x"}\n',
        b'{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s"}}\n',
        _line({"method": "session/update", "params": {"sessionId": "s", "update": 1}}),
        _line({
            "method": "session/update",
            "params": {
                "sessionId": "s",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "image"},
                },
            },
        }),
        b'{"jsonrpc":"2.0","method":"other/notification"}\n',
        b'{"jsonrpc":"2.0","id":"str","result":{}}\n',
        b'{"jsonrpc":"2.0","id":1,"error":"bad"}\n',
        b'{"jsonrpc":"2.0","id":1,"result":{}}\n',
        b'{"jsonrpc":"2.0","id":2,"result":null}\n',
        b'{"jsonrpc":"2.0","id":3,"result":[1]}\n',
        b"[1]\n",
    ]
    peer = _peer(stdin, lines)
    peer.session_id = "s"
    first = asyncio.ensure_future(peer.request("a", {}))
    second = asyncio.ensure_future(peer.request("b", {}))
    third = asyncio.ensure_future(peer.request("c", {}))
    fourth = asyncio.ensure_future(peer.request("d", {}))
    await asyncio.sleep(0)
    peer.start()
    with pytest.raises(agy.AgyRpcError) as excinfo:
        await first
    assert excinfo.value.code is None
    assert await second == {}
    with pytest.raises(agy.AgyProtocolError, match="not an object"):
        await third
    with pytest.raises(agy.AgyProtocolError, match="non-object"):
        await fourth
    with pytest.raises(agy.AgyProtocolError):
        await peer.request("late", {})
    await peer.stop()
    assert peer.chunks == []
    await _peer(_Stdin()).stop()  # never started


@pytest.mark.asyncio
async def test_peer_unexpected_read_error_fails_pending() -> None:
    """Undecodable frames fail pending requests instead of escaping."""
    peer = _peer(_Stdin(), [b"\xff\xfe\n"])
    pending = asyncio.ensure_future(peer.request("a", {}))
    await asyncio.sleep(0)
    peer.start()
    with pytest.raises(agy.AgyProtocolError, match="stream failed"):
        await pending
    await peer.stop()


@pytest.mark.asyncio
async def test_new_session_errors() -> None:
    """Non-auth errors propagate; a missing session ID is a protocol error."""
    peer = agy._Peer.__new__(agy._Peer)

    async def rpc_error(_method: str, _params: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0)
        method = "session/new"
        raise agy.AgyRpcError(method, -32603)

    async def no_id(_method: str, _params: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0)
        return {"sessionId": ""}

    peer.request = rpc_error  # type: ignore[method-assign]
    with pytest.raises(agy.AgyRpcError):
        await agy._new_session(peer, "/w")
    peer.request = no_id  # type: ignore[method-assign]
    with pytest.raises(agy.AgyProtocolError, match="sessionId"):
        await agy._new_session(peer, "/w")


@pytest.mark.asyncio
async def test_terminate_escalates_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child ignoring SIGTERM is killed; shutdown reaps active children."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.2)
    script = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    script += "print('ready', flush=True); time.sleep(60)"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
        cwd=tmp_path,
    )
    assert process.stdout is not None
    await process.stdout.readline()
    agy._active.add(process)
    await agy.shutdown()
    assert process.returncode == -signal.SIGKILL
    assert not agy._active


@pytest.mark.asyncio
async def test_terminate_already_exited_process(tmp_path: Path) -> None:
    """Terminating a child that already exited skips SIGTERM and discards it."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "pass",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        start_new_session=True,
        cwd=tmp_path,
    )
    assert await process.wait() == 0
    agy._active.add(process)
    await agy._terminate(process)
    assert process.returncode == 0
    assert process not in agy._active


def _no_owner(*_args: object, **_kwargs: object) -> None:
    """Stand-in for ``_ensure_owner`` when the process is a placeholder object."""


@pytest.mark.asyncio
async def test_close_finishes_cleanup_when_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup completes even if the caller is cancelled meanwhile."""
    finished = asyncio.Event()

    async def slow_join(_owner: object) -> None:
        await asyncio.sleep(0.05)
        finished.set()

    monkeypatch.setattr(agy, "_join_owner", slow_join)
    monkeypatch.setattr(agy, "_ensure_owner", _no_owner)  # fake process
    task = asyncio.create_task(agy._close(object(), None))  # pyright: ignore[reportArgumentType]
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


@pytest.mark.asyncio
async def test_cancel_turn_survives_closed_stdin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed session/cancel still waits for, then gives up on, the prompt."""
    loop = asyncio.get_running_loop()
    prompt: asyncio.Future[dict[str, Any]] = loop.create_future()
    prompt.set_exception(agy.AgyProtocolError("gone"))
    await agy._cancel_turn(_peer(None), "s", prompt)
    assert "did not confirm" in caplog.text


# --- API wiring ------------------------------------------------------------------

RESULT = {
    "agent": "agy",
    "result": "ok",
    "model": "gemini-4-hydrogen-high",
    "is_error": False,
    "error_code": None,
    "permission_denials": 0,
    "duration_ms": 1,
    "usage": {"input_tokens": 1},
    "backend": {"requested_model": None, "reported_model": "gemini-4-hydrogen-high"},
}


def _app(tmp_path: Path, **overrides: Any) -> Any:  # ruff: ignore[any-type]
    options: dict[str, Any] = {
        "api_key": "key",
        "workspace_root": tmp_path,
        "agy_enabled": True,
        "allow_unsandboxed": True,
    }
    options.update(overrides)
    return create_app(Settings(**options))


def test_settings_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agy backend is disabled by default with four slots."""
    settings = Settings()
    assert settings.agy_enabled is False
    assert settings.agy_max_concurrency == 4
    assert settings.agy_bin == "agy"
    assert settings.agy_model is None
    monkeypatch.setenv("AGSRV_AGY_ENABLED", "true")
    monkeypatch.setenv("AGSRV_AGY_BIN", "/opt/agy")
    monkeypatch.setenv("AGSRV_AGY_MODEL", "gemini-4-hydrogen-low")
    monkeypatch.setenv("AGSRV_AGY_MAX_CONCURRENCY", "3")
    env = Settings.from_env()
    assert env.agy_enabled is True
    assert env.agy_bin == "/opt/agy"
    assert env.agy_model == "gemini-4-hydrogen-low"
    assert env.agy_max_concurrency == 3


def test_query_success_and_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query runs one turn with request and default settings."""
    probe = AsyncMock(return_value=True)
    run = AsyncMock(return_value=RESULT)
    monkeypatch.setattr(agy, "probe", probe)
    monkeypatch.setattr(agy, "run_agy", run)
    app = _app(tmp_path, agy_model="gemini-4-hydrogen-low", agy_bin="/opt/agy")
    client = TestClient(app)
    agents = client.get("/v1/agents", headers=HEADERS).json()["agy"]
    assert agents["enabled"] is True
    assert agents["healthy"] is True
    assert agents["default_model"] == "gemini-4-hydrogen-low"
    assert agents["supports"] == {
        "sandbox": True,
        "network_access": False,
        "rate_limits": True,
        "streaming": False,
    }
    response = client.post(
        "/v1/query", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
    )
    assert response.status_code == 200
    assert response.json() == RESULT
    kwargs = run.await_args.kwargs  # pyright: ignore[reportOptionalMemberAccess]
    assert kwargs["model"] == "gemini-4-hydrogen-low"
    assert kwargs["binary"] == "/opt/agy"
    assert kwargs["sandbox"] is True
    assert Path(kwargs["cwd"]).parent == tmp_path.resolve() / ".agsrv-scratch"
    assert run.await_count == 1
    assert probe.await_count == 1  # cached for the query
    response = client.post(
        "/v1/query",
        headers=HEADERS,
        json={"agent": "agy", "prompt": "hi", "sandbox": False, "model": "m-1"},
    )
    assert response.status_code == 200
    kwargs = run.await_args.kwargs  # pyright: ignore[reportOptionalMemberAccess]
    assert kwargs["sandbox"] is False
    assert kwargs["model"] == "m-1"


def test_query_disabled_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With defaults, agy is disabled and never spawned."""
    run = AsyncMock(return_value=RESULT)
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(agy, "run_agy", run)
    monkeypatch.setattr(agy, "probe", probe)
    client = TestClient(create_app(Settings(api_key="key", workspace_root=tmp_path)))
    agents = client.get("/v1/agents", headers=HEADERS).json()["agy"]
    assert agents == {
        "enabled": False,
        "healthy": False,
        "default_model": None,
        "version": agents["version"],
        "supports": agents["supports"],
    }
    response = client.post(
        "/v1/query", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
    )
    assert response.status_code == 503
    run.assert_not_awaited()
    probe.assert_not_awaited()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("api_key", "x"),
        ("env", {"HOME": "/x"}),
        ("transport", "cli"),
        ("args", ["--dangerously-skip-permissions"]),
        ("model", "bad model!"),
        ("session_id", "s"),
    ],
)
def test_query_rejects_unknown_and_invalid_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    """Credentials, launcher arguments and invalid models are rejected."""
    run = AsyncMock(return_value=RESULT)
    monkeypatch.setattr(agy, "run_agy", run)
    client = TestClient(_app(tmp_path))
    body = {"agent": "agy", "prompt": "hi", field: value}
    assert client.post("/v1/query", headers=HEADERS, json=body).status_code == 422
    run.assert_not_awaited()


def test_query_policy_checks_before_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forbidden sandbox settings, bad timeouts and full disks spawn nothing."""
    run = AsyncMock(return_value=RESULT)
    monkeypatch.setattr(agy, "run_agy", run)
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    client = TestClient(_app(tmp_path, allow_unsandboxed=False, max_timeout_seconds=5))
    body = {"agent": "agy", "prompt": "hi"}
    response = client.post(
        "/v1/query", headers=HEADERS, json={**body, "sandbox": False}
    )
    assert response.status_code == 403
    response = client.post(
        "/v1/query", headers=HEADERS, json={**body, "timeout_seconds": 10}
    )
    assert response.status_code == 400

    def full(_target: object) -> os.statvfs_result:
        return os.statvfs_result((1,) * 10)

    monkeypatch.setattr(os, "fstatvfs", full)
    monkeypatch.setattr(os, "statvfs", full)
    assert client.post("/v1/query", headers=HEADERS, json=body).status_code == 503
    run.assert_not_awaited()


def test_query_probe_failure_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unhealthy probe is cached and rejects queries without spawning."""
    run = AsyncMock(return_value=RESULT)
    probe = AsyncMock(return_value=False)
    monkeypatch.setattr(agy, "run_agy", run)
    monkeypatch.setattr(agy, "probe", probe)
    client = TestClient(_app(tmp_path))
    body = {"agent": "agy", "prompt": "hi"}
    assert client.post("/v1/query", headers=HEADERS, json=body).status_code == 503
    assert client.post("/v1/query", headers=HEADERS, json=body).status_code == 503
    assert probe.await_count == 1
    run.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (agy.AgyModelError("model"), 400),
        (agy.AgyIncompatibleError("version"), 503),
        (agy.AgyProtocolError("eof"), 502),
        (RuntimeError("boom"), 502),
    ],
)
def test_query_error_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, code: int
) -> None:
    """Backend failures map to the specified HTTP statuses."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    monkeypatch.setattr(agy, "run_agy", AsyncMock(side_effect=error))
    client = TestClient(_app(tmp_path))
    response = client.post(
        "/v1/query", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
    )
    assert response.status_code == code


def test_query_timeout_504(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline returns 504 and the slot is held until cleanup ends."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    cleaned = asyncio.Event()

    async def slow(**_kwargs: object) -> dict[str, Any]:
        try:
            await asyncio.sleep(10)
        finally:
            cleaned.set()
        return RESULT

    monkeypatch.setattr(agy, "run_agy", slow)
    app = _app(tmp_path)
    client = TestClient(app)
    response = client.post(
        "/v1/query",
        headers=HEADERS,
        json={"agent": "agy", "prompt": "hi", "timeout_seconds": 0.1},
    )
    assert response.status_code == 504


@pytest.mark.asyncio
async def test_query_capacity_shared_with_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One slot is shared: a running job makes a query 429, then frees it."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    gate = asyncio.Event()
    calls = 0

    async def held(**_kwargs: object) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await gate.wait()
        return RESULT

    monkeypatch.setattr(agy, "run_agy", held)
    app = _app(tmp_path, agy_max_concurrency=1)
    manager = app.state.jobs
    manager.start()
    job = manager.submit(AgyQueryRequest(agent="agy", prompt="hi"), "Bearer key", None)
    for _ in range(100):
        if app.state.agy_semaphore.locked():
            break
        await asyncio.sleep(0.01)
    assert app.state.agy_semaphore.locked()
    request = _FakeRequest(app)
    body = AgyQueryRequest(agent="agy", prompt="hi", cwd=str(_other(tmp_path)))
    with pytest.raises(main.HTTPException) as excinfo:
        await main._agy_query(body, request)  # pyright: ignore[reportArgumentType]
    assert excinfo.value.status_code == 429
    # Discovery serves the cached value instead of waiting for the slot.
    app.state.agy_probe_expires = 0
    app.state.agy_healthy = True
    assert await main._agy_available(app) is True
    gate.set()
    await asyncio.wait_for(manager.tasks[job["job_id"]], 2)
    assert manager.get(job["job_id"], "Bearer key")["status"] == "succeeded"
    assert calls == 1
    await manager.stop()


def _other(tmp_path: Path) -> Path:
    other = tmp_path / "other"
    other.mkdir(exist_ok=True)
    return other


class _FakeRequest:
    def __init__(self, app: Any) -> None:  # ruff: ignore[any-type]
        self.app = app

    async def is_disconnected(self) -> bool:
        return False


@pytest.mark.asyncio
async def test_query_disconnect_returns_499(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client disconnect cancels the turn and answers 499."""
    app = _app(tmp_path)

    class Gone(_FakeRequest):
        async def is_disconnected(self) -> bool:
            return True

    async def forever() -> dict[str, Any]:
        await asyncio.sleep(10)
        return RESULT

    response = await main._with_disconnect(Gone(app), forever())  # pyright: ignore[reportArgumentType]
    assert getattr(response, "status_code", None) == 499

    async def cancelled() -> dict[str, Any]:
        await asyncio.sleep(0)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await main._with_disconnect(_FakeRequest(app), cancelled())  # pyright: ignore[reportArgumentType]
    _ = monkeypatch


@pytest.mark.asyncio
async def test_probe_coalesces_and_lease_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent readiness checks share one probe; a held lease is reused."""
    calls = 0

    async def probe(_binary: str, _lease: object = None) -> bool:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return True

    monkeypatch.setattr(agy, "probe", probe)
    app = _app(tmp_path)
    results = await asyncio.gather(main._agy_available(app), main._agy_available(app))
    assert results == [True, True]
    assert calls == 1
    app.state.agy_probe_expires = 0
    async with main._semaphore_slot(app.state.agy_semaphore) as lease:
        assert await main._agy_available(app, lease=lease) is True
    assert calls == 2
    assert not app.state.agy_semaphore.locked()


@pytest.mark.asyncio
async def test_jobs_run_agy_and_map_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Jobs share the runner, persist results and map backend errors."""
    run = AsyncMock(return_value=RESULT)
    monkeypatch.setattr(agy, "run_agy", run)
    app = _app(tmp_path, agy_model="gemini-4-hydrogen-low")
    manager = app.state.jobs
    manager.start()
    body = AgyQueryRequest(agent="agy", prompt="hi", sandbox=False)
    job = manager.submit(body, "Bearer key", "key-1")
    await asyncio.wait_for(manager.tasks[job["job_id"]], 2)
    assert manager.get(job["job_id"], "Bearer key")["result"] == RESULT
    assert run.await_args.kwargs["sandbox"] is False  # pyright: ignore[reportOptionalMemberAccess]
    assert run.await_args.kwargs["model"] == "gemini-4-hydrogen-low"  # pyright: ignore[reportOptionalMemberAccess]
    # Replaying the idempotency key never dispatches another prompt.
    replay = manager.submit(body, "Bearer key", "key-1")
    assert replay["job_id"] == job["job_id"]
    assert run.await_count == 1
    for error, code in (
        (agy.AgyModelError("m"), "model_unsupported"),
        (agy.AgyUnavailableError("u"), "agent_unavailable"),
        (agy.AgyProtocolError("p"), "agent_protocol_error"),
    ):
        monkeypatch.setattr(agy, "run_agy", AsyncMock(side_effect=error))
        failed = manager.submit(body, "Bearer key", None)
        await asyncio.wait_for(manager.tasks[failed["job_id"]], 2)
        record = manager.get(failed["job_id"], "Bearer key")
        assert record["status"] == "failed"
        assert record["error"]["code"] == code
    app.state.settings = replace(app.state.settings, agy_enabled=False)
    disabled = manager.submit(body, "Bearer key", None)
    await asyncio.wait_for(manager.tasks[disabled["job_id"]], 2)
    assert manager.get(disabled["job_id"], "Bearer key")["error"]["code"] == (
        "agent_unavailable"
    )
    await manager.stop()


def test_job_rejects_forbidden_sandbox(tmp_path: Path) -> None:
    """Jobs apply the sandbox policy before creating a record."""
    client = TestClient(_app(tmp_path, allow_unsandboxed=False))
    response = client.post(
        "/v1/jobs",
        headers=HEADERS,
        json={"agent": "agy", "prompt": "hi", "sandbox": False},
    )
    assert response.status_code == 403


def test_lifespan_shuts_down_agy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """App shutdown stops active agy children."""
    shutdown = AsyncMock()
    monkeypatch.setattr(agy, "shutdown", shutdown)
    with TestClient(_app(tmp_path)):
        pass
    shutdown.assert_awaited_once()


def test_sandbox_checks_use_real_home_under_redirected_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sandboxed agy queries and jobs consult real_home(), not HOME."""
    workspace = tmp_path / "work"
    workspace.mkdir()
    real_home_dir = tmp_path / "real_home"
    real_home_dir.mkdir()
    monkeypatch.setattr(agy, "real_home", lambda: real_home_dir)
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    run = AsyncMock(return_value=RESULT)
    monkeypatch.setattr(agy, "run_agy", run)

    def forbidden(*_args: object) -> object:
        msg = "agy must not consult service_home()"
        raise AssertionError(msg)

    monkeypatch.setattr("agsrv.security.service_home", forbidden)
    # Build the app before redirecting HOME into the workspace so Settings
    # still validates Path.home(), then redirect HOME to overlap cwd.
    app = _app(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    with TestClient(app) as client:
        query_resp = client.post(
            "/v1/query", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
        )
        assert query_resp.status_code == 200
        assert run.await_args is not None
        assert run.await_args.kwargs["sandbox"] is True

        job_resp = client.post(
            "/v1/jobs", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
        )
        assert job_resp.status_code == 202
        job_id = job_resp.json()["job_id"]
        status_resp: dict[str, Any] = {}
        for _ in range(100):
            status_resp = client.get(f"/v1/jobs/{job_id}", headers=HEADERS).json()
            if status_resp["status"] == "succeeded":
                break
            time.sleep(0.01)
        assert status_resp["status"] == "succeeded"

        # Empty/relative HOME still does not break sandboxed agy requests.
        monkeypatch.setenv("HOME", "relative/home")
        assert (
            client.post(
                "/v1/query", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
            ).status_code
            == 200
        )

        # Unresolvable real_home() fails closed with 503 before spawn.
        def missing_home() -> Path:
            msg = "unknown uid"
            raise agy.AgyUnavailableError(msg)

        monkeypatch.setattr(agy, "real_home", missing_home)
        before_calls = run.await_count
        assert (
            client.post(
                "/v1/query", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
            ).status_code
            == 503
        )
        assert (
            client.post(
                "/v1/jobs", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
            ).status_code
            == 503
        )
        assert run.await_count == before_calls

    # cwd overlapping real_home()/.cache is rejected with 403 even when HOME
    # is redirected elsewhere.
    real_cache = real_home_dir / ".cache"
    real_cache.mkdir()
    monkeypatch.setattr(agy, "real_home", lambda: real_home_dir)
    monkeypatch.setenv("HOME", str(tmp_path / "other_home"))
    cache_app = _app(real_cache)
    with TestClient(cache_app) as client:
        assert (
            client.post(
                "/v1/query", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/v1/jobs", headers=HEADERS, json={"agent": "agy", "prompt": "hi"}
            ).status_code
            == 403
        )


def test_settings_guards_real_home_when_home_redirected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings rejects workspace_root containing real_home(), if resolvable."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "redirected_home"))
    monkeypatch.setattr(agy, "real_home", lambda: workspace / "real_home")
    with pytest.raises(
        ValueError,
        match="AGSRV_WORKSPACE_ROOT must not contain the service home directory",
    ):
        Settings(api_key="key", workspace_root=workspace)

    def unavailable() -> Path:
        msg = "unknown uid"
        raise agy.AgyUnavailableError(msg)

    monkeypatch.setattr(agy, "real_home", unavailable)
    settings = Settings(api_key="key", workspace_root=workspace)
    assert settings.workspace_root == workspace


@pytest.mark.asyncio
async def test_lifespan_stops_jobs_and_pumps_before_agy_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lifespan stops jobs and drains detached pumps before agy.shutdown()."""
    order: list[str] = []
    app = _app(tmp_path)
    original_stop = app.state.jobs.stop

    async def tracked_stop(*, release_lock: bool) -> None:
        order.append("jobs.stop")
        await original_stop(release_lock=release_lock)

    monkeypatch.setattr(app.state.jobs, "stop", tracked_stop)
    monkeypatch.setattr(
        agy, "shutdown", AsyncMock(side_effect=lambda: order.append("agy.shutdown"))
    )

    async def pump() -> None:
        await asyncio.sleep(0)
        order.append("pump_done")

    async with main._lifespan(app):
        task = asyncio.create_task(pump())
        main._pump_tasks.add(task)
        task.add_done_callback(main._pump_tasks.discard)

    assert order == ["jobs.stop", "pump_done", "agy.shutdown"]


@pytest.mark.asyncio
async def test_lifespan_shutdown_interrupts_active_agy_job_cleanly(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Graceful shutdown sends session/cancel and marks active jobs interrupted."""
    fake.scenario("cancel")
    app = _app(fake.cwd, agy_bin=fake.binary, agy_max_concurrency=2)
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    async with main._lifespan(app):
        job = app.state.jobs.submit(
            AgyQueryRequest(agent="agy", prompt="hi", sandbox=False),
            "Bearer key",
            "idem-shutdown",
        )
        for _ in range(200):
            if "session/prompt" in fake.methods():
                break
            await asyncio.sleep(0.02)
        assert "session/prompt" in fake.methods()

    assert "session/cancel" in fake.methods()
    record = app.state.jobs.get(job["job_id"], "Bearer key")
    assert record["status"] == "interrupted"
    assert record["error"]["code"] == "server_interrupted"


@pytest.mark.asyncio
async def test_silent_turn_is_empty_result(fake: Fake) -> None:
    """A turn with no text and no denials is an error, not a success."""
    fake.scenario("ok", silent="1")
    result = await fake.run()
    assert result["result"] is None
    assert result["is_error"] is True
    assert result["error_code"] == "empty_result"
    assert result["permission_denials"] == 0


@pytest.mark.asyncio
async def test_silent_turn_after_denials_is_permission_denied(fake: Fake) -> None:
    """Denied permissions with no result surface at the top level."""
    options = [{"optionId": "no", "kind": "reject_once"}]
    fake.scenario("permission", options=json.dumps(options), silent="1")
    result = await fake.run()
    assert result["is_error"] is True
    assert result["error_code"] == "permission_denied"
    assert result["permission_denials"] == 1


@pytest.mark.parametrize(
    ("text", "denials", "expected"),
    [
        ("hi", 0, None),
        ("hi", 3, None),
        (None, 0, "empty_result"),
        (None, 2, "permission_denied"),
    ],
)
def test_guard_code(text: str | None, denials: int, expected: str | None) -> None:
    """Classify empty turns."""
    assert agy.guard_code(text, denials) == expected


# --- Usage / rate limits ---------------------------------------------------------

USAGE_RAW: dict[str, Any] = {
    "status": "SUCCESS",
    "command": {
        "name": "usage",
        "data": {
            "groups": [
                {
                    "name": "Gemini Models",
                    "buckets": [
                        {
                            "id": "gemini-weekly",
                            "window": "weekly",
                            "remaining_fraction": 0.25,
                            "reset_time": "2026-12-08T19:02:11Z",
                        },
                        {
                            "id": "gemini-5h",
                            "window": "5h",
                            "remaining_fraction": 1,
                            "reset_time": "2026-12-03T11:02:11Z",
                        },
                        {"id": "x", "window": "daily", "remaining_fraction": 0.5},
                        {"id": "y", "window": "weekly", "remaining_fraction": 1.5},
                        {"id": "z", "window": "weekly", "remaining_fraction": True},
                        {"id": "w", "remaining_fraction": 0.5},
                        {"id": "v", "window": "weekly", "remaining_fraction": "0.5"},
                        "junk",
                    ],
                },
                {"name": 42, "buckets": "nope"},
                "junk",
                {
                    "buckets": [
                        {
                            "window": "5h",
                            "remaining_fraction": 0,
                            "disabled": True,
                            "reset_time": 7,
                        }
                    ]
                },
                {
                    "name": "Stale",
                    "buckets": [
                        {
                            "window": "5h",
                            "remaining_fraction": 0.5,
                            "reset_time": "unknown",
                        }
                    ],
                },
            ]
        },
    },
}


def test_parse_usage() -> None:
    """Groups and buckets normalize; malformed entries are dropped."""
    result = agy.parse_usage(USAGE_RAW)
    assert result["available"] is True
    assert result["raw"] == USAGE_RAW
    gemini, unnamed, empty, stale = result["groups"]
    assert gemini["name"] == "Gemini Models"
    assert gemini["seven_day"] == {
        "used_percent": 75.0,
        "remaining_fraction": 0.25,
        "resets_at": "2026-12-08T19:02:11Z",
        "disabled": False,
    }
    assert gemini["five_hour"]["used_percent"] == pytest.approx(0.0)
    assert unnamed == {"name": None, "five_hour": None, "seven_day": None}
    assert empty["five_hour"] == {
        "used_percent": 100.0,
        "remaining_fraction": 0.0,
        "resets_at": None,
        "disabled": True,
    }
    assert empty["seven_day"] is None
    assert stale["five_hour"] == {
        "used_percent": 50.0,
        "remaining_fraction": 0.5,
        "resets_at": None,
        "disabled": False,
    }


def test_parse_usage_unavailable() -> None:
    """Empty, failed and structurally wrong payloads are unavailable."""
    payloads: list[dict[str, Any]] = [
        {},
        {"status": "FAILURE", "command": {"data": {"groups": []}}},
        {"status": "SUCCESS"},
        {"status": "SUCCESS", "command": "nope"},
        {"status": "SUCCESS", "command": {"data": "nope"}},
        {"status": "SUCCESS", "command": {"data": {"groups": "nope"}}},
    ]
    for raw in payloads:
        result = agy.parse_usage(raw)
        assert result["available"] is False
        assert result["groups"] == []
    empty = agy.parse_usage({
        "status": "SUCCESS",
        "command": {"data": {"groups": [{"name": "x", "buckets": []}]}},
    })
    assert empty["available"] is False
    assert empty["groups"] == [{"name": "x", "five_hour": None, "seven_day": None}]


def _usage_binary(tmp_path: Path, body: str) -> str:
    binary = tmp_path / "agy-usage"
    binary.write_text(f"#!{sys.executable}\n{body}")
    binary.chmod(0o700)
    return str(binary)


@pytest.mark.asyncio
async def test_read_usage(tmp_path: Path) -> None:
    """The usage child returns its envelope only on a clean JSON exit."""
    payload = json.dumps(USAGE_RAW)
    ok = _usage_binary(tmp_path, f"import sys; sys.stdout.write({payload!r})")
    assert await agy.read_usage(ok) == USAGE_RAW
    fail = _usage_binary(tmp_path, "import sys; sys.exit(3)")
    assert await agy.read_usage(fail) == {}
    junk = _usage_binary(tmp_path, "import sys; sys.stdout.write('not json')")
    assert await agy.read_usage(junk) == {}
    listing = _usage_binary(tmp_path, "import sys; sys.stdout.write('[1]')")
    assert await agy.read_usage(listing) == {}
    assert await agy.read_usage(str(tmp_path / "missing")) == {}


def _sleeping_usage_binary(tmp_path: Path) -> tuple[str, Path]:
    pid_file = tmp_path / "usage.pid"
    binary = _usage_binary(
        tmp_path,
        f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n",
    )
    return binary, pid_file


def _pid_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _read_pid(pid_file: Path) -> int | None:
    if pid_file.exists():
        text = pid_file.read_text(encoding="utf-8")
        return int(text) if text else None
    return None


async def _wait_for_pid(pid_file: Path) -> int:
    for _ in range(200):
        pid = await asyncio.to_thread(_read_pid, pid_file)
        if pid is not None:
            return pid
        await asyncio.sleep(0.05)
    msg = "usage child never started"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_read_usage_cancel_reaps_child(tmp_path: Path) -> None:
    """Cancelling read_usage terminates and reaps the real child."""
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    task = asyncio.create_task(agy.read_usage(binary))
    pid = await _wait_for_pid(pid_file)
    assert len(agy._active) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _pid_gone(pid)
    assert not agy._active


def _flooding_usage_binary(tmp_path: Path) -> tuple[str, Path]:
    pid_file = tmp_path / "usage.pid"
    binary = _usage_binary(
        tmp_path,
        "import os, signal, sys\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "chunk = b'x' * 65536\n"
        "while True:\n"
        "    sys.stdout.buffer.write(chunk)\n"
        "    sys.stdout.buffer.flush()\n",
    )
    return binary, pid_file


@pytest.mark.asyncio
async def test_read_usage_cancel_drains_flooding_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child flooding stdout is still reaped promptly after cancellation."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.5)
    binary, pid_file = _flooding_usage_binary(tmp_path)
    task = asyncio.create_task(agy.read_usage(binary))
    pid = await _wait_for_pid(pid_file)
    await asyncio.sleep(0.3)  # let the pipe fill past the reader's limit
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
    assert _pid_gone(pid)
    assert not agy._active


def test_agy_rate_limits_timeout_with_flooding_child_returns_504(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A route timeout over a stdout-flooding child still answers 504."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.5)
    # Lift the cap so the route deadline, not the cap, ends the flood.
    monkeypatch.setattr(agy, "USAGE_STDOUT_MAX_BYTES", 1 << 60)
    binary, pid_file = _flooding_usage_binary(tmp_path)
    app = _app(tmp_path, agy_max_concurrency=1)
    app.state.settings = replace(
        app.state.settings, agy_bin=binary, max_timeout_seconds=1.0
    )
    client = TestClient(app)
    url = "/v1/agents/agy/rate-limits"
    assert client.get(url, headers=HEADERS).status_code == 504
    pid = _read_pid(pid_file)
    assert pid is not None
    assert _pid_gone(pid)
    assert not agy._active
    assert client.get(url, headers=HEADERS).status_code == 504


def _escaped_holder_usage_binary(tmp_path: Path) -> tuple[str, Path, Path]:
    """Leader ignoring SIGTERM plus a descendant in another group holding stdout."""
    pid_file = tmp_path / "usage.pid"
    holder_file = tmp_path / "holder.pid"
    holder = (
        f"import os, time\nopen({str(holder_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(20)\n"
    )
    binary = _usage_binary(
        tmp_path,
        "import os, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"subprocess.Popen([sys.executable, '-c', {holder!r}],\n"
        "                 start_new_session=True)\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n",
    )
    return binary, pid_file, holder_file


def _kill_quietly(pid: int | None) -> None:
    if pid is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_read_usage_cancel_bounded_when_escaped_descendant_holds_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The leader is reaped without waiting for a held-open stdout pipe."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.5)
    binary, pid_file, holder_file = _escaped_holder_usage_binary(tmp_path)
    task = asyncio.create_task(agy.read_usage(binary))
    holder_pid = None
    try:
        pid = await _wait_for_pid(pid_file)
        holder_pid = await _wait_for_pid(holder_file)
        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert time.monotonic() - started < 5
        assert _pid_gone(pid)
        assert not _pid_gone(holder_pid)
        assert not agy._active
    finally:
        _kill_quietly(holder_pid)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_agy_rate_limits_timeout_with_escaped_descendant_returns_504(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A route timeout answers 504 and frees the slot despite a held pipe."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.5)
    binary, pid_file, holder_file = _escaped_holder_usage_binary(tmp_path)
    app = _app(tmp_path, agy_max_concurrency=1)
    app.state.settings = replace(
        app.state.settings, agy_bin=binary, max_timeout_seconds=1.0
    )
    client = TestClient(app)
    url = "/v1/agents/agy/rate-limits"
    try:
        started = time.monotonic()
        assert client.get(url, headers=HEADERS).status_code == 504
        assert time.monotonic() - started < 8
        holder_pid = _read_pid(holder_file)
        pid = _read_pid(pid_file)
        assert holder_pid is not None
        assert pid is not None
        assert _pid_gone(pid)
        assert not _pid_gone(holder_pid)
        assert not agy._active
        payload = json.dumps(USAGE_RAW)
        app.state.settings = replace(
            app.state.settings,
            agy_bin=_usage_binary(
                tmp_path, f"import sys; sys.stdout.write({payload!r})"
            ),
        )
        assert client.get(url, headers=HEADERS).status_code == 200
    finally:
        _kill_quietly(_read_pid(holder_file))


def test_agy_rate_limits_timeout_reaps_child_and_frees_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A route timeout kills the real usage child and the slot is reusable."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    app = _app(tmp_path, agy_max_concurrency=1)
    app.state.settings = replace(
        app.state.settings, agy_bin=binary, max_timeout_seconds=1.0
    )
    client = TestClient(app)
    url = "/v1/agents/agy/rate-limits"
    assert client.get(url, headers=HEADERS).status_code == 504
    pid = _read_pid(pid_file)
    assert pid is not None
    assert _pid_gone(pid)
    assert not agy._active
    payload = json.dumps(USAGE_RAW)
    app.state.settings = replace(
        app.state.settings,
        agy_bin=_usage_binary(tmp_path, f"import sys; sys.stdout.write({payload!r})"),
    )
    assert client.get(url, headers=HEADERS).status_code == 200


def test_agy_rate_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Usage endpoint reads windows, caches, and maps errors like Muse's."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    read = AsyncMock(return_value=USAGE_RAW)
    monkeypatch.setattr(agy, "read_usage", read)
    app = _app(tmp_path)
    client = TestClient(app)
    url = "/v1/agents/agy/rate-limits"
    response = client.get(url, headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["groups"][0]["seven_day"]["used_percent"] == pytest.approx(75.0)
    assert body["backend"] == USAGE_RAW
    assert client.get(url, headers=HEADERS).json() == body
    read.assert_awaited_once()
    app.state.agy_usage_expires = 0
    read.return_value = {}
    assert client.get(url, headers=HEADERS).json()["available"] is False
    app.state.agy_usage_expires = 0
    read.side_effect = RuntimeError("error")
    assert client.get(url, headers=HEADERS).status_code == 502
    app.state.settings = replace(app.state.settings, agy_enabled=False)
    assert client.get(url, headers=HEADERS).status_code == 503
    app.state.settings = replace(app.state.settings, agy_enabled=True)
    app.state.agy_healthy = False
    assert client.get(url, headers=HEADERS).status_code == 503


def test_agy_rate_limits_unhealthy_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed probe is 503 and a hanging read is 504."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=False))
    app = _app(tmp_path)
    client = TestClient(app)
    url = "/v1/agents/agy/rate-limits"
    assert client.get(url, headers=HEADERS).status_code == 503
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))

    async def hang(_binary: str, **_kwargs: object) -> dict[str, Any]:
        await asyncio.sleep(60)
        return {}

    monkeypatch.setattr(agy, "read_usage", hang)
    app.state.settings = replace(app.state.settings, max_timeout_seconds=0.05)
    app.state.agy_probe_expires = 0
    assert client.get(url, headers=HEADERS).status_code == 504


def _stdout_fd(process: asyncio.subprocess.Process) -> int:
    handle: Any = process
    transport: Any = handle._transport
    return int(transport.get_pipe_transport(1).get_extra_info("pipe").fileno())


def _fd_target(fd: int) -> str:
    try:
        return str(Path(f"/proc/self/fd/{fd}").readlink())
    except OSError:
        return "closed"


@pytest.mark.asyncio
async def test_terminate_closes_stdout_when_sigterm_leader_exits_but_pipe_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGTERM-responsive leader with an escaped holder leaves no open descriptor."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.4)
    pid_file = tmp_path / "leader.pid"
    holder_file = tmp_path / "holder.pid"
    holder = (
        f"import os, time\nopen({str(holder_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(20)\n"
    )
    script = (
        "import os, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {holder!r}],\n"
        "                 start_new_session=True)\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    holder_pid = None
    try:
        await _wait_for_pid(pid_file)
        holder_pid = await _wait_for_pid(holder_file)
        fd = _stdout_fd(process)
        before = _fd_target(fd)
        assert before.startswith("pipe:")
        agy._active.add(process)
        await asyncio.wait_for(agy._terminate(process, drain=True), 10)
        await asyncio.sleep(0)  # transport.close() releases the fd on the next tick
        assert _fd_target(fd) != before
        assert not _pid_gone(holder_pid)
        assert process.returncode == -signal.SIGTERM
        assert process not in agy._active
    finally:
        _kill_quietly(holder_pid)


def _ignore_signal(_process: object, _sig: object) -> None:
    """Stand-in for ``_signal_group`` so the leader survives every signal."""


async def _stuck_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> asyncio.subprocess.Process:
    """A leader that survives every signal agsrv sends (patched to no-ops)."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(agy, "_signal_group", _ignore_signal)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; print('up', flush=True); time.sleep(60)",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
        cwd=tmp_path,
    )
    assert process.stdout is not None
    await process.stdout.readline()
    return process


@pytest.mark.asyncio
async def test_terminate_hands_unreapable_leader_to_background_reaper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request-side wait is bounded; a reaper owns the leader afterwards."""
    process = await _stuck_leader(tmp_path, monkeypatch)
    agy._active.add(process)
    try:
        started = time.monotonic()
        await asyncio.wait_for(agy._terminate(process, drain=True), 10)
        assert time.monotonic() - started < 3 * 0.2 + 1.5
        # Still tracked, owned by exactly one reaper.
        assert process in agy._active
        reaper = agy._reapers[process]
        # Shutdown neither drops it nor starts a second reaper.
        await asyncio.wait_for(agy.shutdown(), 10)
        assert process in agy._active
        assert agy._reapers[process] is reaper
        assert not reaper.done()
    finally:
        os.kill(process.pid, signal.SIGKILL)
    await asyncio.wait_for(reaper, 10)
    assert process not in agy._active
    assert process not in agy._reapers
    assert process.returncode == -signal.SIGKILL


@pytest.mark.asyncio
async def test_read_usage_cancel_bounded_when_leader_outlives_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled read_usage returns in bounded time with the leader still owned."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.2)
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    task = asyncio.create_task(agy.read_usage(binary))
    pid = await _wait_for_pid(pid_file)
    monkeypatch.setattr(agy, "_signal_group", _ignore_signal)
    try:
        task.cancel()
        started = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert time.monotonic() - started < 3 * 0.2 + 1.5
        assert not _pid_gone(pid)
        (process,) = agy._active
        reaper = agy._reapers[process]
    finally:
        _kill_quietly(pid)
    await asyncio.wait_for(reaper, 10)
    assert not agy._active
    assert not agy._reapers


@pytest.mark.asyncio
async def test_read_usage_over_cap_returns_empty_and_reaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Output beyond the cap fails closed and the flooding child is reaped."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    monkeypatch.setattr(agy, "USAGE_STDOUT_MAX_BYTES", 128 * 1024)
    binary, pid_file = _flooding_usage_binary(tmp_path)
    task = asyncio.create_task(agy.read_usage(binary))
    try:
        assert await asyncio.wait_for(task, 10) == {}
    finally:
        _kill_quietly(_read_pid(pid_file))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    pid = _read_pid(pid_file)
    assert pid is not None
    assert _pid_gone(pid)
    assert not agy._active


@pytest.mark.asyncio
async def test_read_usage_parses_json_split_into_many_chunks(tmp_path: Path) -> None:
    """Small chunks are reassembled; output exactly at the cap is accepted."""
    payload = json.dumps(USAGE_RAW)
    binary = _usage_binary(
        tmp_path,
        "import sys, time\n"
        f"data = {payload!r}\n"
        "for i in range(0, len(data), 7):\n"
        "    sys.stdout.write(data[i:i + 7])\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.001)\n",
    )
    assert await agy.read_usage(binary) == USAGE_RAW


@pytest.mark.asyncio
async def test_shutdown_during_request_cleanup_shares_single_reaper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shutdown overlapping request cleanup's first grace joins its one owner."""
    process = await _stuck_leader(tmp_path, monkeypatch)
    created: list[object] = []
    real_reaper = agy._reap_eventually

    async def counting(proc: asyncio.subprocess.Process) -> None:
        created.append(proc)
        await real_reaper(proc)

    monkeypatch.setattr(agy, "_reap_eventually", counting)
    agy._active.add(process)
    request = asyncio.create_task(agy._shielded(agy._terminate(process, drain=True)))
    try:
        await asyncio.sleep(0.05)  # request cleanup is inside its first grace
        assert not request.done()
        await asyncio.wait_for(agy.shutdown(), 10)
        await asyncio.wait_for(request, 10)
        assert len(created) == 1
        assert process in agy._active
        reaper = agy._reapers[process]
        assert not reaper.done()
    finally:
        os.kill(process.pid, signal.SIGKILL)
    await asyncio.wait_for(reaper, 10)
    assert len(created) == 1
    assert not agy._active
    assert not agy._reapers


def _slow_spawn(
    monkeypatch: pytest.MonkeyPatch, *, fail: bool = False
) -> tuple[asyncio.Event, list[int]]:
    """Patch exec so the child starts but the handoff to the caller is delayed."""
    release = asyncio.Event()
    pids: list[int] = []
    real = asyncio.create_subprocess_exec

    async def slow(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        process = await real(*args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]
        pids.append(process.pid)
        await release.wait()  # pipe setup still unfinished
        if fail:
            process.kill()
            await process.wait()
            msg = "spawn failed"
            raise OSError(msg)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow)
    return release, pids


@pytest.mark.asyncio
async def test_read_usage_cancel_at_spawn_handoff_reaps_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling mid-spawn still tracks, terminates, and reaps the child."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch)
    task = asyncio.create_task(agy.read_usage(binary))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        release.set()
        started = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert time.monotonic() - started < 4 * 0.3 + 1.5
        assert _pid_gone(pids[0])
        assert not agy._active
        assert not agy._reapers
    finally:
        _kill_quietly(pids[0] if pids else None)
        release.set()


@pytest.mark.asyncio
async def test_shutdown_waits_for_reclaimed_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shutdown covers a child whose spawn finishes after the request is gone."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch)
    task = asyncio.create_task(agy.read_usage(binary))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        await asyncio.sleep(0.05)
        assert agy._reclaims
        stopping = asyncio.create_task(agy.shutdown())
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.wait_for(stopping, 10)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert _pid_gone(pids[0])
        assert not agy._active
        assert not agy._reclaims
    finally:
        _kill_quietly(pids[0] if pids else None)
        release.set()


@pytest.mark.asyncio
async def test_read_usage_cancel_with_failed_spawn_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spawn that fails after the request was cancelled owns no child."""
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch, fail=True)
    task = asyncio.create_task(agy.read_usage(binary))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert not agy._active
        assert not agy._reclaims
    finally:
        _kill_quietly(pids[0] if pids else None)


@pytest.mark.asyncio
async def test_read_usage_absurdly_deep_json_fails_closed(tmp_path: Path) -> None:
    """Parser recursion exhaustion is unavailable, not an unhandled error."""
    binary = _usage_binary(tmp_path, "import sys; sys.stdout.write('[' * 200000)")
    assert await agy.read_usage(binary) == {}


def test_agy_rate_limits_unserializable_envelope_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deeply nested envelope never yields (or caches) an HTTP 500."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    nested = "[" * 300 + "]" * 300
    binary = _usage_binary(
        tmp_path,
        f"import sys; sys.stdout.write('{{\"deep\": {nested}}}')",
    )
    app = _app(tmp_path)
    app.state.settings = replace(app.state.settings, agy_bin=binary)
    client = TestClient(app, raise_server_exceptions=False)
    url = "/v1/agents/agy/rate-limits"
    first = client.get(url, headers=HEADERS)
    assert first.status_code == 200
    assert first.json()["available"] is False
    second = client.get(url, headers=HEADERS)
    assert second.status_code == 200
    assert second.json() == first.json()


def test_agy_rate_limits_lone_surrogate_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An envelope the response encoder rejects is neither a 500 nor cached."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    binary = _usage_binary(
        tmp_path, 'import sys; sys.stdout.write(r\'{"message":"\\ud800"}\')'
    )
    app = _app(tmp_path)
    app.state.settings = replace(app.state.settings, agy_bin=binary)
    client = TestClient(app, raise_server_exceptions=False)
    url = "/v1/agents/agy/rate-limits"
    first = client.get(url, headers=HEADERS)
    assert first.status_code == 200
    assert first.json()["available"] is False
    second = client.get(url, headers=HEADERS)
    assert second.status_code == 200
    assert second.json() == first.json()


def _counting_sleeper(tmp_path: Path) -> tuple[str, Path]:
    """A usage CLI that records each start (its pid) and then hangs."""
    starts = tmp_path / "starts.log"
    binary = _usage_binary(
        tmp_path,
        f"import os, time\nopen({str(starts)!r}, 'a').write(str(os.getpid()) + '\\n')\n"
        "time.sleep(60)\n",
    )
    return binary, starts


def _started(starts: Path) -> list[int]:
    if not starts.exists():
        return []
    return [int(line) for line in starts.read_text(encoding="utf-8").split()]


def _ok_binary(tmp_path: Path) -> str:
    payload = json.dumps(USAGE_RAW)
    return _usage_binary(tmp_path, f"import sys; sys.stdout.write({payload!r})")


def _succeeds_eventually(client: TestClient, url: str) -> int:
    status = 0
    for _ in range(100):
        status = client.get(url, headers=HEADERS).status_code
        if status == 200:
            break
        time.sleep(0.05)
    return status


def test_agy_rate_limits_slot_follows_unreaped_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No second child starts while the first request's leader is unreaped."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(agy, "_signal_group", _ignore_signal)
    binary, starts = _counting_sleeper(tmp_path)
    app = _app(tmp_path, agy_max_concurrency=1)
    app.state.settings = replace(
        app.state.settings, agy_bin=binary, max_timeout_seconds=1.0
    )
    url = "/v1/agents/agy/rate-limits"
    try:
        with TestClient(app) as client:
            assert client.get(url, headers=HEADERS).status_code == 504
            (pid,) = _started(starts)
            assert not _pid_gone(pid)
            assert client.get(url, headers=HEADERS).status_code == 429
            assert _started(starts) == [pid]
            os.kill(pid, signal.SIGKILL)
            app.state.settings = replace(
                app.state.settings, agy_bin=_ok_binary(tmp_path)
            )
            assert _succeeds_eventually(client, url) == 200
            assert not agy._active
    finally:
        for pid in _started(starts):
            _kill_quietly(pid)


def test_agy_rate_limits_slot_follows_pending_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No second child starts while the first request's spawn is still pending."""
    monkeypatch.setattr(agy, "probe", AsyncMock(return_value=True))
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.2)
    gate = threading.Event()
    pids: list[int] = []
    real = asyncio.create_subprocess_exec

    async def gated(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        process = await real(*args, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]
        pids.append(process.pid)
        for _ in range(500):
            if gate.is_set():
                break
            await asyncio.sleep(0.02)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", gated)
    binary, _ = _sleeping_usage_binary(tmp_path)
    app = _app(tmp_path, agy_max_concurrency=1)
    app.state.settings = replace(
        app.state.settings, agy_bin=binary, max_timeout_seconds=0.5
    )
    url = "/v1/agents/agy/rate-limits"
    try:
        with TestClient(app) as client:
            assert client.get(url, headers=HEADERS).status_code == 504
            assert len(pids) == 1
            assert client.get(url, headers=HEADERS).status_code == 429
            assert len(pids) == 1
            gate.set()
            app.state.settings = replace(
                app.state.settings, agy_bin=_ok_binary(tmp_path)
            )
            assert _succeeds_eventually(client, url) == 200
            assert len(pids) >= 2
            assert _pid_gone(pids[0])
    finally:
        gate.set()
        for pid in pids:
            _kill_quietly(pid)


async def _locked_lease() -> tuple[asyncio.Semaphore, main._SlotLease]:
    semaphore = asyncio.Semaphore(1)
    await semaphore.acquire()
    return semaphore, main._SlotLease(semaphore)


async def _until_free(semaphore: asyncio.Semaphore) -> None:
    for _ in range(200):
        if not semaphore.locked():
            return
        await asyncio.sleep(0.05)
    msg = "slot never released"
    raise AssertionError(msg)


@pytest.mark.asyncio
async def test_read_usage_keeps_lease_through_double_cancel_until_spawn_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second cancellation cannot return the slot while the spawn is pending."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch)
    semaphore, lease = await _locked_lease()
    task = asyncio.create_task(agy.read_usage(binary, lease))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()  # ends the reclaim wait early
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert lease.claimed
        assert semaphore.locked()
        release.set()
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert _pid_gone(pids[0])
        assert not agy._active
    finally:
        _kill_quietly(pids[0] if pids else None)
        release.set()


@pytest.mark.asyncio
async def test_read_usage_releases_lease_when_spawn_fails_after_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slot returns when the pending spawn turns out to own no child."""
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch, fail=True)
    semaphore, lease = await _locked_lease()
    task = asyncio.create_task(agy.read_usage(binary, lease))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        assert semaphore.locked() or not lease.claimed
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert lease.claimed
        await asyncio.wait_for(_until_free(semaphore), 10)
    finally:
        _kill_quietly(pids[0] if pids else None)
        release.set()


@pytest.mark.asyncio
async def test_read_usage_keeps_lease_when_reclaimer_is_cancelled_mid_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled reclaimer cannot free a slot whose child is still being spawned."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch)
    semaphore, lease = await _locked_lease()
    task = asyncio.create_task(agy.read_usage(binary, lease))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        await asyncio.sleep(0.05)
        for reclaim in list(agy._reclaims):
            reclaim.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        await asyncio.sleep(0.3)
        assert semaphore.locked()  # the spawn has not ended, the child is live
        assert not _pid_gone(pids[0])
        release.set()
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert _pid_gone(pids[0])  # the slot returned only after the child died
        assert not agy._active
    finally:
        _kill_quietly(pids[0] if pids else None)
        release.set()


@pytest.mark.asyncio
async def test_read_usage_lease_follows_reaper_until_leader_is_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slot is held through the reaper hand-off and freed on reaping."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.2)
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    semaphore, lease = await _locked_lease()
    task = asyncio.create_task(agy.read_usage(binary, lease))
    pid = await _wait_for_pid(pid_file)
    monkeypatch.setattr(agy, "_signal_group", _ignore_signal)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert lease.claimed
        assert semaphore.locked()
        (process,) = agy._active
        reaper = agy._reapers[process]
        _kill_quietly(pid)
        await asyncio.wait_for(reaper, 10)
        await asyncio.wait_for(_until_free(semaphore), 10)
    finally:
        _kill_quietly(pid)


@pytest.mark.asyncio
async def test_lease_follows_owner_into_reaper_and_survives_reaper_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease attached to a cleanup owner moves on to the reaper it creates."""
    process = await _stuck_leader(tmp_path, monkeypatch)
    semaphore, lease = await _locked_lease()
    agy._active.add(process)
    terminating = asyncio.create_task(agy._terminate(process, drain=True))
    try:
        await asyncio.sleep(0.05)  # the owner is inside its first grace
        agy._release_when_gone(process, lease)
        await asyncio.wait_for(terminating, 10)
        await asyncio.sleep(0.05)
        assert semaphore.locked()  # the owner ended, the reaper took over
        reaper = agy._reapers[process]
        reaper.cancel()
        await asyncio.gather(reaper, return_exceptions=True)
        await asyncio.sleep(0.3)
        # Cancelling the reaper did not reap the leader: capacity stays held
        # and a successor reaper owns the process.
        assert semaphore.locked()
        assert process in agy._active
        assert agy._reapers[process] is not reaper
        os.kill(process.pid, signal.SIGKILL)
        await asyncio.wait_for(process.wait(), 10)
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert process not in agy._active
        assert not agy._reapers
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
        await process.wait()


@pytest.mark.asyncio
async def test_cancelled_cleanup_owner_keeps_live_leader_and_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling the cleanup owner mid-stop hands the live leader to a reaper."""
    process = await _stuck_leader(tmp_path, monkeypatch)
    semaphore, lease = await _locked_lease()
    agy._active.add(process)
    owner = asyncio.create_task(agy._cleanup_owner(process, drain=True))
    agy._reapers[process] = owner
    try:
        await asyncio.sleep(0.05)
        agy._release_when_gone(process, lease)
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)
        await asyncio.sleep(0.3)
        assert semaphore.locked()
        assert agy._reapers[process].get_name() == agy._REAPER_TASK
        os.kill(process.pid, signal.SIGKILL)
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert process not in agy._active
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
        await process.wait()


def _stalled_probe_binary(tmp_path: Path) -> tuple[str, Path, Path]:
    """An agy whose handshake succeeds, then ignores stdin close and lingers."""
    pid_file = tmp_path / "acp.pid"
    usage_marker = tmp_path / "usage.started"
    body = (
        "import json, os, sys, time\n"
        f"if sys.argv[1:2] == [{agy.USAGE_SUBCOMMAND!r}]:\n"
        f"    open({str(usage_marker)!r}, 'w').write('x')\n"
        f"    sys.stdout.write({json.dumps(json.dumps(USAGE_RAW))})\n"
        "    sys.exit(0)\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "request = json.loads(sys.stdin.readline())\n"
        f"result = {_init()!r}\n"
        "print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}),"
        " flush=True)\n"
        "time.sleep(60)\n"
    )
    return _usage_binary(tmp_path, body), pid_file, usage_marker


@pytest.mark.asyncio
async def test_cold_rate_limits_probe_keeps_slot_until_leader_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A passed handshake with stalled cleanup must not free the only slot."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(agy, "_signal_group", _ignore_signal)
    binary, pid_file, usage_marker = _stalled_probe_binary(tmp_path)
    app = _app(tmp_path, agy_bin=binary, agy_max_concurrency=1)
    url = "/v1/agents/agy/rate-limits"
    pid: int | None = None
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers=HEADERS,
        ) as http:
            response = await asyncio.wait_for(http.get(url), 20)
            pid = _read_pid(pid_file)
            assert response.status_code == 429
            assert not usage_marker.exists()  # no usage child beside the probe
            assert app.state.agy_utility_semaphore.locked()  # the live leader owns it
            assert not app.state.agy_semaphore.locked()  # work slots untouched
            again = await asyncio.wait_for(http.get(url), 20)
            assert again.status_code == 429
            assert not usage_marker.exists()
            assert pid is not None
            _kill_quietly(pid)
            await asyncio.wait_for(_until_free(app.state.agy_utility_semaphore), 10)
            assert not agy._active
    finally:
        _kill_quietly(pid or _read_pid(pid_file))


@pytest.mark.asyncio
async def test_listing_probe_and_turn_keep_slot_for_stalled_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The readiness listing and a turn also hold the slot through reaping."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(agy, "_signal_group", _ignore_signal)
    binary, pid_file, _ = _stalled_probe_binary(tmp_path)
    app = _app(tmp_path, agy_bin=binary, agy_max_concurrency=1)
    pid: int | None = None
    try:
        assert await asyncio.wait_for(main._agy_available(app), 20) is True
        pid = _read_pid(pid_file)
        assert app.state.agy_utility_semaphore.locked()
        assert pid is not None
        _kill_quietly(pid)
        await asyncio.wait_for(_until_free(app.state.agy_utility_semaphore), 10)
        assert not agy._active
    finally:
        _kill_quietly(pid or _read_pid(pid_file))


@pytest.mark.asyncio
async def test_timed_out_probe_keeps_slot_for_live_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe cancelled at its deadline does not free a slot its child holds."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(agy, "_signal_group", _ignore_signal)
    monkeypatch.setattr(main, "PROBE_TIMEOUT", 0.01)
    binary, pid_file, _ = _stalled_probe_binary(tmp_path)
    app = _app(tmp_path, agy_bin=binary, agy_max_concurrency=1)
    pid: int | None = None
    try:
        assert await asyncio.wait_for(main._agy_available(app), 20) is False
        pid = await _wait_for_pid(pid_file)
        await asyncio.sleep(0.5)
        assert app.state.agy_utility_semaphore.locked()
        _kill_quietly(pid)
        await asyncio.wait_for(_until_free(app.state.agy_utility_semaphore), 10)
    finally:
        _kill_quietly(pid or _read_pid(pid_file))


def test_query_route_refuses_turn_while_probe_child_holds_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that pinned the slot to a live child blocks the turn spawn."""

    async def pinning_probe(_binary: str, lease: Any = None) -> bool:  # ruff: ignore[any-type, unused-async]
        lease.claimed = True
        lease.pinned = True
        return True

    run = AsyncMock()
    monkeypatch.setattr(agy, "probe", pinning_probe)
    monkeypatch.setattr(agy, "run_agy", run)
    client = TestClient(_app(tmp_path))
    response = client.post(
        "/v1/query", json={"agent": "agy", "prompt": "x"}, headers=HEADERS
    )
    assert response.status_code == 429
    run.assert_not_called()


@pytest.mark.asyncio
async def test_shutdown_reclaim_deadline_is_shared_by_stalled_handoffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two stalled spawns share one deadline and keep their ownership."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    binary, _ = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch)
    tasks = [asyncio.create_task(agy.read_usage(binary)) for _ in range(2)]
    try:
        for _ in range(500):
            if len(pids) == 2:
                break
            await asyncio.sleep(0.02)
        for task in tasks:
            task.cancel()
        await asyncio.sleep(0.05)
        assert len(agy._reclaims) == 2
        pending = set(agy._reclaims)
        started = time.monotonic()
        await asyncio.wait_for(agy.shutdown(), 10)
        elapsed = time.monotonic() - started
        assert elapsed < 1.5 * 4 * 0.3
        assert elapsed >= 4 * 0.3 * 0.9
        assert agy._reclaims == pending  # still tracked, not cancelled
        assert not any(reclaim.done() for reclaim in pending)
        release.set()
        await asyncio.wait_for(asyncio.gather(*pending), 10)
        assert all(_pid_gone(pid) for pid in pids)
        assert not agy._active
    finally:
        for pid in pids:
            _kill_quietly(pid)
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_shutdown_stops_active_children_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stuck children are stopped under one shared bound, not one after another."""
    first = await _stuck_leader(tmp_path, monkeypatch)
    second = await _stuck_leader(tmp_path, monkeypatch)
    agy._active.update({first, second})
    reapers: list[asyncio.Task[None]] = []
    try:
        started = time.monotonic()
        await asyncio.wait_for(agy.shutdown(), 10)
        assert time.monotonic() - started < 0.65  # one 0.4s stop, not two
        reapers.extend(agy._reapers.values())
        assert len(reapers) == 2
    finally:
        os.kill(first.pid, signal.SIGKILL)
        os.kill(second.pid, signal.SIGKILL)
        await asyncio.wait_for(asyncio.gather(*reapers), 10)
    assert not agy._active


def _helper_usage_binary(tmp_path: Path, exit_code: int) -> tuple[str, Path]:
    """A usage CLI that leaves a same-group helper (stdio closed) and exits."""
    helper_file = tmp_path / "helper.pid"
    body = (
        "import subprocess, sys, time\n"
        "helper = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL)\n"
        f"open({str(helper_file)!r}, 'w').write(str(helper.pid))\n"
        f"sys.stdout.write({json.dumps(json.dumps(USAGE_RAW))})\n"
        f"sys.exit({exit_code})\n"
    )
    return _usage_binary(tmp_path, body), helper_file


def _helper_gone(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"  # a zombie is already dead


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_code", "expected"), [(0, USAGE_RAW), (3, {})])
async def test_read_usage_ordinary_exit_stops_same_group_helper(
    tmp_path: Path, exit_code: int, expected: dict[str, Any]
) -> None:
    """A helper left in the CLI's group dies with the request, not at shutdown."""
    binary, helper_file = _helper_usage_binary(tmp_path, exit_code)
    helper_pid = None
    try:
        assert await asyncio.wait_for(agy.read_usage(binary), 10) == expected
        helper_pid = _read_pid(helper_file)
        assert helper_pid is not None
        for _ in range(100):
            if _helper_gone(helper_pid):
                break
            await asyncio.sleep(0.05)
        assert _helper_gone(helper_pid)
        assert not agy._active
        assert not agy._reapers
    finally:
        _kill_quietly(helper_pid or _read_pid(helper_file))


@pytest.mark.asyncio
async def test_read_usage_ordinary_exit_without_helpers_skips_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With an empty group the exit path starts no cleanup owner at all."""
    terminate = AsyncMock()
    monkeypatch.setattr(agy, "_terminate", terminate)
    assert await agy.read_usage(_ok_binary(tmp_path)) == USAGE_RAW
    terminate.assert_not_called()
    assert not agy._active


class _CancelOnRegister(UserDict[Any, Any]):
    """A ``_reapers`` registry that cancels the first tasks of one kind at once.

    Cancelling in ``__setitem__`` happens before the task's first step, so the
    coroutine body (and its ``finally``) never runs.
    """

    def __init__(self, *, reaper: bool, times: int) -> None:
        """Cancel ``times`` registered tasks that are (or are not) reapers."""
        super().__init__()
        self.reaper = reaper
        self.times = times
        self.cancelled: list[asyncio.Task[None]] = []

    def __setitem__(self, key: Any, task: asyncio.Task[None]) -> None:  # ruff: ignore[any-type]
        super().__setitem__(key, task)
        if (task.get_name() == agy._REAPER_TASK) is self.reaper and self.times > 0:
            self.times -= 1
            self.cancelled.append(task)
            task.cancel()


class _CancelOnAdd(set[Any]):
    """A ``_reclaims`` set that cancels its first task before its first step."""

    cancelled = False

    def add(self, element: Any) -> None:  # ruff: ignore[any-type]
        super().add(element)
        if not self.cancelled:
            self.cancelled = True
            element.cancel()


@pytest.mark.asyncio
async def test_reclaimer_cancelled_before_first_step_still_settles_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reclaimer that never runs cannot strand the child or the slot."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    monkeypatch.setattr(agy, "_reclaims", _CancelOnAdd())
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch)
    semaphore, lease = await _locked_lease()
    task = asyncio.create_task(agy.read_usage(binary, lease))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert _pid_gone(pids[0])
        assert not agy._active
        assert not agy._reapers
    finally:
        _kill_quietly(pids[0] if pids else None)
        release.set()


@pytest.mark.asyncio
async def test_cleanup_owner_cancelled_before_first_step_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An owner that never ran leaves a reaper, not a dead registry entry."""
    process = await _stuck_leader(tmp_path, monkeypatch)
    registry = _CancelOnRegister(reaper=False, times=1)
    monkeypatch.setattr(agy, "_reapers", registry)
    agy._active.add(process)
    try:
        with contextlib.suppress(asyncio.CancelledError):
            await agy._terminate(process, drain=True)
        await asyncio.sleep(0.1)
        (dead,) = registry.cancelled
        assert dead.cancelled()
        assert registry[process] is not dead
        assert registry[process].get_name() == agy._REAPER_TASK
        assert process in agy._active
        os.kill(process.pid, signal.SIGKILL)
        await asyncio.wait_for(process.wait(), 10)
        await asyncio.sleep(0.1)
        assert not registry
        assert process not in agy._active
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
        await process.wait()


@pytest.mark.asyncio
async def test_lease_survives_reaper_cancelled_before_first_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease never spins on a finished reaper; a successor takes over."""
    process = await _stuck_leader(tmp_path, monkeypatch)
    semaphore, lease = await _locked_lease()
    agy._active.add(process)
    dead = asyncio.create_task(agy._reap_eventually(process), name=agy._REAPER_TASK)
    agy._reapers[process] = dead
    dead.cancel()
    agy._release_when_gone(process, lease)
    try:
        await asyncio.sleep(0.3)
        assert semaphore.locked()
        assert dead.cancelled()
        assert agy._reapers[process] is not dead
        os.kill(process.pid, signal.SIGKILL)
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert process not in agy._active
        assert not agy._reapers
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
        await process.wait()


@pytest.mark.asyncio
async def test_cleanup_cancelled_after_leader_exit_still_sweeps_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling during the SIGTERM wait kills a helper the leader outlived."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 5)
    helper_file = tmp_path / "helper.pid"
    helper = (
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"open({str(helper_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    leader = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {helper!r}])\n"
        "time.sleep(60)\n"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        leader,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    agy._active.add(process)
    helper_pid = await _wait_for_pid(helper_file)
    try:
        owner = asyncio.create_task(agy._cleanup_owner(process, drain=False))
        agy._reapers[process] = owner
        for _ in range(200):  # SIGTERM kills the leader; the helper holds stdout
            if process.returncode is not None:
                break
            await asyncio.sleep(0.05)
        assert process.returncode is not None
        assert not _helper_gone(helper_pid)
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)
        for _ in range(100):
            if _helper_gone(helper_pid):
                break
            await asyncio.sleep(0.05)
        assert _helper_gone(helper_pid)
        assert not agy._active
        assert not agy._reapers
    finally:
        _kill_quietly(helper_pid)
        _kill_quietly(process.pid)


@pytest.mark.asyncio
async def test_cleanup_owner_cancelled_before_first_step_after_leader_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the leader already reaped, the never-run owner is just unregistered."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "pass",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    await process.wait()
    registry = _CancelOnRegister(reaper=False, times=1)
    monkeypatch.setattr(agy, "_reapers", registry)
    agy._active.add(process)
    with contextlib.suppress(asyncio.CancelledError):
        await agy._terminate(process)
    await asyncio.sleep(0.1)
    assert len(registry.cancelled) == 1
    assert not registry
    assert process not in agy._active


def _cancel_shielded_before_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every ``_shielded`` task get cancelled before its first step."""

    async def shielded(operation: Coroutine[Any, Any, None]) -> None:
        task = asyncio.ensure_future(operation)
        task.cancel()  # the body (and its finally) never runs
        await asyncio.gather(task, return_exceptions=True)
        raise asyncio.CancelledError

    monkeypatch.setattr(agy, "_shielded", shielded)


async def _stop_via(
    entry: str, process: asyncio.subprocess.Process, lease: main._SlotLease
) -> None:
    if entry == "usage":
        await agy._stop_child(process, lease)
    else:
        await agy._close(process, None, lease)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["usage", "close"])
async def test_shielded_cleanup_cancelled_before_start_keeps_slot_for_live_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """The owner exists before the shielded task, so the slot follows the child."""
    process = await _stuck_leader(tmp_path, monkeypatch)
    semaphore, lease = await _locked_lease()
    agy._active.add(process)
    _cancel_shielded_before_start(monkeypatch)
    try:
        with pytest.raises(asyncio.CancelledError):
            await _stop_via(entry, process, lease)
        await asyncio.sleep(1)  # past the three-grace hand-off to a reaper
        assert process.returncode is None
        assert process in agy._active
        assert semaphore.locked()
        os.kill(process.pid, signal.SIGKILL)
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert process not in agy._active
        assert not agy._reapers
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)
        await process.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["usage", "close"])
async def test_shielded_cleanup_cancelled_before_start_still_reaps_child(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """A cleanup task that never ran still ends with the child stopped."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.5)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; print('up', flush=True); time.sleep(60)",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert process.stdout is not None
    await process.stdout.readline()
    semaphore, lease = await _locked_lease()
    agy._active.add(process)
    _cancel_shielded_before_start(monkeypatch)
    try:
        with pytest.raises(asyncio.CancelledError):
            await _stop_via(entry, process, lease)
        await asyncio.wait_for(_until_free(semaphore), 10)
        assert process.returncode is not None
        assert process not in agy._active
        assert not agy._reapers
    finally:
        _kill_quietly(process.pid)
        await process.wait()


@pytest.mark.asyncio
async def test_reclaimer_cancelled_before_first_step_without_lease_reaps_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease-less caller's child still gets a cleanup owner."""
    monkeypatch.setattr(agy, "TERMINATE_GRACE_SECONDS", 0.3)
    monkeypatch.setattr(agy, "_reclaims", _CancelOnAdd())
    binary, pid_file = _sleeping_usage_binary(tmp_path)
    release, pids = _slow_spawn(monkeypatch)
    task = asyncio.create_task(agy.read_usage(binary))
    try:
        await _wait_for_pid(pid_file)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        for _ in range(200):
            if _pid_gone(pids[0]) and not agy._active:
                break
            await asyncio.sleep(0.05)
        assert _pid_gone(pids[0])
        assert not agy._active
        assert not agy._reapers
    finally:
        _kill_quietly(pids[0] if pids else None)
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["usage", "close"])
async def test_closing_reaped_child_sweeps_its_group_exactly_once(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """The shielded step joins the retained owner, never a second lookup.

    An owner for an already-exited child can finish and unregister before a
    fresh registry lookup; that lookup would start a second owner and signal a
    possibly reused group ID again.
    """
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "pass",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    await process.wait()
    sweeps: list[object] = []
    real_signal_group = agy._signal_group  # pyright: ignore[reportPrivateUsage]

    def record(target: asyncio.subprocess.Process, sig: signal.Signals) -> None:
        if sig == signal.SIGKILL:
            sweeps.append(target.pid)
        real_signal_group(target, sig)

    monkeypatch.setattr(agy, "_signal_group", record)
    agy._active.add(process)
    _, lease = await _locked_lease()
    await _stop_via(entry, process, lease)
    await asyncio.sleep(0.1)
    assert sweeps == [process.pid]
    assert process not in agy._reapers


@pytest.mark.asyncio
async def test_shutdown_overlapping_cleanup_of_reaped_child_sweeps_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown retains each owner during its snapshot, not at join time.

    A cleanup owner for an already-reaped child can finish and unregister
    before shutdown's shielded task runs; a late lookup would start a second
    owner and signal a possibly reused group ID again.
    """
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "pass",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    await process.wait()
    sweeps: list[int] = []
    real_signal_group = agy._signal_group  # pyright: ignore[reportPrivateUsage]

    def record(target: asyncio.subprocess.Process, sig: signal.Signals) -> None:
        if sig == signal.SIGKILL:
            sweeps.append(target.pid)
        real_signal_group(target, sig)

    monkeypatch.setattr(agy, "_signal_group", record)
    agy._active.add(process)
    # A cleanup owner already exists (e.g. request cleanup) and is not yet run.
    agy._ensure_owner(process, drain=False)  # pyright: ignore[reportPrivateUsage]
    await agy.shutdown()
    await asyncio.sleep(0.1)
    assert sweeps == [process.pid]
    assert process not in agy._active
    assert process not in agy._reapers
