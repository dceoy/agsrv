"""Scripted ACP stdio peer standing in for ``agy acp`` in tests.

The scenario comes from ``FAKE_AGY_SCENARIO``; every received frame, the argv,
the working directory and selected environment variables are appended to the
JSON-lines file named by ``FAKE_AGY_RECORD``.
"""

from __future__ import annotations

import json
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import time
from pathlib import Path
from typing import Any

SCENARIO = os.environ.get("FAKE_AGY_SCENARIO", "ok")
RECORD = Path(os.environ.get("FAKE_AGY_RECORD", os.devnull))
SESSION = "sess-1"


def record(kind: str, payload: object) -> None:
    """Append one observation."""
    with RECORD.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": kind, "payload": payload}) + "\n")


def send(message: dict[str, Any]) -> None:
    """Write one frame."""
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()


def read() -> dict[str, Any] | None:
    """Read and record one frame.

    Returns:
        The frame, or ``None`` at EOF.
    """
    line = sys.stdin.readline()
    if not line:
        return None
    message = json.loads(line)
    record("frame", message)
    return message


def await_response(request_id: int) -> dict[str, Any] | None:
    """Read frames until the response to ``request_id`` arrives.

    Returns:
        The response, or ``None`` at EOF.
    """
    while (message := read()) is not None:
        if message.get("id") == request_id and "method" not in message:
            return message
    return None


def update(kind: str, text: str, session: str = SESSION) -> None:
    """Send a ``session/update`` content chunk."""
    send({
        "method": "session/update",
        "params": {
            "sessionId": session,
            "update": {
                "sessionUpdate": kind,
                "content": {"type": "text", "text": text},
            },
        },
    })


def initialize_result() -> dict[str, Any]:
    """Build the initialize result for the scenario.

    Returns:
        The result object.
    """
    session_caps: dict[str, Any] = {"resume": {}, "load": {}, "list": {}}
    if SCENARIO != "no_close":
        session_caps["close"] = {}
    return {
        "protocolVersion": int(os.environ.get("FAKE_AGY_PROTOCOL", "1")),
        "agentCapabilities": {
            "loadSession": True,
            "promptCapabilities": {"image": True, "embeddedContext": True},
            "sessionCapabilities": session_caps,
        },
        "agentInfo": {
            "name": "Antigravity ACP Server",
            "version": os.environ.get("FAKE_AGY_VERSION", "1.5.21"),
        },
        "authMethods": [{"id": "oauth-personal", "name": "Log in with Google"}],
    }


def prompt_turn(request_id: int) -> None:  # ruff: ignore[complex-structure]
    """Answer ``session/prompt`` according to the scenario."""
    if SCENARIO == "eof":
        sys.exit(0)
    if SCENARIO == "garbage":
        sys.stdout.write("not json\n")
        sys.stdout.flush()
        time.sleep(30)
    if SCENARIO == "helper":
        helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        record("helper", helper.pid)
    if SCENARIO in {"cancel", "ignore_cancel"}:
        update("agent_message_chunk", "partial")
        while (message := read()) is not None:
            if message.get("method") == "session/cancel" and SCENARIO == "cancel":
                send({"id": request_id, "result": {"stopReason": "cancelled"}})
                return
        return
    if SCENARIO == "permission":
        options = json.loads(os.environ["FAKE_AGY_OPTIONS"])
        send({
            "id": 900,
            "method": "session/request_permission",
            "params": {
                "sessionId": SESSION,
                "toolCall": {"toolCallId": "t1", "title": "rm -rf"},
                "options": options,
            },
        })
        record("permission_response", await_response(900))
    if SCENARIO == "prompt_error":
        send({"id": request_id, "error": {"code": -32603, "message": "secret detail"}})
        return
    update("agent_thought_chunk", "thinking")
    update("agent_message_chunk", "other session", session="other")
    if not os.environ.get("FAKE_AGY_SILENT"):
        update("agent_message_chunk", "Hello, ")
        update("agent_message_chunk", "world")
    send({"id": 4242, "result": {}})  # unknown response id is ignored
    send({"id": 77, "method": "fs/read_text_file", "params": {"path": "/etc/passwd"}})
    record("fs_response", await_response(77))
    result: dict[str, Any] = {
        "stopReason": os.environ.get("FAKE_AGY_STOP", "end_turn"),
        "usage": {
            "inputTokens": 11,
            "outputTokens": 7,
            "thoughtTokens": 3,
            "totalTokens": 21,
        },
    }
    if SCENARIO == "meta_model":
        result["_meta"] = {"antigravity": {"model": "gemini-4-hydrogen-low"}}
    if SCENARIO == "no_stop":
        result = {}
    send({"id": request_id, "result": result})


def main() -> None:
    """Serve the scripted ACP exchange."""
    record(
        "start",
        {
            "argv": sys.argv[1:],
            "cwd": str(Path.cwd()),
            "home": os.environ.get("HOME"),
            "tmpdir": os.environ.get("TMPDIR"),
            "gemini_api_key": os.environ.get("GEMINI_API_KEY"),
            "pgid": os.getpgid(0),
            "pid": os.getpid(),
        },
    )
    while (message := read()) is not None:
        method, request_id = message.get("method"), message.get("id")
        if method == "initialize":
            send({"id": request_id, "result": initialize_result()})
        elif method == "session/new":
            if SCENARIO == "auth":
                send({"id": request_id, "error": {"code": -32000, "message": "auth"}})
                continue
            if SCENARIO == "no_models":
                send({"id": request_id, "result": {"sessionId": SESSION}})
                continue
            send({
                "id": request_id,
                "result": {
                    "sessionId": SESSION,
                    "models": {
                        "availableModels": [
                            {"modelId": "gemini-4-hydrogen-high", "name": "high"},
                            {"modelId": "gemini-4-hydrogen-low", "name": "low"},
                        ],
                        "currentModelId": "gemini-4-hydrogen-high",
                    },
                },
            })
        elif method == "session/set_model":
            send({"id": request_id, "result": {}})
        elif method == "session/prompt":
            prompt_turn(request_id if isinstance(request_id, int) else 0)
        elif method == "session/close":
            send({"id": request_id, "result": {}})


if __name__ == "__main__":
    main()
