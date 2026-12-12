"""Tests for the agsrv-server startup CLI."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

from agsrv import server

if TYPE_CHECKING:
    import pytest


def test_server_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no arguments, the server binds 127.0.0.1:8000."""
    run = MagicMock()
    monkeypatch.setattr(server.uvicorn, "run", run)

    server.main([])

    run.assert_called_once_with("agsrv.main:app", host="127.0.0.1", port=8000)


def test_server_host_and_port_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """--host and --port override the defaults."""
    run = MagicMock()
    monkeypatch.setattr(server.uvicorn, "run", run)

    server.main(["--host", "127.0.0.2", "--port", "9000"])

    run.assert_called_once_with("agsrv.main:app", host="127.0.0.2", port=9000)


def test_server_script_entry_point() -> None:
    """pyproject.toml registers agsrv-server as agsrv.server:main."""
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["scripts"]

    assert scripts["agsrv-server"] == "agsrv.server:main"
    assert scripts["agsrv-client"] == "agsrv.client:main"
