"""Tests for the top-level agsrv CLI."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

from agsrv import cli

if TYPE_CHECKING:
    import pytest


def test_server_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no arguments, ``agsrv server`` binds 127.0.0.1:8000."""
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)

    assert cli.main(["server"]) == 0

    run.assert_called_once_with("agsrv.main:app", host="127.0.0.1", port=8000)


def test_server_host_and_port_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--host`` and ``--port`` override the server bind defaults."""
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)

    assert cli.main(["server", "--host", "127.0.0.2", "--port", "9000"]) == 0

    run.assert_called_once_with("agsrv.main:app", host="127.0.0.2", port=9000)


def test_server_invalid_port_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An invalid ``--port`` exits 2 without starting uvicorn."""
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)

    assert cli.main(["server", "--port", "not-an-int"]) == 2
    plain_err = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err)
    assert "--port" in plain_err
    run.assert_not_called()


def test_server_missing_option_value_exits_2_without_startup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A flag in ``--host``/``--port`` value position exits 2 pre-startup.

    Typer otherwise consumes the next token as the value, so a wrapper
    with an unset host variable would start uvicorn (and its lifespan,
    including the durable job queue) bound to a bogus host. The root
    ``--`` group terminator still resumes validation in the child.
    """
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)

    cases = [
        (["server", "--host", "-h"], "--host"),
        (["server", "--host", "--help"], "--host"),
        (["server", "--host", "--port=9000"], "--host"),
        (["server", "--host", "--port", "9000"], "--host"),
        (["server", "--port", "-h"], "--port"),
        (["server", "--port", "--help"], "--port"),
        (["server", "--port", "--host=127.0.0.1"], "--port"),
        (["server", "--host"], "--host"),
        (["server", "--port"], "--port"),
        (["--", "server", "--host", "-h"], "--host"),
    ]
    for args, option in cases:
        assert cli.main(args) == 2, args
        plain_err = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err)
        assert f"argument {option}: expected one argument" in plain_err, args
    run.assert_not_called()


def test_server_equals_form_and_help(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--option=value`` binds, and ``--help``/``-h`` stay help, for server."""
    run = MagicMock()
    monkeypatch.setattr(cli.uvicorn, "run", run)

    equals_host = "--host=0.0.0.0"
    assert cli.main(["server", equals_host, "--port=9000"]) == 0
    run.assert_called_once_with(
        "agsrv.main:app", host=equals_host.removeprefix("--host="), port=9000
    )
    run.reset_mock()

    # A multi-word ``--``-starting value is a plain value, as for client.
    assert cli.main(["server", "--host", "--help me"]) == 0
    run.assert_called_once_with("agsrv.main:app", host="--help me", port=8000)
    run.reset_mock()

    for args in (["server", "--help"], ["server", "-h"]):
        assert cli.main(args) == 0, args
        plain_out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert "--host" in plain_out
    run.assert_not_called()


def test_root_help_lists_client_and_server(capsys: pytest.CaptureFixture[str]) -> None:
    """``agsrv --help`` advertises both ``client`` and ``server`` subcommands."""
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "client" in out
    assert "server" in out


def test_script_entry_point() -> None:
    """pyproject.toml registers only ``agsrv`` pointing to ``agsrv.cli:main``."""
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["scripts"]

    assert scripts == {"agsrv": "agsrv.cli:main"}
