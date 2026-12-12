"""Top-level Typer CLI for agsrv."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Annotated

import typer
import uvicorn

from agsrv import client

if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

app = typer.Typer(
    name="agsrv",
    help="CLI for agsrv.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
app.add_typer(client.app, name="client")


@app.command("server")
def cmd_server(
    host: Annotated[
        str,
        typer.Option("--host", help="Interface to bind."),
    ] = DEFAULT_HOST,
    port: Annotated[
        int,
        typer.Option("--port", help="Port to bind."),
    ] = DEFAULT_PORT,
) -> None:
    """Start the agsrv HTTP server."""
    uvicorn.run("agsrv.main:app", host=host, port=port)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``agsrv`` CLI.

    Args:
        argv: Optional argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success, non-zero on error).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if missing := client.find_missing_option_value(args):
        typer.echo(f"error: argument {missing}: expected one argument", err=True)
        return 2
    code = 0
    try:
        app(args=args, prog_name="agsrv")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    return code
