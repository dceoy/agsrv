"""Scripted stand-in for the host ``gh``; no network and no real credentials.

``FAKE_GH_DIR`` holds the login (``login.json``), the scenario (``mode``) and
the log of invocations (``calls.jsonl``).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("FAKE_GH_DIR", os.devnull))
REFRESH_LEEWAY = 600
LIFETIME = 8 * 3600
STRIPPED = ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR", "AGSRV_API_KEY")


def _active_account(mode: str, login_file: Path) -> int:
    """Read the active account's name, which never refreshes or blocks.

    Returns:
        Exit code.
    """
    if mode in {"logged-out", "other-host", "account-down"}:
        return 1
    login = json.loads(login_file.read_text(encoding="utf-8"))
    sys.stdout.write(f"{login['user']}\n")
    return 0


def _no_token() -> int:
    """Answer like gh without a github.com token.

    Returns:
        Exit code.
    """
    sys.stderr.write("no oauth token found for github.com\n")
    return 1


def _verified(mode: str, login: dict[str, object], login_file: Path) -> int:
    """Answer the API verification with the name of the account it used.

    Returns:
        Exit code.
    """
    if mode == "api-down":
        return 1
    sys.stdout.write(f"{login['user']}\n")
    if mode == "switch-during-verify":  # the next command sees another account
        login_file.write_text(json.dumps(login | {"user": "bob"}), encoding="utf-8")
    return 0


def main() -> int:
    """Answer the three fixed commands the server is allowed to run.

    Returns:
        Exit code.
    """
    mode = (ROOT / "mode").read_text(encoding="utf-8")
    verify = sys.argv[1] == "api"
    with (ROOT / "calls.jsonl").open("a", encoding="utf-8") as calls:
        leaked = [name for name in STRIPPED if name in os.environ]
        calls.write(json.dumps({"argv": sys.argv[1:], "leaked": leaked}) + "\n")
    login_file = ROOT / "login.json"
    if sys.argv[1] == "config":
        return _active_account(mode, login_file)
    if mode == "logged-out" and verify:
        sys.stderr.write("please run: gh auth login\n")
        return 4
    if mode in {"logged-out", "other-host", "token-lost"}:  # no token; gh exits 1
        return _no_token()
    if mode == "slow":
        # Like gh during a token exchange: SIGTERM waits until it is stored.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        (ROOT / "started").touch()
        while not (ROOT / "release").exists():
            time.sleep(0.01)
    login = json.loads(login_file.read_text(encoding="utf-8"))
    if mode != "stale" and login["expires"] - time.time() < REFRESH_LEEWAY:
        login |= {"serial": login["serial"] + 1, "expires": time.time() + LIFETIME}
        login_file.write_text(json.dumps(login), encoding="utf-8")
    if verify:
        return _verified(mode, login, login_file)
    if mode == "token-down" or ("--user" in sys.argv and sys.argv[-1] != login["user"]):
        sys.stderr.write("SECRET-DETAIL\n")
        return 1
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(login["expires"]))
    sys.stderr.write(f"! This token will expire on {stamp}, or may be revoked\n")
    sys.stdout.write(f"fake-{login['serial']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
