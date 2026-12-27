"""Host-side GitHub CLI credential freshness and staging for agent runs.

Only the host ``gh`` may refresh its login: a refresh rotates a refresh token
that has to be stored on the host. Agents therefore get a generated ``gh``
configuration directory that holds the current access token and nothing else,
kept fresh while at least one run holds a lease and emptied when none does.
The directory is shared, so it serves one account (or none) until then.

Command output is never logged or put into errors: it can contain the token.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import HTTPException, status

from agsrv.sandbox import (
    GH_HOSTS_FILE,
    SANDBOX_DENIED_ENV_VARS,
    SandboxSetupError,
    ensure_private_dir,
    original_config_paths,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

logger = logging.getLogger(__name__)

CHECK_INTERVAL = 60.0
# gh waits up to 60 s for its refresh lock and 120 s for the token exchange.
GH_TIMEOUT = 240.0
# gh refreshes within ten minutes of expiry, so a token still that close to
# expiry after a check was not refreshed although gh should have done so.
MIN_REMAINING = timedelta(minutes=10)
_TMP_PREFIX = ".hosts-"
_AUTH_REQUIRED_EXIT = 4  # documented in ``gh help exit-codes``
_USER_API = ("api", "--hostname", "github.com", "--method", "GET", "/user")
_VERIFY = (*_USER_API, "--jq", ".login")  # prints whom it verified
_ACCOUNT = ("config", "get", "--host", "github.com", "user")  # the active one
_TOKEN = ("auth", "token", "--hostname", "github.com")
_ACCOUNT_RE = re.compile(r"[A-Za-z0-9_-]+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.~+/=-]+")
_EXPIRY_RE = re.compile(r"will expire on (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)")
# ``x-access-token`` is the account name gh itself uses for a bare token.
_HOSTS_TEMPLATE = """\
github.com:
    oauth_token: "{token}"
    user: x-access-token
    git_protocol: https
"""


class GhCredentialError(HTTPException):
    """The host has a gh credential whose freshness cannot be confirmed."""

    def __init__(self, reason: str) -> None:
        """Record a fixed reason that never includes command output."""
        super().__init__(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            {
                "code": "gh_credential_unavailable",
                "message": f"host gh credential cannot be confirmed fresh: {reason}",
            },
        )
        self.reason = reason


def _host_env() -> dict[str, str]:
    """Return the service environment without credentials or a gh redirection."""
    denied = {*SANDBOX_DENIED_ENV_VARS, "GH_CONFIG_DIR"}
    return {k: v for k, v in os.environ.items() if k not in denied}


async def _run_gh(*args: str) -> tuple[int, str, str]:
    """Run one host-side gh command.

    Returns:
        Exit code, stdout and stderr.

    Raises:
        GhCredentialError: If gh does not finish in time.
    """
    process = await asyncio.create_subprocess_exec(
        "gh",
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_host_env(),
        start_new_session=True,
    )
    output = asyncio.ensure_future(process.communicate())
    done, _ = await asyncio.wait({output}, timeout=GH_TIMEOUT)
    if not done:
        # Never SIGKILL: gh holds back SIGTERM until a refresh is stored.
        with suppress(ProcessLookupError):
            process.terminate()
        await output
        msg = "gh timed out"
        raise GhCredentialError(msg)
    stdout, stderr = output.result()
    return (
        await process.wait(),
        stdout.decode(errors="replace"),
        stderr.decode(errors="replace"),
    )


def _parse_token(stdout: str, stderr: str) -> tuple[str, datetime | None]:
    """Validate ``gh auth token`` output, which can be stale despite exit 0.

    Returns:
        The access token and its expiry (``None`` for a non-expiring token,
        for which gh prints no expiry notice).

    Raises:
        GhCredentialError: If the token or its expiry is unusable.
    """
    token = stdout.strip()
    if not _TOKEN_RE.fullmatch(token):
        msg = "unexpected token output"
        raise GhCredentialError(msg)
    match = _EXPIRY_RE.search(stderr)
    if match is None:
        if "expir" in stderr.lower():
            msg = "unreadable token expiry"
            raise GhCredentialError(msg)
        return token, None
    try:
        expires = datetime.fromisoformat(match[1])
    except ValueError:
        msg = "unreadable token expiry"
        raise GhCredentialError(msg) from None
    if expires - datetime.now(UTC) < MIN_REMAINING:
        msg = "token is expired or about to expire"
        raise GhCredentialError(msg)
    return token, expires


async def _no_github_login() -> bool:
    """Tell whether only other hosts have a login, for which gh does not exit 4.

    Returns:
        Whether github.com has neither an account nor a token.
    """
    code, _, _ = await _run_gh(*_ACCOUNT)
    if not code:
        return False
    code, _, stderr = await _run_gh(*_TOKEN)
    return bool(code) and "no oauth token found for github.com" in stderr


async def _verify_login() -> str | None:
    """Let gh refresh the active login and confirm it against the API.

    Returns:
        The verified account's name, or ``None`` if there is no github.com
        login to verify.

    Raises:
        GhCredentialError: If a login cannot be verified.
        FileNotFoundError: If gh is missing although a configuration exists.
    """
    try:
        code, stdout, _ = await _run_gh(*_VERIFY)
    except FileNotFoundError:
        if any(
            (Path(p) / GH_HOSTS_FILE).exists()
            for p in original_config_paths(Path.home())
        ):
            raise
        return None
    if code == _AUTH_REQUIRED_EXIT or (code and await _no_github_login()):
        return None
    if code:
        msg = "verification failed"
        raise GhCredentialError(msg)
    return stdout.strip()


def gh_env(directory: Path) -> dict[str, str]:
    """Return overrides pointing gh at ``directory`` with no inherited token.

    For backends whose environment can only be overridden, not filtered: gh
    ignores empty token variables.
    """
    return {"GH_CONFIG_DIR": str(directory), "GH_TOKEN": "", "GITHUB_TOKEN": ""}


class GhCredentials:
    """Lease-counted staging of the host's current gh access token."""

    def __init__(self, directory: Path) -> None:
        """Manage ``directory``, which becomes the agents' ``GH_CONFIG_DIR``."""
        self.directory = directory
        self.state = "idle"
        self._hosts = directory / GH_HOSTS_FILE
        self._leases = 0
        # Whose token the active runs may read: unbound (None), nobody's ("")
        # or one account's. Reset only when the last run ends.
        self._account: str | None = None
        self._expires: datetime | None = None
        self._ticker: asyncio.Task[None] | None = None
        # The running check and whether it includes the API verification.
        self._flight: tuple[asyncio.Task[None], bool] | None = None

    def open(self) -> None:
        """Create the staging directory and remove leftovers of a crash."""
        self.directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_dir(self.directory)
        self._hosts.unlink(missing_ok=True)
        for leftover in self.directory.glob(f"{_TMP_PREFIX}*"):
            leftover.unlink()

    async def aclose(self) -> None:
        """Let a running gh finish, since it may be storing a refresh."""
        if self._flight is not None:
            await asyncio.wait({self._flight[0]})

    @asynccontextmanager
    async def lease(self) -> AsyncGenerator[None]:
        """Confirm freshness for one agent run and keep it until the run ends.

        Entering raises :class:`GhCredentialError` if the host has a
        credential that cannot be confirmed fresh.
        """
        self._leases += 1
        try:
            await self._ensure_fresh(verify=True)
            if self._ticker is None:
                self._ticker = asyncio.create_task(self._tick())
            yield
        finally:
            self._leases -= 1
            if not self._leases:
                # No await from here on: a new lease cannot interleave, and a
                # check still in flight stages nothing without a lease.
                if self._ticker is not None:
                    self._ticker.cancel()
                    self._ticker = None
                self._hosts.unlink(missing_ok=True)
                self._expires = None
                self._account = None
                self.state = "idle"

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(CHECK_INTERVAL)
            if not self._account:  # a run without a login must not gain one
                continue
            with suppress(GhCredentialError):  # recorded in state; retried
                await self._ensure_fresh(verify=False)

    async def _ensure_fresh(self, *, verify: bool) -> None:
        """Join the running check, or start one if there is none that suffices."""
        while True:
            if self._flight is None or self._flight[0].done():
                task = asyncio.create_task(self._check(verify=verify))
                # Mark the exception as seen even if every waiter was cancelled.
                task.add_done_callback(lambda t: t.cancelled() or t.exception())
                self._flight = (task, verify)
            task, verified = self._flight
            await asyncio.wait({task})  # cancelling a waiter leaves gh running
            if verified or not verify:
                return task.result()

    async def _check(self, *, verify: bool) -> None:
        try:
            await self._refresh(verify=verify)
        except (GhCredentialError, OSError, SandboxSetupError) as exc:
            error = (
                exc
                if isinstance(exc, GhCredentialError)
                else GhCredentialError("gh or the staging directory is unusable")
            )
            if self._expires is not None and self._expires <= datetime.now(UTC):
                self._hosts.unlink(missing_ok=True)
            logger.warning("gh freshness check failed: %s", error.reason)
            if self.state != "unconfigured":
                self._report("degraded")
            raise error from None

    async def _refresh(self, *, verify: bool) -> None:
        verified = await _verify_login() if verify else None
        if verify and verified is None:
            logger.warning("no host gh credential is configured; launching without one")
            # A run admitted without a login must not inherit a file staged
            # for an earlier run sharing this directory.
            self._hosts.unlink(missing_ok=True)
            self._expires = None
            if self._leases:
                self._account = ""
            self._report("unconfigured")
            return
        account = await self._active_account()
        # A switch since the verification would stage an unverified account.
        if verify and account != verified:
            msg = "the active gh account differs from the verified one"
            raise GhCredentialError(msg)
        code, stdout, stderr = await _run_gh(*_TOKEN, "--user", account)
        if code:
            msg = "no token available"
            raise GhCredentialError(msg)
        token, expires = _parse_token(stdout, stderr)
        if self._leases:
            self._stage(token)
            self._account = account
            self._expires = expires
            self._report("ready")

    async def _active_account(self) -> str:
        """Return the active account's name if the active runs may use it.

        Raises:
            GhCredentialError: If there is none, or the runs hold another one
                (or none), in which case nothing stays staged.
        """
        code, stdout, _ = await _run_gh(*_ACCOUNT)
        account = stdout.strip()
        if code or not _ACCOUNT_RE.fullmatch(account):
            # A confirmed logout revokes the file; a failed lookup does not.
            if code and await _no_github_login():
                self._hosts.unlink(missing_ok=True)
                self._expires = None
            msg = "no active account"
            raise GhCredentialError(msg)
        if self._account not in {None, account}:
            self._hosts.unlink(missing_ok=True)
            self._expires = None
            msg = "the gh account changed during active runs"
            raise GhCredentialError(msg)
        return account

    def _report(self, state: str) -> None:
        """Publish a check's outcome unless every run ended meanwhile."""
        if self._leases:
            self.state = state

    def _stage(self, token: str) -> None:
        """Atomically replace the staged file, which mkstemp creates 0600."""
        self.directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_dir(self.directory)
        fd, name = tempfile.mkstemp(prefix=_TMP_PREFIX, dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(_HOSTS_TEMPLATE.format(token=token))
            # name comes from mkstemp in the private staging dir above; the
            # target is the fixed _hosts path in the same directory.
            # bearer:disable python_lang_path_traversal
            Path(name).replace(self._hosts)
        except BaseException:
            Path(name).unlink()
            raise
