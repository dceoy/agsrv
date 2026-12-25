"""Staged gh credential delivery, driven by a fake ``gh`` executable."""

from __future__ import annotations

# pyright: reportPrivateUsage=false
import asyncio
import json
import os
import shutil
import stat
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from agsrv import agy, codex, ghcred, main, muse
from agsrv.claude import build_options
from agsrv.config import Settings
from agsrv.ghcred import GhCredentialError, GhCredentials
from agsrv.sandbox import build_sandbox_settings, original_config_paths
from agsrv.schemas import QueryRequest
from tests.test_jobs import AUTH, _wait
from tests.test_main import FakeRunner

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from claude_agent_sdk import ClaudeAgentOptions, Message

HOUR = 3600.0
VERIFY = [
    "api",
    "--hostname",
    "github.com",
    "--method",
    "GET",
    "/user",
    "--jq",
    ".login",
]
ACCOUNT = ["config", "get", "--host", "github.com", "user"]
TOKEN = ["auth", "token", "--hostname", "github.com", "--user", "alice"]


class Gh:
    """Controls and observes the fake ``gh``."""

    def __init__(self, root: Path) -> None:
        """Start logged in with a fresh token."""
        self.root = root
        self.mode("ok")
        self.login(expires_in=HOUR)

    def mode(self, mode: str) -> None:
        """Select the scenario."""
        (self.root / "mode").write_text(mode)

    def login(self, *, expires_in: float, serial: int = 1, user: str = "alice") -> None:
        """Make ``user`` the active account, holding token number ``serial``."""
        login = {"serial": serial, "expires": time.time() + expires_in, "user": user}
        (self.root / "login.json").write_text(json.dumps(login))

    def calls(self, argv: list[str] | None = None) -> list[dict[str, Any]]:
        """Return logged invocations, optionally of one command only."""
        log = self.root / "calls.jsonl"
        lines = log.read_text().splitlines() if log.exists() else []
        calls = [json.loads(line) for line in lines]
        return [c for c in calls if argv is None or c["argv"] == argv]


@pytest.fixture
def gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Gh:
    """Put the fake ``gh`` first on PATH and isolate HOME.

    Returns:
        Its controller.
    """
    root = tmp_path / "fake-gh"
    root.mkdir()
    script = root / "gh"
    fake = Path(__file__).with_name("fake_gh.py")
    script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{root}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GH_DIR", str(root))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("GH_CONFIG_DIR", raising=False)
    return Gh(root)


@pytest.fixture
def creds(tmp_path: Path) -> GhCredentials:
    """Return a manager with a private staging directory."""
    return GhCredentials(tmp_path / "state" / "gh")


def staged(creds: GhCredentials) -> str | None:
    """Return the staged configuration, if any."""
    hosts = creds.directory / "hosts.yml"
    return hosts.read_text() if hosts.exists() else None


async def until(condition: Callable[[], object]) -> None:
    """Wait for a condition; the test timeout bounds it."""
    while not condition():  # ruff: ignore[async-busy-wait]
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_near_expiry_launch_and_rotation(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch refreshes first; later rotations reach the running agent."""
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR", "AGSRV_API_KEY"):
        monkeypatch.setenv(name, "inherited")
    monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.02)
    gh.login(expires_in=60)
    async with creds.lease():
        assert staged(creds) == (
            "github.com:\n"
            '    oauth_token: "fake-2"\n'
            "    user: x-access-token\n"
            "    git_protocol: https\n"
        )
        assert creds.state == "ready"
        assert stat.S_IMODE(creds.directory.stat().st_mode) == 0o700
        assert stat.S_IMODE((creds.directory / "hosts.yml").stat().st_mode) == 0o600
        gh.login(expires_in=60, serial=6)
        await until(lambda: "fake-7" in (staged(creds) or ""))
        assert [p.name for p in creds.directory.iterdir()] == ["hosts.yml"]
    assert staged(creds) is None
    assert creds.state == "idle"
    assert gh.calls()[0]["argv"] == VERIFY
    assert len(gh.calls(VERIFY)) == 1
    assert len(gh.calls(ACCOUNT)) == len(gh.calls(TOKEN))
    assert len(gh.calls()) == len(gh.calls(VERIFY)) + 2 * len(gh.calls(TOKEN))
    assert not any(c["leaked"] for c in gh.calls())


@pytest.mark.asyncio
async def test_concurrent_starts_share_one_check(gh: Gh, creds: GhCredentials) -> None:
    """Simultaneous launches run gh once; the last one to end cleans up."""
    release = [asyncio.Event() for _ in range(4)]
    entered = 0

    async def run(event: asyncio.Event) -> None:
        nonlocal entered
        async with creds.lease():
            entered += 1
            await event.wait()

    tasks = [asyncio.create_task(run(event)) for event in release]
    await until(lambda: entered == len(tasks))
    assert len(gh.calls(VERIFY)) == len(gh.calls(TOKEN)) == 1
    for event, task in zip(release, tasks, strict=True):
        assert staged(creds) is not None
        event.set()
        await task
    assert staged(creds) is None


@pytest.mark.asyncio
async def test_start_during_periodic_check_still_verifies(
    gh: Gh, creds: GhCredentials
) -> None:
    """A launch does not settle for a running check without verification."""
    gh.mode("slow")
    creds._leases = 1
    periodic = asyncio.create_task(creds._ensure_fresh(verify=False))
    await until((gh.root / "started").exists)

    async def start() -> None:
        async with creds.lease():
            pass

    launch = asyncio.create_task(start())
    await asyncio.sleep(0.05)
    assert not gh.calls(VERIFY)
    (gh.root / "release").touch()
    await asyncio.gather(periodic, launch)
    assert len(gh.calls(VERIFY)) == 1


@pytest.mark.asyncio
async def test_idle_runs_no_checks(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a lease nothing polls gh."""
    monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.01)
    async with creds.lease():
        await until(lambda: len(gh.calls(TOKEN)) > 1)
    await creds.aclose()
    count = len(gh.calls())
    await asyncio.sleep(0.1)
    assert len(gh.calls()) == count
    assert staged(creds) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expires_in"),
    [
        ("stale", 60),
        ("stale", 300),
        ("api-down", 60),
        ("token-down", 60),
        ("token-lost", 60),
    ],
)
async def test_unconfirmed_credential_fails_closed(
    gh: Gh,
    creds: GhCredentials,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    expires_in: int,
) -> None:
    """A stale token with exit 0 or a failing gh prevents the launch."""
    gh.mode(mode)
    gh.login(expires_in=expires_in)
    with pytest.raises(GhCredentialError) as caught:
        async with creds.lease():
            pytest.fail("launched")
    assert staged(creds) is None
    assert creds.state == "idle"
    for text in (caplog.text, str(caught.value.detail)):
        assert "fake-" not in text
        assert "SECRET-DETAIL" not in text


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [
        ("tok", "! This token will expire on 2020-01-01T00:00:00Z, or"),
        ("tok", "! This token will expire on 2020-99-01T00:00:00Z, or"),
        ("tok", "! This token will expire, or may be revoked"),
        ("", ""),
        ('a"\nb', ""),
    ],
)
def test_unusable_token_output(stdout: str, stderr: str) -> None:
    """Expired, undated and malformed output is rejected."""
    with pytest.raises(GhCredentialError):
        ghcred._parse_token(stdout, stderr)


def test_non_expiring_token() -> None:
    """Without an expiry notice the token does not expire."""
    assert ghcred._parse_token("tok\n", "") == ("tok", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["logged-out", "other-host"])
async def test_no_credential_launches_without_one(
    gh: Gh,
    creds: GhCredentials,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    """A host without a github.com login runs agents without a staged file."""
    monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.01)
    gh.mode(mode)
    async with creds.lease():
        assert creds.state == "unconfigured"
        assert staged(creds) is None
        await asyncio.sleep(0.05)
    assert "no host gh credential is configured" in caplog.text
    assert not gh.calls(TOKEN)


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [False, True])
async def test_missing_gh(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch, configured: bool
) -> None:
    """Without gh, only an existing configuration makes a launch fail."""
    monkeypatch.setenv("PATH", str(gh.root / "empty"))
    config = Path.home() / ".config" / "gh"
    config.mkdir(parents=True)
    if configured:
        (config / "hosts.yml").touch()
        with pytest.raises(GhCredentialError):
            async with creds.lease():
                pytest.fail("launched")
    else:
        async with creds.lease():
            assert creds.state == "unconfigured"


@pytest.mark.asyncio
async def test_transient_failure_keeps_valid_file(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mid-run failures keep the file until expiry and are retried."""
    monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.01)
    async with creds.lease():
        before = staged(creds)
        gh.mode("token-down")
        await until(lambda: creds.state == "degraded")
        assert staged(creds) == before
        with pytest.raises(GhCredentialError):  # a new launch still fails
            async with creds.lease():
                pytest.fail("launched")
        assert staged(creds) == before
        gh.mode("ok")
        await until(lambda: creds.state == "ready")
        gh.mode("token-down")
        await until(lambda: creds.state == "degraded")
        creds._expires = ghcred.datetime.now(ghcred.UTC)
        await until(lambda: staged(creds) is None)
        gh.mode("ok")
        await until(lambda: staged(creds) is not None)


@pytest.mark.asyncio
async def test_logout_during_a_run(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later launch sees the logout and cannot read the earlier file."""
    async with creds.lease():
        assert staged(creds) is not None
        gh.mode("logged-out")
        monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.01)
        async with creds.lease():
            assert creds.state == "unconfigured"
            assert staged(creds) is None
            with pytest.raises(GhCredentialError):
                await creds._ensure_fresh(verify=False)
            assert creds.state == "unconfigured"
            assert staged(creds) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "kept"), [("logged-out", False), ("account-down", True)]
)
async def test_periodic_check_tells_logout_from_failed_lookup(
    gh: Gh,
    creds: GhCredentials,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    kept: bool,
) -> None:
    """With a single run, only a confirmed logout removes the staged file."""
    monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.01)
    async with creds.lease():
        before = staged(creds)
        assert before is not None
        gh.mode(mode)
        await until(lambda: creds.state == "degraded")
        assert staged(creds) == (before if kept else None)
        gh.mode("ok")  # the run stays bound to the account and recovers
        await until(lambda: creds.state == "ready")
        assert staged(creds) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("periodic", [False, True])
async def test_account_switch_during_runs(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch, periodic: bool
) -> None:
    """A run never reads another account than the one staged when it started."""
    monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.01 if periodic else HOUR)
    async with creds.lease():
        gh.login(expires_in=HOUR, serial=5, user="bob")
        if periodic:
            await until(lambda: creds.state == "degraded")
            assert staged(creds) is None
        with pytest.raises(GhCredentialError, match="account changed"):
            async with creds.lease():
                pytest.fail("launched")
        assert staged(creds) is None
        gh.login(expires_in=HOUR)  # switching back restores the bound account
        async with creds.lease():
            assert "fake-1" in (staged(creds) or "")
    gh.login(expires_in=HOUR, serial=5, user="bob")
    async with creds.lease():  # no run is left, so the new account is staged
        assert "fake-5" in (staged(creds) or "")


@pytest.mark.asyncio
async def test_account_switch_during_first_verification(
    gh: Gh, creds: GhCredentials
) -> None:
    """The first launch never runs as an account that was not verified."""
    gh.mode("switch-during-verify")
    with pytest.raises(GhCredentialError, match="differs from the verified one"):
        async with creds.lease():
            pytest.fail("launched with an unverified account")
    assert staged(creds) is None
    assert not [c for c in gh.calls() if c["argv"][:2] == ["auth", "token"]]
    async with creds.lease():  # nothing was bound, so bob is verified and used
        assert staged(creds) is not None
    assert gh.calls()[-1]["argv"][-2:] == ["--user", "bob"]


@pytest.mark.asyncio
@pytest.mark.parametrize("periodic", [False, True])
async def test_login_during_a_run_without_one(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch, periodic: bool
) -> None:
    """A run started without a login does not gain one while it is active."""
    monkeypatch.setattr(ghcred, "CHECK_INTERVAL", 0.01 if periodic else HOUR)
    gh.mode("logged-out")
    async with creds.lease():
        gh.mode("ok")
        if periodic:
            await asyncio.sleep(0.1)
            assert staged(creds) is None
        with pytest.raises(GhCredentialError, match="account changed"):
            async with creds.lease():
                pytest.fail("launched")
        assert staged(creds) is None
        assert creds.state == "unconfigured"
    async with creds.lease():
        assert staged(creds) is not None


@pytest.mark.asyncio
async def test_unknown_active_account_fails_closed(
    gh: Gh, creds: GhCredentials
) -> None:
    """Without an account name the token cannot be tied to an account."""
    gh.login(expires_in=HOUR, user="")
    with pytest.raises(GhCredentialError, match="no active account"):
        async with creds.lease():
            pytest.fail("launched")
    assert staged(creds) is None


@pytest.mark.asyncio
async def test_check_outliving_every_run_changes_nothing(
    gh: Gh, creds: GhCredentials
) -> None:
    """A check that ends after the last run neither stages nor reports."""
    for mode in ("ok", "logged-out"):
        gh.mode(mode)
        await creds._ensure_fresh(verify=True)
        assert creds.state == "idle"
        assert staged(creds) is None


@pytest.mark.asyncio
async def test_cancelled_launch_leaves_refresh_running(
    gh: Gh, creds: GhCredentials
) -> None:
    """Cancelling a request neither kills gh nor stages a token when idle."""
    gh.mode("slow")
    gh.login(expires_in=60)

    async def start() -> None:
        async with creds.lease():
            pytest.fail("launched")

    launch = asyncio.create_task(start())
    await until((gh.root / "started").exists)
    launch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await launch
    (gh.root / "release").touch()
    await creds.aclose()  # shutdown waits for the refresh to be stored
    assert json.loads((gh.root / "login.json").read_text())["serial"] == 2
    assert staged(creds) is None
    assert creds.state == "idle"


@pytest.mark.asyncio
async def test_timeout_never_kills_a_refresh(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the timeout gh is asked to stop, and still stores its refresh."""
    monkeypatch.setattr(ghcred, "GH_TIMEOUT", 0.3)
    gh.mode("slow")
    gh.login(expires_in=60)

    async def start() -> None:
        async with creds.lease():
            pytest.fail("launched")

    launch = asyncio.create_task(start())
    await until((gh.root / "started").exists)
    await asyncio.sleep(0.5)
    assert not launch.done()
    (gh.root / "release").touch()
    with pytest.raises(GhCredentialError, match="timed out"):
        await launch
    assert json.loads((gh.root / "login.json").read_text())["serial"] == 2


@pytest.mark.asyncio
async def test_unusable_staging_directory(
    gh: Gh, creds: GhCredentials, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staging problems fail the launch and leave no partial file."""

    def fail(*_: object) -> None:
        raise OSError

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(GhCredentialError):
        async with creds.lease():
            pytest.fail("launched")
    assert not list(creds.directory.iterdir())
    assert gh.calls(TOKEN)


def test_startup_removes_leftovers(tmp_path: Path) -> None:
    """Startup cleans files of a crashed worker and tightens the mode."""
    settings = Settings(
        api_key="secret", workspace_root=tmp_path, jobs_db_path=tmp_path / "s" / "db"
    )
    directory = settings.gh_config_dir
    directory.mkdir(parents=True, mode=0o755)
    (directory / "hosts.yml").touch()
    (directory / ".hosts-x").touch()
    with TestClient(main.create_app(settings, FakeRunner())):
        assert not list(directory.iterdir())
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


@pytest.mark.asyncio
@pytest.mark.usefixtures("gh")
async def test_shutdown_keeps_ownership_until_detached_runs_end(tmp_path: Path) -> None:
    """No second worker can stage a file that a late cleanup would delete."""
    settings = Settings(
        api_key="secret",
        workspace_root=tmp_path / "ws",
        jobs_db_path=tmp_path / "s" / "db",
    )
    (tmp_path / "ws").mkdir()
    app = main.create_app(settings, FakeRunner())
    other = main.create_app(settings, FakeRunner())
    entered, stopped, release = (asyncio.Event() for _ in range(3))

    async def detached() -> None:
        async with app.state.gh.lease():
            entered.set()
            await release.wait()

    async def serve() -> None:
        async with main._lifespan(app):
            task = asyncio.create_task(detached())
            main._pump_tasks.add(task)
            task.add_done_callback(main._pump_tasks.discard)
            await entered.wait()
        stopped.set()

    server = asyncio.create_task(serve())
    await until(lambda: entered.is_set() and app.state.jobs.stopping)
    await until(lambda: not app.state.jobs.tasks)
    await asyncio.sleep(0.05)
    assert not stopped.is_set()
    with pytest.raises(RuntimeError, match="owned by another worker"):
        other.state.jobs.start()
    assert (settings.gh_config_dir / "hosts.yml").exists()
    release.set()
    await server
    assert not (settings.gh_config_dir / "hosts.yml").exists()
    other.state.jobs.start()
    await other.state.jobs.stop()


AGENTS = ("claude", "codex", "muse", "agy")


@pytest.mark.parametrize("endpoint", ["/v1/query", "/v1/jobs"])
@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("mode", ["ok", "stale"])
def test_every_launch_path(
    gh: Gh,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    agent: str,
    mode: str,
) -> None:
    """Queries and jobs of all backends run only with a staged credential."""
    settings = Settings(
        api_key="secret",
        workspace_root=tmp_path / "ws",
        jobs_db_path=tmp_path / "state" / "db",
        muse_enabled=True,
        agy_enabled=True,
        allow_unsandboxed=True,
        tmp_staging_dirs=((tmp_path / "ws", tmp_path / "stage"),),
    )
    (tmp_path / "ws").mkdir()
    (tmp_path / "stage").mkdir(mode=0o700)
    seen: list[str] = []

    def observe(directory: str) -> None:
        assert directory == str(settings.gh_config_dir)
        seen.append((Path(directory) / "hosts.yml").read_text())

    async def run(**kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type, unused-async]
        observe(str(kwargs["gh_config_dir"]))
        return {
            "agent": agent,
            "result": "ok",
            "model": None,
            "is_error": False,
            "duration_ms": 1,
            "usage": None,
            "backend": {},
        }

    class Runner(FakeRunner):
        def stream(
            self, prompt: str, options: ClaudeAgentOptions
        ) -> AsyncIterator[Message]:
            observe(options.env["GH_CONFIG_DIR"])
            return super().stream(prompt, options)

    for module in (codex, muse, agy):
        monkeypatch.setattr(module, "probe", AsyncMock(return_value=True))
    monkeypatch.setattr(codex, "run_codex", run)
    monkeypatch.setattr(muse, "run_muse", run)
    monkeypatch.setattr(agy, "run_agy", run)
    gh.mode(mode)
    gh.login(expires_in=60)
    body: dict[str, Any] = {"agent": agent, "prompt": "x"}
    if agent != "codex":
        body["sandbox"] = False
    with TestClient(main.create_app(settings, Runner())) as client:
        response = client.post(endpoint, headers=AUTH, json=body)
        if endpoint == "/v1/jobs":
            job = _wait(client, response.json()["job_id"])
            code = job["error"]["code"] if job["error"] else None
            assert job["status"] == ("succeeded" if mode == "ok" else "failed")
        else:
            assert response.status_code == (200 if mode == "ok" else 503)
            code = None if mode == "ok" else response.json()["detail"]["code"]
        assert code == (None if mode == "ok" else "gh_credential_unavailable")
        activity = client.get("/v1/activity", headers=AUTH).json()
        assert activity["gh_credential"] == "idle"
    assert len(seen) == (1 if mode == "ok" else 0)
    assert all("fake-2" in text for text in seen)
    assert not (settings.gh_config_dir / "hosts.yml").exists()


def test_original_config_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All locations of the host configuration and symlink targets count."""
    home = tmp_path / "home"
    dotfiles = tmp_path / "dotfiles"
    secrets = tmp_path / "secrets"
    for directory in (home / ".config", dotfiles, secrets):
        directory.mkdir(parents=True)
    (secrets / "hosts").touch()
    (dotfiles / "hosts.yml").symlink_to(secrets / "hosts")
    (home / ".config" / "gh").symlink_to(dotfiles)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("GH_CONFIG_DIR", str(tmp_path / "custom"))
    assert original_config_paths(home) == [
        str(home / ".config" / "gh"),
        str(dotfiles),
        str(secrets / "hosts"),
        str(tmp_path / "xdg" / "gh"),
        str(tmp_path / "custom"),
    ]


@pytest.mark.parametrize("sandbox", [True, False])
def test_claude_denies_original_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox: bool
) -> None:
    """File tools and sandboxed Bash cannot read it; the staged one is read-only."""
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("GH_CONFIG_DIR", raising=False)
    home = tmp_path / "home"
    (home / ".cache").mkdir(parents=True, mode=0o755)
    settings = Settings(workspace_root=tmp_path / "ws")
    original, stage = home / ".config" / "gh", settings.gh_config_dir
    body = QueryRequest(agent="claude", prompt="x", sandbox=sandbox)
    options = build_options(body, settings, tmp_path, home)
    assert options.disallowed_tools == [
        f"Read(/{original})",
        f"Read(/{original}/**)",
        f"Edit(/{stage})",
        f"Edit(/{stage}/**)",
    ]
    assert options.env["GH_CONFIG_DIR"] == str(stage)
    assert not options.env["GH_TOKEN"]
    assert not options.env["GITHUB_TOKEN"]
    filesystem = build_sandbox_settings(settings, home)["filesystem"]
    assert str(original) in filesystem["denyRead"]
    assert str(original) not in filesystem["allowRead"]
    assert str(stage) in filesystem["denyWrite"]


@pytest.mark.asyncio
async def test_unisolated_backends_get_staged_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Muse and agy cannot deny reads; gh still uses the staged login only."""
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR"):
        monkeypatch.setenv(name, "inherited")
    spawn = AsyncMock()
    monkeypatch.setattr(muse.MuseClient, "spawn", spawn)
    await muse._close(await muse._spawn(None, None, gh_config_dir=tmp_path))
    assert spawn.await_args is not None
    for env in (spawn.await_args.args[0].env, agy.child_env(None, tmp_path)):
        assert env["GH_CONFIG_DIR"] == str(tmp_path)
        assert "GH_TOKEN" not in env
        assert "GITHUB_TOKEN" not in env


REAL_GH = shutil.which("gh")


@pytest.mark.skipif(REAL_GH is None, reason="gh is not installed")
def test_git_credential_reads_staged_file(tmp_path: Path) -> None:
    """The real gh serves git from a read-only staged directory, offline."""
    creds = GhCredentials(tmp_path / "gh")
    creds.open()
    creds._stage("fake-token")
    creds.directory.chmod(0o500)
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [str(REAL_GH), "auth", "git-credential", "get"],
        input="protocol=https\nhost=github.com\n\n",
        env={"HOME": str(tmp_path), **ghcred.gh_env(creds.directory)},
        capture_output=True,
        text=True,
        check=True,
    )
    creds.directory.chmod(0o700)
    assert "username=x-access-token\npassword=fake-token\n" in result.stdout
