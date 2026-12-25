"""Bash sandbox settings for default-on sandboxed agent runs.

CLI schema keys beyond the SDK TypedDict are forwarded verbatim; verified
against bundled CLI 2.1.325/2.1.327.
"""

from __future__ import annotations

import os
import stat
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import claude_agent_sdk

if TYPE_CHECKING:
    from collections.abc import Iterable

    from claude_agent_sdk import SdkPluginConfig

    from agsrv.config import Settings

SANDBOX_DENIED_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "AGSRV_API_KEY",
    "CLAUDE_CODE_MESSAGING_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    # Agents get a staged gh configuration instead; see ``agsrv.ghcred``.
    "GH_TOKEN",
    "GITHUB_TOKEN",
)


GH_HOSTS_FILE = "hosts.yml"
_CACHE_MODE = 0o700

_SDK_DIR = Path(claude_agent_sdk.__file__).parent


class SandboxSetupError(Exception):
    """Raised when the sandbox prerequisites cannot be established safely."""


def service_home() -> Path:
    """Return the absolute home directory of the server user.

    Returns:
        Absolute home directory.

    Raises:
        SandboxSetupError: If the home directory is unknown or not absolute.
    """
    try:
        home = Path.home()
    except (RuntimeError, KeyError, OSError) as exc:
        msg = "sandbox unavailable: service home directory is unknown"
        raise SandboxSetupError(msg) from exc
    if not home.is_absolute():
        msg = "sandbox unavailable: service home directory is not absolute"
        raise SandboxSetupError(msg)
    return home


def bundled_cli_path() -> Path:
    """Return the Claude CLI executable bundled with the installed SDK.

    Returns:
        Path of the bundled executable.

    Raises:
        SandboxSetupError: If it is missing or not executable.
    """
    cli = _SDK_DIR / "_bundled" / "claude"
    if not cli.is_file() or not os.access(cli, os.X_OK):
        msg = "sandbox unavailable: bundled Claude CLI is missing or not executable"
        raise SandboxSetupError(msg)
    return cli


def _trusted_dir(path: Path) -> os.stat_result:
    """Return lstat of ``path`` after checking it is our own real directory.

    Args:
        path: Directory to inspect without following a leaf symlink.

    Returns:
        The ``lstat`` result.

    Raises:
        SandboxSetupError: If it is not a non-symlink directory owned by us.
    """
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        msg = "sandbox unavailable: cache path is not an owned directory"
        raise SandboxSetupError(msg)
    return info


def _ensure_dir(path: Path) -> None:
    """Create ``path`` (0o700) if absent, then verify it is trusted."""
    with suppress(FileExistsError):
        path.mkdir(mode=0o700)
    _trusted_dir(path)


def _tighten(path: Path) -> None:
    """Make ``path`` exactly 0o700 or fail closed.

    Raises:
        SandboxSetupError: If the mode is not exactly 0o700 after tightening.
    """
    if stat.S_IMODE(path.lstat().st_mode) != _CACHE_MODE:
        path.chmod(_CACHE_MODE)
        if stat.S_IMODE(path.lstat().st_mode) != _CACHE_MODE:
            msg = (
                "sandbox unavailable: cache directory permissions cannot be set to 0700"
            )
            raise SandboxSetupError(msg)


def ensure_private_dir(path: Path) -> None:
    """Create or verify an owned, non-symlink 0o700 directory."""
    _ensure_dir(path)
    _tighten(path)


def _check_parent_not_writable(parent: Path) -> None:
    """Reject a group/other-writable parent, where the leaf could be replaced.

    Raises:
        SandboxSetupError: If group or other write bits are set.
    """
    if stat.S_IMODE(parent.lstat().st_mode) & 0o022:
        msg = "sandbox unavailable: cache parent directory is group or other writable"
        raise SandboxSetupError(msg)


def prepare_sandbox_cache(home: Path) -> Path:
    """Create or verify the dedicated cache directory without trusting it.

    The parent ``~/.cache`` and the leaf must be real directories (symlinks are
    not followed) owned by the current user. A leaf with group/other
    permissions is set to exactly 0o700 and verified. A group/other-writable
    parent is rejected.

    Args:
        home: Absolute home directory of the server user.

    Returns:
        The verified cache directory.

    Raises:
        SandboxSetupError: On any failure; the caller must not run the agent.
    """
    cache = sandbox_cache_dir(home)
    try:
        _private_dir(cache)
    except OSError as exc:
        msg = "sandbox unavailable: cache directory setup failed"
        raise SandboxSetupError(msg) from exc
    return cache


def _private_dir(path: Path) -> None:
    """Create or verify an owned 0o700 ``path`` under an owned, safe parent."""
    _ensure_dir(path.parent)
    _check_parent_not_writable(path.parent)
    ensure_private_dir(path)


def _overlaps(path: Path, root: Path) -> bool:
    """Return whether either path contains the other."""
    return path.is_relative_to(root) or root.is_relative_to(path)


def _resolve_or_none(path: Path) -> Path | None:
    """Return ``path.resolve()``, or ``None`` if it cannot be resolved.

    Python 3.11-3.12 raise ``RuntimeError`` on a loop even for a non-strict
    resolve, unlike 3.13+. Resolution can also raise ``OSError`` (denied
    search permission, a vanishing path, a loop) on any version.
    """
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


def _resolve_strict_or_absent(path: Path) -> Path | None:
    """Return ``path.resolve(strict=True)``, or ``None`` if genuinely absent.

    A missing target (including a dangling link or a non-directory entry)
    returns ``None``; search-permission denials and loops propagate so the
    caller fails closed instead of trusting a partially resolved path.
    """
    try:
        return path.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _resolve_root(path: Path) -> Path | None:
    """Strictly resolve a writable root, falling back when it does not exist.

    Returns:
        The resolved root, its non-strict resolution if absent, or ``None``
        on a denial or loop.
    """
    try:
        return path.resolve(strict=True)
    except FileNotFoundError:
        return _resolve_or_none(path)
    except (OSError, RuntimeError):
        return None


def _symlink_hops(path: Path) -> list[Path] | None:
    """Return every path visited following symlinks one hop at a time.

    The earliest symlink prefix is substituted and scanning restarts, so
    each link's own location is yielded before it is followed. Returns
    ``None`` on a symlink loop.
    """
    current = path if path.is_absolute() else Path.cwd() / path
    hops: list[Path] = []
    for _ in range(40):
        prefix = Path(current.anchor)
        link: Path | None = None
        for part in current.parts[1:]:
            prefix /= part
            if prefix.is_symlink():
                link = prefix
                break
        if link is None:
            hops.append(Path(os.path.normpath(current)))
            return hops
        hops.append(Path(os.path.normpath(link)))
        target = link.readlink()
        if not target.is_absolute():
            target = link.parent / target
        remainder = current.relative_to(link)
        current = target if remainder == Path() else target / remainder
    return None


def _chain_overlaps_writable(path: Path, writable: list[Path]) -> bool:
    """Return whether any symlink hop on ``path`` lies in a writable root."""
    hops = _symlink_hops(path)
    if hops is None:
        return True
    return any(_overlaps(hop, root) for hop in hops for root in writable)


def _skills_overlap_writable(
    skills: Path, home: Path, writable_roots: Iterable[Path]
) -> bool:
    """Return whether the resolved skill store or a skill in it is writable."""
    store = _resolve_strict_or_absent(skills)
    roots = [
        _resolve_root(sandbox_cache_dir(home)),
        *(_resolve_root(root) for root in writable_roots),
    ]
    if store is None or any(root is None for root in roots):
        return True
    writable = [root for root in roots if root is not None]
    overlaps = any(_overlaps(store, root) for root in writable) or (
        _chain_overlaps_writable(skills, writable)
    )
    entries: Iterable[Path] = () if overlaps else store.iterdir()
    for entry in entries:
        if overlaps:
            break
        resolved = _resolve_strict_or_absent(entry)
        if resolved is not None and any(_overlaps(resolved, root) for root in writable):
            overlaps = True
            break
        if _chain_overlaps_writable(entry, writable):
            overlaps = True
            break
        skill_file_path = entry / "SKILL.md"
        skill_file = _resolve_strict_or_absent(skill_file_path)
        if skill_file is not None and (
            any(_overlaps(skill_file, root) for root in writable)
            or _chain_overlaps_writable(skill_file_path, writable)
        ):
            overlaps = True
    return overlaps


def _skills_link_ok(root: Path, link: Path, skills: Path) -> bool:
    """Create the plugin ``skills`` symlink and verify the root has nothing else.

    Returns:
        Whether the root holds exactly the expected symlink.
    """
    _private_dir(root.parent)
    _private_dir(root)
    with suppress(FileExistsError):
        link.symlink_to(skills)
    return list(root.iterdir()) == [link] and link.readlink() == skills


def prepare_skills_plugin(
    home: Path, writable_roots: Iterable[Path] = ()
) -> SdkPluginConfig | None:
    """Expose the owner's ``~/.claude/skills`` as a skills-only local plugin.

    The CLI reads ``~/.claude/skills`` only through the ``user`` setting
    source, which would also load hooks, plugins, permission rules, env and
    model from ``~/.claude/settings.json``. A plugin root holding nothing but a
    ``skills`` symlink loads the skills alone, as ``user:<name>``. The root
    sits outside every sandbox-writable path, so a run cannot plant hooks or
    other plugin components in it.

    Args:
        home: Absolute home directory of the server user.
        writable_roots: Additional sandbox-writable roots (the workspace
            root); the sandbox cache always counts as writable. If the
            resolved skill store, any skill in it, or any skill's resolved
            ``SKILL.md`` overlaps a writable root, or any symlink hop on those
            paths lies in a writable root, a run could rewrite skills that
            later runs load, so the plugin is skipped.

    Returns:
        Plugin config, or ``None`` if the owner has no skills directory, it
        cannot be inspected, or loading it would expose writable skills.

    Raises:
        SandboxSetupError: If the plugin root is unsafe or has other content.
    """
    skills = home / ".claude" / "skills"
    try:
        # The probe can raise PermissionError on Python 3.12 (unlike 3.13+),
        # and detection can fail the same way at every path a sandboxed run
        # or a damaged owner layout controls. Skills are optional, so any
        # detection failure skips the plugin instead of failing the query.
        if not skills.is_dir():
            return None
        if _skills_overlap_writable(skills, home, writable_roots):
            return None
    except (OSError, RuntimeError):
        return None
    root = home / ".cache" / "agsrv-skills" / "user"
    link = root / "skills"
    try:
        expected = _skills_link_ok(root, link, skills)
    except (OSError, RuntimeError) as exc:
        msg = "skills plugin unavailable: plugin directory setup failed"
        raise SandboxSetupError(msg) from exc
    if not expected:
        msg = "skills plugin unavailable: plugin directory has unexpected content"
        raise SandboxSetupError(msg)
    return {"type": "local", "path": str(root)}


def sandbox_cache_dir(home: Path) -> Path:
    """Return the dedicated cache directory for sandboxed runs.

    Args:
        home: Home directory of the server user.

    Returns:
        Path of the only writable location outside the working directory.
    """
    return home / ".cache" / "agsrv-sandbox"


def original_config_paths(home: Path) -> list[str]:
    """Return every path of the host's own gh configuration.

    Args:
        home: Home directory of the server user.

    Returns:
        Candidate directories, their symlink targets, and the target of a
        ``hosts.yml`` that is itself a symlink.
    """
    directories = [str(home / ".config" / "gh")]
    if xdg := os.environ.get("XDG_CONFIG_HOME"):
        directories.append(str(Path(xdg) / "gh"))
    if configured := os.environ.get("GH_CONFIG_DIR"):
        directories.append(configured)
    paths: list[str] = []
    for directory in directories:
        hosts = str(Path(directory) / GH_HOSTS_FILE)
        real = os.path.realpath(directory)
        paths += [str(Path(directory).absolute()), real]
        if not Path(os.path.realpath(hosts)).is_relative_to(real):
            paths.append(os.path.realpath(hosts))
    return list(dict.fromkeys(paths))


def build_sandbox_settings(settings: Settings, home: Path) -> dict[str, Any]:
    """Build the fail-closed CLI ``sandbox`` settings.

    The host's gh configuration is denied; the staged one is read-only.

    Args:
        settings: Server settings.
        home: Home directory of the server user.

    Returns:
        Sandbox settings for ``ClaudeAgentOptions.sandbox``.
    """
    return {
        "enabled": True,
        "failIfUnavailable": True,
        "autoAllowBashIfSandboxed": False,
        "allowUnsandboxedCommands": False,
        "enableWeakerNestedSandbox": False,
        "network": {
            "allowedDomains": list(settings.claude_sandbox_allowed_domains),
            "allowAllUnixSockets": False,
        },
        "filesystem": {
            "allowWrite": [str(sandbox_cache_dir(home))],
            "denyWrite": [str(settings.gh_config_dir)],
            "denyRead": [
                str(home / ".ssh"),
                str(home / ".gnupg"),
                str(home / ".aws"),
                str(home / ".config"),
                str(home / ".claude.json"),
                str(home / ".claude" / ".credentials.json"),
                str(home / "Dropbox"),
                "/run/user",
                "/run/dbus",
                *original_config_paths(home),
            ],
            "allowRead": [
                str(settings.gh_config_dir),
                str(home / ".config" / "uv"),
            ],
        },
        "credentials": {
            "envVars": [{"name": n, "mode": "deny"} for n in SANDBOX_DENIED_ENV_VARS]
        },
    }


def sandbox_env(home: Path, tmpdir: Path | None = None) -> dict[str, str]:
    """Build environment variables that redirect caches into the sandbox dir.

    Args:
        home: Home directory of the server user.
        tmpdir: Private per-turn temporary directory.

    Returns:
        Environment variables for the CLI process.
    """
    cache = sandbox_cache_dir(home)
    return {
        **({"TMPDIR": str(tmpdir)} if tmpdir is not None else {}),
        "XDG_CACHE_HOME": str(cache),
        "npm_config_cache": str(cache / "npm"),
        "npm_config_store_dir": str(cache / "pnpm-store"),
    }
