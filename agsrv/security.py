"""Authentication, workspace confinement, and permission guards."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import uuid4

from fastapi import Header, HTTPException, Request, status

from agsrv import agy
from agsrv.sandbox import SandboxSetupError, service_home
from agsrv.tmpguard import SCRATCH_DIR

if TYPE_CHECKING:
    from agsrv.config import Settings


def require_auth(settings: Settings, authorization: str | None) -> None:
    """Enforce bearer-token authentication.

    Args:
        settings: Server settings.
        authorization: Value of the ``Authorization`` header.

    Raises:
        HTTPException: 503 if no key is configured and unauthenticated access is
            not allowed; 401 if the supplied credentials are wrong.
    """
    key = settings.api_key.strip() if settings.api_key else None
    if not key:
        if settings.allow_unauthenticated:
            return
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "agent execution disabled: AGSRV_API_KEY is not configured",
        )
    expected = f"Bearer {key}"
    if authorization is None or not secrets.compare_digest(
        authorization.encode(), expected.encode()
    ):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "invalid or missing credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


def auth_dependency(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """FastAPI dependency applying :func:`require_auth` with app settings.

    Args:
        request: Incoming request.
        authorization: Value of the ``Authorization`` header.
    """
    require_auth(request.app.state.settings, authorization)


def resolve_cwd(settings: Settings, cwd: str | None) -> Path:
    """Resolve a requested working directory inside the workspace root.

    Args:
        settings: Server settings.
        cwd: Requested directory (relative to the root, or absolute). ``None``
            resolves to a fresh per-turn scratch subdirectory of the root, so
            the root itself is never leased or used as a working directory.

    Returns:
        Resolved existing directory.

    Raises:
        HTTPException: 403 if outside the root; 400 if not an existing directory.
    """
    base = settings.workspace_root.resolve()
    if cwd is None:
        # Created at admission (``admit(..., scratch=True)``) and removed when
        # the turn ends, if still empty. Deliberately not ``resolve()``d: a
        # planted ``SCRATCH_DIR`` symlink must not turn this into an escape or a
        # sticky 403; admission creates it with no-follow operations.
        return base / SCRATCH_DIR / uuid4().hex
    path = Path(cwd)
    candidate = path if path.is_absolute() else base / path
    try:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(base):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN, "cwd is outside the workspace root"
            )
        is_dir = resolved.is_dir()
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "cwd is not a valid path"
        ) from exc
    if not is_dir:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "cwd does not exist or is not a directory"
        )
    return resolved


EGRESS_EXPANDING_MODES = frozenset({"auto", "bypassPermissions"})


def check_sandbox_opt_out(settings: Settings, *, sandbox: bool) -> None:
    """Enforce the operator's sandbox policy for Claude, Muse and agy.

    Raises:
        HTTPException: 403 if the request disables a required sandbox.
    """
    if not sandbox and not settings.allow_unsandboxed:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "unsandboxed runs are disabled")


def check_sandbox_request(
    settings: Settings, requested: bool, permission_mode: str | None = None
) -> None:
    """Reject sandboxed runs that could widen network egress.

    Args:
        settings: Server settings.
        requested: Whether the request asked for the Bash sandbox.
        permission_mode: Permission mode from the request, if any; the server
            default applies when omitted.

    Raises:
        HTTPException: 403 if the effective permission mode can expand egress.
    """
    check_sandbox_opt_out(settings, sandbox=requested)
    if not requested:
        return
    mode = permission_mode or settings.claude_permission_mode
    if mode in EGRESS_EXPANDING_MODES:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            f"permission mode {mode} is incompatible with sandbox "
            "(it can expand network egress)",
        )


def check_sandbox_cwd(cwd: Path, home: Path | None = None) -> None:
    """Reject working directories that would make the shared cache writable.

    The CLI grants write access to the whole working directory, so it must not
    be ``~/.cache``, an ancestor of it (including the home directory), or a
    location inside ``~/.cache`` other than the dedicated sandbox subtree.

    Args:
        cwd: Resolved working directory.
        home: Service home directory, if already resolved.

    Raises:
        HTTPException: 403 if the directory overlaps the shared cache; 503 if
            the service home directory is unavailable.
    """
    try:
        cache = ((home or service_home()) / ".cache").resolve()
    except SandboxSetupError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "sandbox unavailable"
        ) from exc
    if cwd.is_relative_to(cache / "agsrv-sandbox"):
        return
    if cache.is_relative_to(cwd) or cwd.is_relative_to(cache):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "cwd overlaps the shared cache and is not allowed with sandbox",
        )


def check_agy_sandbox_cwd(cwd: Path) -> None:
    """Apply :func:`check_sandbox_cwd` against ``agy``'s real home directory.

    Args:
        cwd: Resolved working directory.

    Raises:
        HTTPException: 503 if the real home directory cannot be resolved; 403
            if ``cwd`` overlaps its shared cache.
    """
    try:
        home = agy.real_home()
    except agy.AgyUnavailableError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "agy is disabled or unavailable"
        ) from exc
    check_sandbox_cwd(cwd, home)


def check_permission_mode(settings: Settings, requested: str | None) -> str:
    """Reject the unsafe ``bypassPermissions`` mode unconditionally.

    Args:
        settings: Server settings.
        requested: Permission mode from the request, if any.

    Returns:
        The effective permission mode.

    Raises:
        HTTPException: 403 if bypassPermissions is not allowed.
    """
    mode = requested or settings.claude_permission_mode
    if mode == "bypassPermissions":
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "bypassPermissions is not supported",
        )
    return mode
