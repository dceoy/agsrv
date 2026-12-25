"""Request and response models."""

from __future__ import annotations

from typing import Any, Literal

# Pydantic resolves these Literal aliases at runtime, so the import cannot
# move into a TYPE_CHECKING block.
from claude_agent_sdk import EffortLevel, PermissionMode  # ruff: ignore[typing-only-third-party-import]
from pydantic import BaseModel, ConfigDict, Field, StrictBool


class QueryRequest(BaseModel):
    """One ephemeral agent run. Unknown (e.g. session) fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    agent: Literal["claude"]
    prompt: str = Field(min_length=1)
    model: str | None = None
    cwd: str | None = None
    allowed_tools: list[str] | None = None
    permission_mode: PermissionMode | None = None
    max_turns: int | None = Field(default=None, ge=1, le=1000)
    effort: EffortLevel | None = None
    fast_mode: StrictBool | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)
    include_messages: bool = True
    sandbox: bool = True


class CodexOptions(BaseModel):
    """Codex sandbox and service settings."""

    model_config = ConfigDict(extra="forbid")
    sandbox: Literal["read-only", "workspace-write"] = "read-only"
    network_access: bool = False
    service_tier: Literal["fast", "priority", "flex", "ultrafast", "default"] | None = (
        None
    )


class CodexQueryRequest(BaseModel):
    """One ephemeral Codex run."""

    model_config = ConfigDict(extra="forbid")
    agent: Literal["codex"]
    prompt: str = Field(min_length=1)
    model: str | None = None
    effort: Literal["minimal", "low", "medium", "high", "xhigh"] | None = None
    cwd: str | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)
    include_messages: bool = True
    options: CodexOptions = Field(default_factory=CodexOptions)


class QueryResponse(BaseModel):
    """Final agent result with an optional message transcript."""

    agent: Literal["claude"] = "claude"
    result: str | None
    session_id: str
    model: str | None
    subtype: str
    is_error: bool
    num_turns: int
    duration_ms: int
    duration_api_ms: int
    total_cost_usd: float | None
    usage: dict[str, Any] | None
    stop_reason: str | None
    messages: list[dict[str, Any]]


class CodexQueryResponse(BaseModel):
    """Final Codex result and backend metadata."""

    agent: Literal["codex"]
    result: str | None
    model: str | None
    is_error: bool
    duration_ms: int
    usage: dict[str, Any] | None
    backend: dict[str, Any]


class MuseQueryRequest(BaseModel):
    """One ephemeral Muse run."""

    model_config = ConfigDict(extra="forbid")
    agent: Literal["muse"]
    prompt: str = Field(min_length=1)
    model: str | None = None
    effort: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"]
        | None
    ) = None
    cwd: str | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)
    include_messages: bool = True
    sandbox: bool = True


class MuseQueryResponse(BaseModel):
    """Final Muse result and backend metadata."""

    agent: Literal["muse"]
    result: str | None
    model: str | None
    is_error: bool
    duration_ms: int
    usage: dict[str, Any] | None
    backend: dict[str, Any]


class AgyQueryRequest(BaseModel):
    """One ephemeral Antigravity (agy) ACP run."""

    model_config = ConfigDict(extra="forbid")
    agent: Literal["agy"]
    prompt: str = Field(min_length=1)
    model: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
    )
    cwd: str | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)
    include_messages: bool = True
    sandbox: bool = True


class AgyQueryResponse(BaseModel):
    """Final agy result and backend metadata.

    ``model`` is the model reported by agy, or ``None`` when unreported; the
    requested model is in ``backend.requested_model``.
    """

    agent: Literal["agy"]
    result: str | None
    model: str | None
    is_error: bool
    error_code: str | None = None
    permission_denials: int = 0
    duration_ms: int
    usage: dict[str, Any] | None
    backend: dict[str, Any]


class InfoResponse(BaseModel):
    """Server capabilities and defaults."""

    version: str
    stateless: bool
    default_model: str | None
    workspace_root: str
    default_permission_mode: str
    default_allowed_tools: list[str]
    max_concurrency: int
    auth_required: bool
    sandbox_allowed_domains: list[str]


class ActivityEntry(BaseModel):
    """One in-flight agent operation for ``GET /v1/activity``."""

    activity_id: str
    kind: Literal["sync_query", "job"]
    agent: Literal["claude", "codex", "muse", "agy"]
    model: str | None
    workspace: str | None
    state: Literal["running", "waiting"]
    waiting_for: Literal["slot", "workspace", "probe"] | None
    job_id: str | None
    started_at: str


class ActivityCounts(BaseModel):
    """Activity totals by kind."""

    sync_query: int
    job: int
    total: int


class CapacityEntry(BaseModel):
    """Concurrency capacity for one agent."""

    limit: int
    in_use: int


class ActivityResponse(BaseModel):
    """Snapshot of in-flight operations at ``generated_at``."""

    generated_at: str
    activities: list[ActivityEntry]
    counts: ActivityCounts
    capacity: dict[str, CapacityEntry]
    gh_credential: Literal["idle", "ready", "unconfigured", "degraded"]
