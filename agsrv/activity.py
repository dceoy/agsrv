"""In-process registry of in-flight agent operations for ``GET /v1/activity``."""

from __future__ import annotations

import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

# bearer:disable object
Kind = Literal["sync_query", "job"]
# bearer:disable object
Agent = Literal["claude", "codex", "muse", "agy"]
# bearer:disable object
State = Literal["running", "waiting"]
# slot: agent concurrency slot; workspace: exclusive workspace lease;
# probe: availability handshake that must pass before the turn may start.
# bearer:disable object
Waiting = Literal["slot", "workspace", "probe"]


@dataclass
class Activity:
    """One registered operation; never holds prompts, results or headers."""

    activity_id: str
    kind: Kind
    agent: Agent
    model: str | None
    workspace: str | None
    job_id: str | None
    started_at: datetime
    state: State = "waiting"
    waiting_for: Waiting | None = "slot"

    def wait(self, reason: Waiting) -> None:
        """Mark the operation as blocked on ``reason``."""
        self.state, self.waiting_for = "waiting", reason

    def run(self) -> None:
        """Mark the operation as executing the agent turn."""
        self.state, self.waiting_for = "running", None

    def public(self) -> dict[str, object]:
        """Return the wire representation.

        Returns:
            Contract fields only.
        """
        return {
            "activity_id": self.activity_id,
            "kind": self.kind,
            "agent": self.agent,
            "model": self.model,
            "workspace": self.workspace,
            "state": self.state,
            "waiting_for": self.waiting_for,
            "job_id": self.job_id,
            "started_at": self.started_at.isoformat().replace("+00:00", "Z"),
        }


class Registry:
    """Track operations between registration and their ``finally`` cleanup."""

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._items: dict[str, Activity] = {}

    @contextmanager
    def track(
        self,
        kind: Kind,
        agent: Agent,
        *,
        model: str | None,
        workspace: Path | None,
        job_id: str | None = None,
    ) -> Generator[Activity, None, None]:
        """Register an operation until the block exits on any path.

        Yields:
            The live entry, whose state the caller updates.
        """
        prefix = "job" if kind == "job" else "q"
        activity = Activity(
            activity_id=f"{prefix}_{secrets.token_hex(8)}",
            kind=kind,
            agent=agent,
            model=model,
            workspace=str(workspace) if workspace is not None else None,
            job_id=job_id,
            started_at=datetime.now(UTC),
        )
        self._items[activity.activity_id] = activity
        try:
            yield activity
        finally:
            self._items.pop(activity.activity_id, None)

    def snapshot(self) -> list[Activity]:
        """Return live entries in deterministic order.

        Returns:
            Entries sorted by ``started_at`` then ``activity_id``.
        """
        return sorted(self._items.values(), key=lambda a: (a.started_at, a.activity_id))
