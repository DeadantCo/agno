"""Shared utilities for agent / team / workflow run loops."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, Dict, List, Optional, TypeVar, Union

if TYPE_CHECKING:
    from agno.run.agent import RunOutput
    from agno.run.team import TeamRunOutput
    from agno.run.workflow import WorkflowRunOutput
    from agno.session.agent import AgentSession
    from agno.session.team import TeamSession
    from agno.session.workflow import WorkflowSession

HistorySessionT = TypeVar("HistorySessionT", "AgentSession", "TeamSession")


def collect_tool_calls(
    session: Union["AgentSession", "TeamSession"], num_calls: Optional[int], tool_name: Optional[str]
) -> List[Dict[str, Any]]:
    """Visit newest runs first, retaining the original call order within each run."""
    calls: List[Dict[str, Any]] = []
    for run in reversed(session.runs or []):
        if not run or not run.messages:
            continue
        for message in run.messages:
            for call in message.tool_calls or []:
                if tool_name is not None:
                    function = call.get("function")
                    if not isinstance(function, dict) or function.get("name") != tool_name:
                        continue
                calls.append(call)
                if num_calls and len(calls) >= num_calls:
                    return calls
    return calls


def resolve_run_index(
    session: Union["AgentSession", "TeamSession", "WorkflowSession"],
    run: Union["RunOutput", "TeamRunOutput", "WorkflowRunOutput", Any],
) -> Optional[int]:
    """Find the position of ``run`` within ``session.runs``.

    Called after ``session.upsert_run(...)``: returns the 0-based index of the
    run that matches ``run.run_id``. Returns ``None`` when the run cannot be
    located (missing ``run_id``, no runs on the session, or ``run_id`` not
    present in ``session.runs``) — callers pass the result straight through to
    ``save_run``/``asave_run`` as ``run_index``, so ``None`` stores NULL rather
    than silently colliding with an unrelated run's position.
    """
    runs = session.runs or []
    if not runs:
        return None

    target_id = getattr(run, "run_id", None)
    if target_id is None and isinstance(run, dict):
        target_id = run.get("run_id")

    if target_id is None:
        return None

    for idx, existing in enumerate(runs):
        existing_id = existing.get("run_id") if isinstance(existing, dict) else getattr(existing, "run_id", None)
        if existing_id == target_id:
            return idx
    return None


def continue_history_session(
    session: HistorySessionT,
    run: Optional[Union["RunOutput", "TeamRunOutput"]],
) -> HistorySessionT:
    """Return a copy of ``session`` without the continued run.

    The continued run's messages are its input, so it must not also come back as history, whatever
    its stored status. The original session and its runs are left untouched, including cached sessions.
    """
    if run is None:
        return session
    history_session = copy(session)
    history_session.runs = [r for r in session.runs or [] if r.run_id != run.run_id]
    return history_session
