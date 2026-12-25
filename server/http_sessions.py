"""
Plain-HTTP episodes for curl users, plus /tasks, /grade and /baseline.

OpenEnv's own HTTP handlers create a new environment for every request, so a
``/reset`` followed by a ``/step`` lands in two different episodes. These routes
replace them with real sessions keyed by ``episode_id``. WebSocket clients are
unaffected and remain the right choice for concurrent evaluation.
"""

import uuid
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from baselines import run_baseline
from grader import InvestigationGrader, TaskGenerator
from models import DifficultyLevel, LogAction, LogObservation
from server.log_anomaly_environment import LogAnomalyEnvironment
from server.registry import RESULTS

MAX_HTTP_SESSIONS = 64
ACTION_FIELDS = set(LogAction.model_fields) - {"metadata"}


class ResetBody(BaseModel):
    """Options for a new episode. Unknown fields are ignored by the environment."""

    model_config = ConfigDict(extra="allow")

    seed: Optional[int] = Field(default=None, ge=0)
    episode_id: Optional[str] = Field(default=None, min_length=1, max_length=255)
    difficulty: str = "easy"


class BaselineBody(BaseModel):
    """Options for a scripted baseline run."""

    policy: str = "reference"
    difficulty: Optional[DifficultyLevel] = None
    episodes: int = Field(default=3, ge=1, le=20, description="Episodes per difficulty")
    seed: int = Field(default=42, ge=0)


class _Session:
    def __init__(self) -> None:
        self.env = LogAnomalyEnvironment()
        self.lock = Lock()


class HttpSessions:
    """Bounded LRU of live episodes."""

    def __init__(self, max_size: int = MAX_HTTP_SESSIONS):
        self._max_size = max_size
        self._lock = Lock()
        self._sessions: "OrderedDict[str, _Session]" = OrderedDict()

    def create(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """Start an episode and return its first observation."""
        session = _Session()
        options["episode_id"] = options.get("episode_id") or str(uuid.uuid4())
        try:
            observation = session.env.reset(**options)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        evicted = []
        with self._lock:
            evicted.append(self._sessions.pop(options["episode_id"], None))
            self._sessions[options["episode_id"]] = session
            while len(self._sessions) > self._max_size:
                evicted.append(self._sessions.popitem(last=False)[1])
        for old in filter(None, evicted):
            with old.lock:
                old.env.close()
        return _payload(options["episode_id"], observation)

    def get(self, episode_id: Optional[str]) -> _Session:
        """Look up a session; without an id, the most recently used one."""
        with self._lock:
            if episode_id is None and self._sessions:
                episode_id = next(reversed(self._sessions))
            session = self._sessions.get(episode_id or "")
            if session is None:
                raise HTTPException(404, "No such episode. Call POST /reset first.")
            self._sessions.move_to_end(episode_id or "")
            return session


def _payload(episode_id: str, observation: LogObservation) -> Dict[str, Any]:
    return {
        "episode_id": episode_id,
        "observation": observation.model_dump(exclude={"reward", "done", "metadata"}),
        "reward": observation.reward,
        "done": observation.done,
    }


def _parse_action(body: Dict[str, Any]) -> LogAction:
    """Accept both ``{"action": {...}}`` (OpenEnv) and the action fields on their own."""
    action = body.get("action")
    if action is None:
        action = {k: v for k, v in body.items() if k in ACTION_FIELDS}
    try:
        return LogAction.model_validate(action)
    except ValidationError as e:
        raise HTTPException(
            422, e.errors(include_url=False, include_context=False, include_input=False)
        ) from None


def install_routes(app: FastAPI) -> None:
    """Replace the stateless routes on an OpenEnv app and add the extra ones."""
    replaced = {"/reset", "/step", "/state"}
    app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", "") not in replaced]

    sessions = HttpSessions()
    router = APIRouter()

    # Plain `def` handlers: FastAPI runs them in its thread pool, so a slow
    # command does not block the event loop.
    @router.post("/reset", tags=["Environment Control"])
    def reset(body: Optional[ResetBody] = None) -> Dict[str, Any]:
        """Start an episode. The returned episode_id addresses it in later calls."""
        return sessions.create((body or ResetBody()).model_dump())

    @router.post("/step", tags=["Environment Control"])
    def step(body: Dict[str, Any], episode_id: Optional[str] = Query(None)) -> Dict[str, Any]:
        """Run one action. Without an episode_id, the latest HTTP episode is used."""
        action = _parse_action(body)
        timeout_s = body.get("timeout_s")
        if timeout_s is not None and not (isinstance(timeout_s, (int, float)) and timeout_s > 0):
            raise HTTPException(422, "timeout_s must be a positive number")
        session = sessions.get(
            episode_id or (str(body["episode_id"]) if body.get("episode_id") else None)
        )
        with session.lock:
            if session.env.episode is None:
                raise HTTPException(404, "No such episode. Call POST /reset first.")
            observation = session.env.step(action, timeout_s=timeout_s)
            return _payload(session.env.state.episode_id or "", observation)

    @router.get("/state", tags=["State Management"])
    def state(episode_id: Optional[str] = Query(None)) -> Dict[str, Any]:
        """Current state of an episode."""
        try:
            return sessions.get(episode_id).env.state.model_dump()
        except HTTPException:
            if episode_id is not None:
                raise
            return LogAnomalyEnvironment().state.model_dump()  # nothing started yet

    @router.get("/tasks", tags=["Environment Info"])
    def tasks() -> Dict[str, Any]:
        """List the graded tasks."""
        return TaskGenerator(InvestigationGrader()).list_tasks()

    @router.get("/grade/{episode_id}", tags=["Environment Info"])
    def grade(episode_id: str) -> Dict[str, Any]:
        """Score breakdown of a finished episode. The answer key is withheld in eval mode."""
        try:
            result = RESULTS.get(episode_id)
        except KeyError:
            raise HTTPException(404, "Unknown episode") from None
        if result is None:
            raise HTTPException(409, "Episode is still running")
        return result

    @router.post("/baseline", tags=["Environment Info"])
    def baseline(body: Optional[BaselineBody] = None) -> Dict[str, Any]:
        """Run a scripted, LLM-free baseline policy and return its scores."""
        options = body or BaselineBody()
        levels = [options.difficulty] if options.difficulty else list(DifficultyLevel)
        try:
            return run_baseline(
                options.policy,
                [level.value for level in levels],
                range(options.seed, options.seed + options.episodes),
            )
        except KeyError:
            raise HTTPException(422, f"Unknown policy: {options.policy}") from None

    app.include_router(router)
