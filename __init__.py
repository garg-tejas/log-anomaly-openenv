"""
Log Anomaly Investigation Environment.

A real-world OpenEnv environment for training AI agents to investigate
log anomalies using bash command exploration.

Example (with a server on port 8000):
    >>> from client import LogAnomalyEnvClient
    >>> from models import LogAction
    >>>
    >>> with LogAnomalyEnvClient(base_url="http://localhost:8000").sync() as env:
    ...     result = env.reset(difficulty="easy")
    ...     print(f"Steps remaining: {result.observation.steps_remaining}")
    ...     result = env.step(LogAction(action_type="bash", command="grep ERROR log.txt | head"))
    ...     print(result.observation.command_output)
"""

from models import (
    InvestigationAction,
    InvestigationObservation,
    InvestigationState,
    EpisodeResult,
    DifficultyLevel,
    AnomalyType,
    SubmitAnswer,
    BashCommand,
    LogLine,
)
from client import LogAnomalyEnv

__all__ = [
    "LogAnomalyEnv",
    "InvestigationAction",
    "InvestigationObservation",
    "InvestigationState",
    "EpisodeResult",
    "DifficultyLevel",
    "AnomalyType",
    "SubmitAnswer",
    "BashCommand",
    "LogLine",
]
