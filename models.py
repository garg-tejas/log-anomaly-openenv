"""
Log Anomaly Investigation Environment - Data Models.

This module defines the typed models for actions, observations, and state
used in the Log Anomaly Investigation environment.

These models inherit from the OpenEnv base classes for spec compliance.
"""

from typing import Any, Dict, Optional
from pydantic import Field, BaseModel
from enum import Enum

from openenv.core.env_server.interfaces import Action as _BaseAction
from openenv.core.env_server.interfaces import Observation as _BaseObservation
from openenv.core.env_server.interfaces import State as _BaseState


class AnomalyType(str, Enum):
    """Types of anomalies that can be injected into logs."""

    ERROR_SPIKE = "error_spike"
    MEMORY_LEAK = "memory_leak"
    SERVICE_DROPOUT = "service_dropout"
    CASCADE_FAILURE = "cascade_failure"
    LATENCY_DEGRADATION = "latency_degradation"
    AUTH_ANOMALY = "auth_anomaly"


class DifficultyLevel(str, Enum):
    """Difficulty levels for investigation tasks."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class EnvironmentMode(str, Enum):
    """
    Operating mode for the environment.

    - TRAINING: Full feedback including ground truth after submission.
      Used for RL training where agents need complete information.
    - EVAL: Limited feedback without ground truth.
      Used for fair evaluation of agent performance.
    """

    TRAINING = "training"
    EVAL = "eval"


class DataSource(str, Enum):
    """
    Source of log data for episodes.

    - SYNTHETIC: Generated synthetic logs with injected anomalies.
    - LOGHUB: Real logs from LogHub datasets (HDFS, BGL, OpenStack, Apache).
    """

    SYNTHETIC = "synthetic"
    LOGHUB = "loghub"


class LogSource(str, Enum):
    """Specific log sources from LogHub."""

    HDFS = "HDFS"
    BGL = "BGL"
    OPENSTACK = "OpenStack"
    APACHE = "Apache"


# =============================================================================
# Action Types (inherit from OpenEnv Action)
# =============================================================================


class LogAction(_BaseAction):
    """
    Action for the Log Anomaly Investigation environment.

    Supports two action types:
    - "bash": Execute a bash command to investigate logs
    - "submit": Submit final answer with anomaly identification
    """

    action_type: str = Field(..., description="Type of action: 'bash' or 'submit'")

    # For bash actions
    command: Optional[str] = Field(default=None, description="Bash command to execute")

    # For submit actions
    anomaly_type: Optional[str] = Field(default=None, description="Type of anomaly identified")
    component: Optional[str] = Field(default=None, description="Component affected by anomaly")
    start_time: Optional[str] = Field(
        default=None, description="Start time of anomaly window (ISO format)"
    )
    end_time: Optional[str] = Field(
        default=None, description="End time of anomaly window (ISO format)"
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence in answer")


# =============================================================================
# Observation Types (inherit from OpenEnv Observation)
# =============================================================================


class LogObservation(_BaseObservation):
    """
    Observation returned after each step in the Log Anomaly environment.

    Inherits from OpenEnv Observation which provides:
    - done: bool - Whether the episode has terminated
    - reward: Optional[float] - Reward signal from the last action
    - metadata: Dict[str, Any] - Additional metadata
    """

    # Command execution results
    command_output: str = Field(default="", description="Output from the bash command")
    stderr: str = Field(default="", description="Standard error output")
    exit_code: int = Field(default=0, description="Command exit code")

    # Episode context
    steps_remaining: int = Field(default=20, description="Number of steps remaining")
    total_steps: int = Field(default=20, description="Total steps allowed")
    answer_submitted: bool = Field(default=False, description="Whether answer was submitted")
    task_difficulty: str = Field(default="easy", description="Current task difficulty")

    # Narrower than the inherited bool | int | float | None
    reward: Optional[float] = Field(default=None, description="Reward signal from the last action")


# =============================================================================
# State Types (inherit from OpenEnv State)
# =============================================================================


class LogState(_BaseState):
    """
    Current state of the investigation environment.

    Inherits from OpenEnv State which provides:
    - episode_id: Optional[str] - Unique identifier for the current episode
    - step_count: int - Number of steps taken in the current episode
    """

    log_file_path: Optional[str] = Field(default=None, description="Path to log file")
    task_id: Optional[str] = Field(default=None, description="Current task identifier")
    mode: str = Field(default="eval", description="Environment operating mode")
    data_source: str = Field(default="synthetic", description="Source of log data")
    log_source: Optional[str] = Field(
        default=None, description="Specific LogHub source if applicable"
    )
    last_exit_code: int = Field(default=0, description="Exit code from last command")


# =============================================================================
# Internal Models (log lines, answers and results)
# =============================================================================


class SubmitAnswer(BaseModel):
    """Submit the final answer for the anomaly investigation."""

    anomaly_type: AnomalyType = Field(..., description="Type of anomaly identified")
    component: str = Field(..., description="Component affected by the anomaly")
    start_time: str = Field(..., description="Start time of anomaly window (ISO format)")
    end_time: str = Field(..., description="End time of anomaly window (ISO format)")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence in answer")


class LogLine(BaseModel):
    """A single normalized log line."""

    timestamp: str = Field(..., description="Normalized timestamp (ISO format)")
    severity: str = Field(..., description="Log severity level")
    component: str = Field(..., description="Source component")
    message: str = Field(..., description="Raw log message")
    raw_line: str = Field(..., description="Original log line")


class EpisodeResult(BaseModel):
    """Result of a completed episode."""

    episode_id: str
    task_id: str
    difficulty: DifficultyLevel
    reward: float
    component_score: float
    type_score: float
    window_score: float
    efficiency_score: float
    predicted_answer: Optional[SubmitAnswer] = None
    ground_truth: Dict[str, Any]
    steps_used: int
    episode_complete: bool
    decoy_matched: bool = False  # True if agent identified a decoy instead of primary
