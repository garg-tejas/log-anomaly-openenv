"""
Tests for Log Anomaly Investigation Environment.

Run with: pytest tests/ -v
"""

import pytest

from grader import InvestigationGrader
from models import AnomalyType, DifficultyLevel, LogAction, SubmitAnswer
from server.log_anomaly_environment import LogAnomalyEnvironment


class TestGrader:
    """Tests for InvestigationGrader class."""

    def setup_method(self):
        self.grader = InvestigationGrader()

    def test_grade_exact_match(self):
        prediction = SubmitAnswer(
            anomaly_type=AnomalyType.ERROR_SPIKE,
            component="service_a",
            start_time="2024-01-15T10:00:00",
            end_time="2024-01-15T10:30:00",
        )
        ground_truth = {
            "anomaly_type": "error_spike",
            "component": "service_a",
            "start_time": "2024-01-15T10:00:00",
            "end_time": "2024-01-15T10:30:00",
            "episode_id": "test_1",
            "task_id": "test_task",
            "difficulty": "easy",
        }
        result = self.grader.grade(prediction, ground_truth, steps_used=5, total_steps=15)
        assert result.reward > 0.9  # Near perfect score
        assert result.component_score == 1.0
        assert result.type_score == 1.0

    def test_grade_partial_component(self):
        prediction = SubmitAnswer(
            anomaly_type=AnomalyType.ERROR_SPIKE,
            component="service",  # Partial match (actual is "service_a")
            start_time="2024-01-15T10:00:00",
            end_time="2024-01-15T10:30:00",
        )
        ground_truth = {
            "anomaly_type": "error_spike",
            "component": "service_a",
            "start_time": "2024-01-15T10:00:00",
            "end_time": "2024-01-15T10:30:00",
            "episode_id": "test_2",
            "task_id": "test_task",
            "difficulty": "easy",
        }
        result = self.grader.grade(prediction, ground_truth, steps_used=5)
        assert result.component_score > 0.0
        assert result.component_score < 1.0

    def test_grade_wrong_type(self):
        prediction = SubmitAnswer(
            anomaly_type=AnomalyType.MEMORY_LEAK,  # Wrong type
            component="service_a",
            start_time="2024-01-15T10:00:00",
            end_time="2024-01-15T10:30:00",
        )
        ground_truth = {
            "anomaly_type": "error_spike",
            "component": "service_a",
            "start_time": "2024-01-15T10:00:00",
            "end_time": "2024-01-15T10:30:00",
            "episode_id": "test_3",
            "task_id": "test_task",
            "difficulty": "easy",
        }
        result = self.grader.grade(prediction, ground_truth, steps_used=5)
        assert result.type_score == 0.0

    def test_grade_no_answer(self):
        ground_truth = {
            "anomaly_type": "error_spike",
            "component": "service_a",
            "start_time": "2024-01-15T10:00:00",
            "end_time": "2024-01-15T10:30:00",
            "episode_id": "test_4",
            "task_id": "test_task",
            "difficulty": "easy",
        }
        result = self.grader.grade(None, ground_truth, steps_used=15)
        assert result.reward == 0.0
        assert result.episode_complete is False


class TestLogAnomalyEnvironment:
    """Tests for LogAnomalyEnvironment class."""

    def setup_method(self):
        self.env = LogAnomalyEnvironment()

    def teardown_method(self):
        self.env.close()

    @pytest.mark.parametrize("level", list(DifficultyLevel))
    def test_reset(self, level):
        obs = self.env.reset(difficulty=level.value, seed=42)
        assert obs.steps_remaining == 20
        assert obs.task_difficulty == level
        assert obs.answer_submitted is False
        assert self.env.state.episode_id

    def test_step_bash_command(self):
        self.env.reset(difficulty="easy", seed=42)
        action = LogAction(action_type="bash", command="cat log.txt | head -5")
        obs = self.env.step(action)
        assert obs.steps_remaining == 19
        # Command info is in metadata
        assert "command" in obs.metadata
        assert obs.metadata["command"] == "cat log.txt | head -5"

    def test_step_forbidden_command(self):
        self.env.reset(difficulty="easy", seed=42)
        action = LogAction(action_type="bash", command="rm -rf /")
        obs = self.env.step(action)
        assert (
            "not allowed" in obs.command_output.lower() or "forbidden" in obs.command_output.lower()
        )

    def test_multiple_steps(self):
        self.env.reset(difficulty="easy", seed=42)
        for _ in range(5):
            action = LogAction(action_type="bash", command="head -10 log.txt")
            self.env.step(action)
        assert self.env.state.step_count == 5


class TestIntegration:
    """Integration tests for full episode workflow."""

    def test_full_episode(self):
        env = LogAnomalyEnvironment()

        # Reset
        env.reset(difficulty="easy", seed=999)
        episode_id = env.state.episode_id
        gt = env.episode.ground_truth  # Access via episode object

        # Execute some commands
        commands = [
            "head -20 log.txt",
            "grep ERROR log.txt | head -10",
            "awk '{print $3}' log.txt | sort | uniq -c | sort -rn",
        ]
        for cmd in commands:
            action = LogAction(action_type="bash", command=cmd)
            env.step(action)

        # Submit answer
        action = LogAction(
            action_type="submit",
            anomaly_type=gt["anomaly_type"],
            component=gt["component"],
            start_time=gt["start_time"],
            end_time=gt["end_time"],
        )
        env.step(action)

        # Get result
        result = env.episode.get_result()
        assert result is not None
        assert result.episode_id == episode_id
        assert result.reward >= 0
        assert result.episode_complete is True

        env.close()
