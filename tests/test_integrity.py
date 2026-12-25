"""Can a score be earned without doing the task? Is an episode what its seed says?"""

import hashlib
import os
import subprocess
import sys
from datetime import datetime

import pytest

from baselines import run_baseline
from config import DIFFICULTY_CONFIGS, MAX_STEPS, parse_timestamp
from grader import InvestigationGrader
from log_utils import AnomalyInjector, generate_synthetic_log
from models import AnomalyType, LogAction, SubmitAnswer
from server.log_anomaly_environment import LogAnomalyEnvironment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def env():
    environment = LogAnomalyEnvironment()
    yield environment
    environment.close()


def bash(env, command):
    return env.step(LogAction(action_type="bash", command=command))


def submit_truth(env):
    truth = env.episode.ground_truth
    return env.step(
        LogAction(
            action_type="submit",
            anomaly_type=truth["anomaly_type"],
            component=truth["component"],
            start_time=truth["start_time"],
            end_time=truth["end_time"],
        )
    )


# --- Answer leaks -------------------------------------------------------------


@pytest.mark.parametrize("mode", ["eval", "training"])
def test_echoing_names_reveals_nothing(env, mode):
    """Shaping used to pay 0.1 for echoing the right component and 0.005 otherwise."""
    env.reset(difficulty="hard", seed=7, mode=mode)
    rewards = {bash(env, f"echo service_{c}").reward for c in "abcd"}
    assert len(rewards) == 1


def test_eval_rewards_do_not_depend_on_the_answer(env):
    """Even honest reads must not be graded mid-episode in eval mode."""
    env.reset(difficulty="hard", seed=7)
    rewards = {bash(env, f"grep -c service_{c} log.txt").reward for c in "abcd"}
    rewards |= {bash(env, f"grep service_{c} log.txt").reward for c in "abcd"}
    assert len(rewards) == 1


def test_training_shaping_pays_for_real_evidence(env):
    env.reset(difficulty="easy", seed=7, mode="training")
    component = env.episode.ground_truth["component"]
    assert bash(env, f"grep -n 'ERROR {component}' log.txt").reward == pytest.approx(0.1)


def test_eval_mode_never_returns_the_answer(env):
    first = env.reset(difficulty="medium", seed=3)
    seen = first.model_dump_json() + env.state.model_dump_json()
    seen += bash(env, "head -5 log.txt").model_dump_json()
    env.step(LogAction(action_type="submit", anomaly_type="error_spike", component="zzz"))
    seen += env.state.model_dump_json()
    truth = env.episode.ground_truth
    assert truth["end_time"] not in seen
    assert "ground_truth" not in seen
    assert env._temp_dir not in seen


# --- Reward exploits ----------------------------------------------------------


def test_final_reward_is_paid_once(env):
    env.reset(difficulty="easy", seed=1)
    final = submit_truth(env)
    assert (final.reward, final.answer_submitted) == (1.0, True)
    assert submit_truth(env).reward == 0.0
    assert bash(env, "head -1 log.txt").reward == 0.0


WINDOW = {"start_time": "2024-01-15T10:00:00", "end_time": "2024-01-15T11:00:00"}
TRUTH = {
    "anomaly_type": "error_spike",
    "component": "service_a",
    "components": ["service_a", "service_b", "service_c", "service_d"],
    "difficulty": "easy",
    **WINDOW,
}


def grade(steps=1, **answer):
    defaults = {"anomaly_type": "error_spike", "component": "service_a", **WINDOW}
    return InvestigationGrader().grade(SubmitAnswer(**{**defaults, **answer}), TRUTH, steps)


@pytest.mark.parametrize(
    "guess", ["service", "service_", "e", "a", "service_a service_b", "service_a,service_b", "_"]
)
def test_hedged_component_earns_nothing(guess):
    assert grade(component=guess).component_score == 0.0


def test_unambiguous_partial_component_still_counts():
    assert grade(component="service_a_worker").component_score == 0.75


def test_window_score_is_iou():
    assert grade().window_score == 1.0
    assert grade(end_time="2024-01-15T12:00:00").window_score == 0.5
    assert grade(end_time="2024-01-15T10:30:00").window_score == 0.5
    assert grade(start_time=WINDOW["end_time"], end_time=WINDOW["start_time"]).window_score == 0.0


def test_speed_is_worthless_without_a_right_answer():
    fast_and_wrong = grade(anomaly_type="memory_leak", component="service_b", start_time="")
    assert fast_and_wrong.efficiency_score == 1.0
    assert fast_and_wrong.reward == 0.0


def test_guessing_does_not_pay_but_investigating_does():
    levels = list(map(lambda d: d.value, DIFFICULTY_CONFIGS))
    seeds = range(500, 515)
    blind = run_baseline("blind", levels, seeds)["difficulties"]
    reference = run_baseline("reference", levels, seeds)["difficulties"]
    for level in levels:
        assert blind[level]["mean"] < 0.25  # was up to 0.59
        assert reference[level]["mean"] > 0.9


def test_incomplete_submits_cannot_outlast_the_step_limit(env):
    """A submit without an answer used to be exempt from the step limit."""
    env.reset(difficulty="easy", seed=1)
    empty = LogAction(action_type="submit")
    observations = [env.step(empty) for _ in range(MAX_STEPS)]
    assert [o.done for o in observations] == [False] * (MAX_STEPS - 1) + [True]
    assert submit_truth(env).reward == 0.0


def test_a_complete_answer_on_the_last_step_counts(env):
    env.reset(difficulty="easy", seed=1)
    for i in range(MAX_STEPS - 1):
        bash(env, f"head -{i + 1} log.txt")
    assert submit_truth(env).reward > 0.8


@pytest.mark.parametrize(
    "options",
    [
        {"difficulty": "hrad"},
        {"mode": "evaluation"},
        {"data_source": "real"},
        {"data_source": "loghub"},
        {"data_source": "loghub", "log_source": "HDSF"},
        {"log_source": "HDFS"},
    ],
    ids=str,
)
def test_unknown_options_are_errors(env, options):
    """They used to select an easy synthetic episode without saying so."""
    with pytest.raises(ValueError):
        env.reset(**options)


def test_options_ignore_case(env):
    assert env.reset(difficulty="HARD", seed=1).task_difficulty == "hard"


def test_missing_loghub_file_is_reported_as_synthetic(env, monkeypatch):
    monkeypatch.setattr("loghub_parser.DATA_DIR", "/nonexistent")
    metadata = env.reset(data_source="loghub", log_source="HDFS").metadata
    assert (metadata["data_source"], env.state.data_source) == ("synthetic", "synthetic")
    assert metadata["log_source"] is None


def test_step_needs_an_episode(env):
    with pytest.raises(RuntimeError, match="reset"):
        bash(env, "ls")


# --- Episode generation -------------------------------------------------------


def fingerprint(hash_seed):
    code = (
        "import hashlib\n"
        "from server.log_anomaly_environment import LogAnomalyEnvironment\n"
        "env = LogAnomalyEnvironment()\n"
        "for level in ('easy', 'medium', 'hard'):\n"
        "    env.reset(difficulty=level, seed=0)\n"
        "    print(env.episode.ground_truth['component'],\n"
        "          hashlib.sha256(open(env.episode.log_filepath, 'rb').read()).hexdigest())\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONPATH": ROOT},
    ).stdout


def test_seed_reproduces_the_episode_across_processes():
    """Seeds used to pick from an unordered set and stamp logs with the current time."""
    assert fingerprint(1) == fingerprint(2)


def test_seed_reproduces_known_bytes(env):
    """Pinned so that a generator change is a conscious one: it invalidates old scores."""
    known = {"easy": "978bceb0856964fe", "medium": "209c76bebec0da51", "hard": "a963ccb1158c1564"}
    for difficulty, expected in known.items():
        env.reset(difficulty=difficulty, seed=42)
        with open(env.episode.log_filepath, "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest()[:16] == expected


def test_interleaved_sessions_do_not_disturb_each_other():
    def digest(noise):
        env, other = LogAnomalyEnvironment(), LogAnomalyEnvironment()
        env.reset(difficulty="medium", seed=11)
        if noise:
            other.reset(difficulty="hard", seed=99)
        env.reset(difficulty="medium", seed=12)
        with open(env.episode.log_filepath, "rb") as f:
            value = hashlib.sha256(f.read()).hexdigest()
        env.close()
        other.close()
        return value

    assert digest(False) == digest(True)


@pytest.mark.parametrize("kind", list(AnomalyType))
@pytest.mark.parametrize("seed", range(5))
def test_injected_log_is_ordered_and_truth_is_visible(kind, seed):
    logs, _ = generate_synthetic_log(num_lines=600, num_components=4, seed=seed)
    injector = AnomalyInjector(seed)
    modified, truth = injector.inject_with_decoys(
        logs, kind, num_decoys=2, intensity=0.6, seed=seed
    )

    stamps = [datetime.fromisoformat(line.timestamp) for line in modified]
    assert stamps == sorted(stamps)

    original = {id(line) for line in logs}
    decoyed = {d["component"] for d in truth["decoys"]}
    assert truth["component"] not in decoyed
    if kind == AnomalyType.SERVICE_DROPOUT:
        inside = [
            line
            for line in modified
            if line.component == truth["component"]
            and truth["start_time"] <= line.timestamp <= truth["end_time"]
        ]
        assert not inside
    else:
        members = truth.get("cascade_chain", [truth["component"]])
        evidence = [
            line.timestamp
            for line in modified
            if id(line) not in original and line.component in members
        ]
        assert truth["start_time"] in evidence
        assert truth["end_time"] in evidence


def test_memory_leak_records_its_peak():
    logs, _ = generate_synthetic_log(num_lines=100, seed=123)
    _, truth = AnomalyInjector(seed=123).inject(logs, AnomalyType.MEMORY_LEAK)
    assert truth["peak_memory"] > 500


def test_window_position_varies():
    """Cascades always covered the middle half, so the window could be guessed."""
    starts = set()
    for seed in range(20):
        logs, _ = generate_synthetic_log(num_lines=400, num_components=4, seed=seed)
        _, truth = AnomalyInjector(seed).inject(logs, AnomalyType.CASCADE_FAILURE, 0.6, seed)
        starts.add([line.timestamp for line in logs].index(truth["start_time"]) // 20)
    assert len(starts) >= 5


def test_medium_covers_every_anomaly_type(env):
    seen = set()
    for seed in range(60):
        env.reset(difficulty="medium", seed=seed)
        seen.add(env.episode.ground_truth["anomaly_type"])
    assert seen == {t.value for t in AnomalyType}


def test_sandbox_directories_are_removed(env):
    env.reset(seed=1)
    first = env._temp_dir
    env.reset(seed=2)
    second = env._temp_dir
    assert not os.path.exists(first)
    env.close()
    assert not os.path.exists(second)


@pytest.mark.parametrize(
    "text",
    [
        "2024-01-15T10:30:45",
        "2024-01-15 10:30:45.000",
        "2024-01-15T10:30:45Z",
        "2024-01-15T05:30:45-05:00",
        "240115 103045",
        "15/Jan/2024:10:30:45 +0000",
        "[Mon Jan 15 10:30:45 2024]",
    ],
)
def test_timestamp_formats(text):
    assert parse_timestamp(text) == datetime(2024, 1, 15, 10, 30, 45)
