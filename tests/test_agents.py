"""The LLM baseline must score the model, and training must teach what it claims to."""

import asyncio

import pytest

import train_grpo
from client import LocalEnvWrapper
from inference import LLMError, ReactAgent, run_episode, summarize
from server.log_anomaly_environment import LogAnomalyEnvironment
from training_client import CurriculumLogAnomalyEnv, LogAnomalyTrainingEnv
from training_prompts import create_training_dataset_dict


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr("inference.API_KEY", "test")
    return ReactAgent(model="m", base_url="http://127.0.0.1:9/v1")


def play(agent, difficulty="easy"):
    async def run():
        async with LocalEnvWrapper(LogAnomalyEnvironment()) as env:
            return await run_episode(env, agent, "t", difficulty, 0, "m")

    return asyncio.run(run())


def test_unreachable_model_is_not_scored(agent, monkeypatch):
    """With no LLM at all, scripted fallbacks used to average 0.57 across difficulties."""

    def dead(*args, **kwargs):
        raise ConnectionError("no route")

    monkeypatch.setattr(agent._client.chat.completions, "create", dead)
    with pytest.raises(LLMError):
        agent.think("", [], 20, 20, "easy")
    result = play(agent)
    assert result["llm_failed"] is True
    assert result["score"] == 0.0
    assert summarize([result])["episodes"] == 0
    assert summarize([result])["llm_failures"] == 1


@pytest.mark.parametrize("assist,scores", [(False, False), (True, True)])
def test_rambling_model_only_scores_with_assist(agent, monkeypatch, assist, scores):
    monkeypatch.setattr(ReactAgent, "think", lambda self, **kwargs: "I am not sure.")
    agent.assist = assist
    assert (play(agent)["score"] > 0) is scores


def test_scripted_replies_drive_a_full_episode(agent, monkeypatch, capsys):
    replies = iter(
        [
            "```bash\nhead -5 log.txt\n```",
            '<think>hmm</think>```json\n{"anomaly_type": "error_spike", "component": "x", '
            '"start_time": "", "end_time": ""}\n```',
        ]
    )
    monkeypatch.setattr(ReactAgent, "think", lambda self, **kwargs: next(replies))
    assert play(agent)["steps"] == 2
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("[START] task=t env=log-anomaly model=m")
    assert out[-1].startswith("[END] success=false steps=2 score=0.192 rewards=")


def test_explicit_provider_is_respected(monkeypatch):
    monkeypatch.setattr("inference.API_KEY", "test")
    url = "https://router.huggingface.co/v1"
    assert ReactAgent(model="Qwen/Q:together", base_url=url)._api_model == "Qwen/Q:together"
    assert ReactAgent(model="Qwen/Q", base_url=url)._api_model == "Qwen/Q:novita"


def test_training_env_ends_when_steps_run_out():
    env = LogAnomalyTrainingEnv()
    env.reset(difficulty="easy", seed=1)
    for i in range(20):
        assert not env.done
        env.bash(f"head -{i + 1} log.txt")
    assert env.done
    assert env.reward == 0.0


def test_one_prompt_means_one_log():
    """GRPO ranks several answers to one prompt; they must be about the same log."""
    data = create_training_dataset_dict(2, 2, 2)
    assert len(set(data["seed"])) == 6
    row = {key: values[3] for key, values in data.items()}
    first, second = LogAnomalyTrainingEnv(), LogAnomalyTrainingEnv()
    first.reset(**row)
    second.reset(**row)
    assert first.bash("cat log.txt") == second.bash("cat log.txt")


def test_curriculum_flag_builds_an_auto_dataset(monkeypatch):
    """--curriculum used to be overridden by a fixed difficulty column."""
    calls = []

    class Stop(Exception):
        pass

    def fake_dataset(num_samples, difficulty):
        calls.append(difficulty)
        raise Stop

    monkeypatch.setitem(__import__("sys").modules, "trl", type("trl", (), {})())
    trl = __import__("sys").modules["trl"]
    trl.GRPOConfig = trl.GRPOTrainer = object
    monkeypatch.setattr(train_grpo, "create_dataset", fake_dataset)
    monkeypatch.setattr("sys.argv", ["train_grpo.py", "--curriculum"])
    with pytest.raises(Stop):
        train_grpo.main()
    assert calls == ["curriculum"]


def test_curriculum_advances_and_falls_back():
    env = CurriculumLogAnomalyEnv()

    def finish(reward):
        env.reset()
        env.reward = reward

    for _ in range(21):
        finish(1.0)
    finish(1.0)
    assert env.difficulty == "hard"
    for _ in range(11):
        finish(0.0)
    assert env.difficulty == "easy"
