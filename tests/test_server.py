"""HTTP and WebSocket behaviour as documented in the README."""

import asyncio
import threading
import time

import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient

import config
from client import LogAnomalyEnvClient
from models import LogAction
from server.app import app


@pytest.fixture(scope="module")
def http():
    with TestClient(app) as client:
        yield client


ANSWER = {
    "action_type": "submit",
    "anomaly_type": "error_spike",
    "component": "service_a",
    "start_time": "2024-01-15T10:00:00",
    "end_time": "2024-01-15T10:15:00",
}


def test_readme_curl_flow(http):
    start = http.post("/reset", json={"difficulty": "easy", "seed": 5}).json()
    assert start["observation"]["steps_remaining"] == 20
    episode = start["episode_id"]

    step = http.post(
        "/step", json={"action_type": "bash", "command": "grep ERROR log.txt | head -20"}
    ).json()
    assert step["episode_id"] == episode
    assert step["observation"]["steps_remaining"] == 19
    assert "ERROR" in step["observation"]["command_output"]
    assert http.get("/state").json()["step_count"] == 1
    assert http.get(f"/grade/{episode}").status_code == 409

    final = http.post("/step", json=ANSWER).json()
    assert final["done"] is True
    grade = http.get(f"/grade/{episode}").json()
    assert grade["reward"] == final["reward"]
    assert grade["steps_used"] == 2
    assert "ground_truth" not in grade


def test_openenv_action_envelope(http):
    http.post("/reset", json={})
    body = {"action": {"action_type": "bash", "command": "wc -l log.txt"}}
    assert http.post("/step", json=body).json()["observation"]["exit_code"] == 0


def test_two_http_episodes_stay_apart(http):
    a = http.post("/reset", json={"seed": 1}).json()["episode_id"]
    b = http.post("/reset", json={"seed": 2}).json()["episode_id"]
    first = {"action_type": "bash", "command": "head -1 log.txt"}
    out = {
        e: http.post("/step", params={"episode_id": e}, json=first).json()["observation"]
        for e in (a, b)
    }
    assert out[a]["command_output"] != out[b]["command_output"]
    assert out[a]["steps_remaining"] == out[b]["steps_remaining"] == 19


def test_bad_requests(http):
    assert http.post("/step", json={"command": "ls"}).status_code == 422
    assert http.post("/step", params={"episode_id": "nope"}, json=ANSWER).status_code == 404
    assert http.get("/grade/nope").status_code == 404
    assert http.post("/baseline", json={"policy": "nope"}).status_code == 422
    assert http.post("/baseline", json={"episodes": 10_000}).status_code == 422

    assert http.post("/reset", json={"difficulty": "hrad"}).status_code == 422
    assert http.post("/reset", json={"data_source": "loghub"}).status_code == 422


def test_nan_is_rejected_and_costs_no_step(http):
    http.post("/reset", json={})
    for body in (
        '{"action_type": "bash", "command": "ls", "timeout_s": NaN}',
        '{"action_type": "submit", "confidence": NaN}',
    ):
        assert http.post("/step", content=body).status_code == 422
    assert http.get("/state").json()["step_count"] == 0


def test_tasks_and_baseline(http):
    listed = http.get("/tasks").json()
    assert set(listed) == {"easy", "medium", "hard"}
    for task in listed.values():
        assert set(task["action_schema"]) <= set(LogAction.model_fields)
    report = http.post("/baseline", json={"difficulty": "easy", "episodes": 2}).json()
    assert report["difficulties"]["easy"]["mean"] > 0.9


def test_health_and_openapi(http):
    assert http.get("/health").json()["status"] == "healthy"
    paths = http.get("/openapi.json").json()["paths"]
    assert {"/reset", "/step", "/state", "/tasks", "/grade/{episode_id}", "/baseline"} <= set(paths)


@pytest.fixture
def ws_url():
    server = uvicorn.Server(uvicorn.Config(app, port=8765, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield "http://127.0.0.1:8765"
    server.should_exit = True
    thread.join(timeout=10)


def test_websocket_client_sessions_are_isolated(ws_url):
    async def play(seed):
        async with LogAnomalyEnvClient(base_url=ws_url) as env:
            await env.reset(difficulty="hard", seed=seed)
            result = await env.step(LogAction(action_type="bash", command="head -1 log.txt"))
            return result.observation.command_output

    async def play_all():
        return await asyncio.gather(play(1), play(2), play(1))

    one, two, again = asyncio.run(play_all())
    assert one == again != two


def test_lost_connection_ends_the_episode(ws_url):
    """The client used to reconnect and carry on in a random easy episode."""

    async def play():
        look = LogAction(action_type="bash", command="wc -l log.txt")
        async with LogAnomalyEnvClient(base_url=ws_url) as env:
            with pytest.raises(RuntimeError, match="reset"):
                await env.step(look)
            await env.reset(difficulty="hard", seed=1)
            await env._ws.close()
            for _ in range(2):
                with pytest.raises(ConnectionError):
                    await env.step(look)
            result = await env.reset(difficulty="hard", seed=1)
            assert result.observation.task_difficulty == "hard"
            await env._ws.close()
            result = await env.reset(difficulty="medium", seed=1)  # a new episode may reconnect
            assert result.observation.task_difficulty == "medium"
            with pytest.raises(RuntimeError, match="Unknown difficulty"):
                await env.reset(difficulty="hrad")

    asyncio.run(play())


def test_openenv_yaml_matches_the_code():
    with open("openenv.yaml", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    assert manifest["config"]["max_steps"] == config.MAX_STEPS
    assert manifest["config"]["output_truncation"] == config.OUTPUT_TRUNCATION
    assert manifest["config"]["allowed_commands"] == config.ALLOWED_COMMANDS
    for level, settings in config.DIFFICULTY_CONFIGS.items():
        task = manifest["tasks"][level.value]
        assert task["num_lines"] == settings.num_lines
        assert set(task["anomaly_types"]) == {t.value for t in settings.allowed_anomaly_types}
