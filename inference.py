"""
Inference Script for Log Anomaly Investigation Environment.
===================================
MANDATORY ENVIRONMENT VARIABLES (set these before running):
    API_BASE_URL   The API endpoint for the LLM
    MODEL_NAME     The model identifier to use for inference
    HF_TOKEN       Your Hugging Face API key
    BASE_URL       The environment URL
    LOCAL_IMAGE_NAME The local docker image name (optional, for from_docker_image mode)

Defaults are set only for API_BASE_URL and MODEL_NAME:
    API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
    MODEL_NAME = os.getenv("MODEL_NAME") or "<repo default>"

STDOUT FORMAT
- The script emits exactly three line types to stdout:

    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>

Usage:
    uv run python inference.py --mode batch --difficulty all --episodes 2
    uv run python inference.py --mode single --difficulty easy --url http://localhost:8000
    uv run python inference.py --episodes 20 --json results/my_model.json
"""

import asyncio
import json
import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Dict, List, Optional

from openai import OpenAI
from dotenv import load_dotenv
from pydantic import ValidationError
import os

load_dotenv()

from models import (
    LogAction,
    DifficultyLevel,
)
from config import (
    MAX_STEPS,
    MIN_STEPS_BEFORE_SUBMIT,
    DEFAULT_MODEL,
    HF_ROUTER_URL,
    OUTPUT_PREVIEW_SHORT,
    OUTPUT_PREVIEW_LONG,
)
from client import LogAnomalyEnvClient

# =============================================================================
# Environment Variables (as required by hackathon)
# =============================================================================

API_BASE_URL = os.getenv("API_BASE_URL") or HF_ROUTER_URL
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME") or DEFAULT_MODEL
DEFAULT_BASE_URL = os.getenv("BASE_URL") or "https://ggtejas-log-anomaly-env.hf.space"
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

# Benchmark identifier
BENCHMARK = "log-anomaly"

# Reproducibility settings
BASELINE_TEMPERATURE = 0.1
BASELINE_SEED = 42

# Success threshold (minimum score to be considered successful)
SUCCESS_SCORE_THRESHOLD = 0.3


# =============================================================================
# Structured Logging Functions (MANDATORY FORMAT)
# =============================================================================


def log_start(task: str, env: str, model: str) -> None:
    """Log episode start in required format."""
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    """Log step in required format."""
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Escape action string to be single-line safe
    action_safe = action.replace("\n", " ").replace("\r", "")[:100]
    print(
        f"[STEP] step={step} action={action_safe} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    """Log episode end in required format."""
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# =============================================================================
# ReAct Agent
# =============================================================================


class LLMError(RuntimeError):
    """The model could not be reached, so the episode has no meaningful score."""


@dataclass
class ReactAgent:
    """ReAct-style agent for log anomaly investigation."""

    model: str = MODEL_NAME
    max_steps: int = MAX_STEPS
    base_url: str = API_BASE_URL
    temperature: float = BASELINE_TEMPERATURE
    assist: bool = False  # let scripted heuristics fill in for the model
    _client: OpenAI = field(init=False)
    _api_model: str = field(init=False)

    def __post_init__(self) -> None:
        """Initialize the OpenAI client."""
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=API_KEY,
            timeout=120.0,
        )
        # The HuggingFace router needs a provider; respect one given as "model:provider"
        if "huggingface" in self.base_url.lower() and ":" not in self.model:
            self._api_model = f"{self.model}:novita"
        else:
            self._api_model = self.model

    def think(
        self,
        command_output: str,
        command_history: List[Dict[str, Any]],
        steps_remaining: int,
        total_steps: int,
        difficulty: str,
    ) -> str:
        """Generate next action based on current state."""
        prompt = self._build_prompt(command_output, command_history, steps_remaining, total_steps)

        try:
            completion = self._client.chat.completions.create(
                model=self._api_model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt(difficulty)},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=4096,
                seed=BASELINE_SEED,
            )
            content = completion.choices[0].message.content
        except Exception as e:
            # A failed call must not be papered over: with scripted fallbacks an
            # episode can score well without the model ever having answered.
            raise LLMError(f"LLM call failed: {e}") from e
        return content or ""

    def _get_system_prompt(self, difficulty: str = "easy") -> str:
        """Get system prompt based on difficulty."""
        if difficulty == "easy":
            anomaly_hint = "ANOMALY TYPE: error_spike (ONLY valid type for easy)"
            search_hint = "Look for: ERROR patterns"
        elif difficulty == "hard":
            anomaly_hint = "ANOMALY TYPE: cascade_failure (ONLY valid type for hard)"
            search_hint = "Look for: cascade, dependency, circuit breaker"
        else:
            anomaly_hint = (
                "TYPES: error_spike, memory_leak, latency_degradation, service_dropout, "
                "cascade_failure, auth_anomaly"
            )
            search_hint = (
                "Look for: ERROR bursts, heap growth, rising latency, failed logins, failures "
                "spreading between services, or a service that goes silent (service_dropout)"
            )

        return f"""You are a DevOps engineer investigating log.txt for anomalies.

{anomaly_hint}
{search_hint}

To run a command, reply with ONLY a bash code block:
```bash
grep -i error log.txt | head -10
```

To submit your answer, reply with ONLY a json code block:
```json
{{"anomaly_type": "TYPE", "component": "SERVICE", "start_time": "TIMESTAMP", "end_time": "TIMESTAMP"}}
```

RULES:
1. Output exactly ONE code block per response
2. No text before or after the code block
3. Timestamps MUST be from grep output (format: 2026-03-27T14:55:00)
4. Investigate at least 3 commands before submitting
5. The sandbox is read-only: pipes, ; and && work, but not $(...), loops or writing files"""

    def _build_prompt(
        self,
        command_output: str,
        command_history: List[Dict[str, Any]],
        steps_remaining: int,
        total_steps: int,
    ) -> str:
        """Build the user prompt."""
        steps_used = total_steps - steps_remaining
        parts = [f"Step {steps_used}/{total_steps}"]

        if steps_remaining <= 3:
            parts.append(f"\n!!! FINAL {steps_remaining} STEPS - Submit NOW !!!")

        if command_history:
            parts.append("\n=== RECENT OUTPUT ===")
            for entry in command_history[-3:]:
                parts.append(f"$ {entry['command']}")
                output = entry["output"]
                if not output.strip():
                    parts.append("(no output)")
                elif len(output) > OUTPUT_PREVIEW_SHORT:
                    parts.append(output[:OUTPUT_PREVIEW_SHORT] + "\n[truncated]")
                else:
                    parts.append(output)

        if command_output and not command_history:
            parts.append("=== OUTPUT ===")
            parts.append(command_output[:OUTPUT_PREVIEW_LONG])

        parts.append("\nReply with one code block:")
        return "\n".join(parts)

    def parse_action(self, thought: str, command_history: List[Dict[str, Any]]) -> LogAction:
        """Parse agent thought into LogAction."""
        # Handle Qwen thinking mode
        if "</think>" in thought:
            thought = thought.split("</think>")[-1].strip()

        thought = thought.replace("\r\n", "\n").replace("\r", "\n")

        # Look for fenced code blocks
        code_pattern = r"```(\w*)\s*\n(.*?)```"
        matches = re.findall(code_pattern, thought, re.DOTALL | re.IGNORECASE)

        for lang, content in matches:
            content = content.strip()
            if not content:
                continue

            lang = lang.lower()

            # JSON = submit
            if lang == "json" or content.startswith("{"):
                data = self._extract_json(content)
                if data:
                    try:
                        return LogAction(
                            action_type="submit",
                            anomaly_type=data.get("anomaly_type", "error_spike"),
                            component=data.get("component", "unknown"),
                            start_time=data.get("start_time", ""),
                            end_time=data.get("end_time", ""),
                        )
                    except ValidationError:
                        continue  # e.g. a list of components: treat it as unparseable

            # Bash = command
            if lang in ("bash", "sh", "") and not content.startswith("{"):
                command = content.split("\n")[0].strip()
                if command:
                    return LogAction(action_type="bash", command=command)

        if self.assist:
            return self._get_fallback(command_history)
        # An empty command costs a step and tells the model what went wrong
        return LogAction(action_type="bash", command="")

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract JSON from text."""
        try:
            match = re.search(r"\{[^}]+\}", text)
            if match:
                return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
        return None

    def _get_fallback(self, command_history: List[Dict[str, Any]]) -> LogAction:
        """Get fallback command."""
        recent = [e.get("command", "") for e in (command_history or [])[-3:]]
        step = len(command_history or [])

        commands = [
            "grep ERROR log.txt | awk '{print $3}' | sort | uniq -c | sort -rn",
            "grep -iE 'cascade|dependency|circuit breaker' log.txt | head -15",
            "grep -iE 'latency|timeout|slow' log.txt | head -15",
            "grep -iE 'memory|heap|gc' log.txt | head -15",
            "grep ERROR log.txt | head -10",
        ]

        for cmd in commands[step:] + commands[:step]:
            if cmd not in recent:
                return LogAction(action_type="bash", command=cmd)

        return LogAction(action_type="bash", command=commands[0])


# =============================================================================
# Helper Functions
# =============================================================================


def _extract_timestamps(output: str) -> List[str]:
    """Extract ISO timestamps from output."""
    return re.findall(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", output)


def _extract_component(output: str) -> str:
    """Extract most common component from output."""
    components = re.findall(r"\b(service_[a-d])\b", output.lower())
    if components:
        return Counter(components).most_common(1)[0][0]
    return "service_a"


def _detect_anomaly_type(output: str, difficulty: str) -> str:
    """Detect anomaly type based on output and difficulty."""
    if difficulty == "easy":
        return "error_spike"
    if difficulty == "hard":
        return "cascade_failure"

    lower = output.lower()
    if any(kw in lower for kw in ["cascade", "dependency", "circuit breaker"]):
        return "cascade_failure"
    if any(kw in lower for kw in ["heap", "gc", "memory"]):
        return "memory_leak"
    if any(kw in lower for kw in ["latency", "timeout"]):
        return "latency_degradation"
    return "error_spike"


def _guess_submit(command_history: List[Dict[str, Any]], difficulty: str) -> LogAction:
    """Build best-effort submission from history."""
    combined = "\n".join(str(e.get("output", "")) for e in command_history)

    anomaly_type = _detect_anomaly_type(combined, difficulty)
    component = _extract_component(combined)
    timestamps = _extract_timestamps(combined)

    start_time = timestamps[0] if timestamps else ""
    end_time = timestamps[-1] if timestamps else ""

    return LogAction(
        action_type="submit",
        anomaly_type=anomaly_type,
        component=component,
        start_time=start_time,
        end_time=end_time,
    )


# =============================================================================
# Main Episode Runner (async to match OpenEnv pattern)
# =============================================================================


async def run_episode(
    env,
    agent: ReactAgent,
    task_name: str,
    difficulty: str,
    episode_num: int,
    model_name: str,
) -> Dict[str, Any]:
    """
    Run a single episode with structured logging.

    Returns:
        Dict with task, score, steps, rewards and whether the LLM or the environment failed
    """
    rewards: List[float] = []
    steps_taken = 0
    command_history: List[Dict[str, Any]] = []
    score = 0.0
    success = False
    llm_failed = env_failed = False

    # Log start
    log_start(task=task_name, env=BENCHMARK, model=model_name)

    try:
        # Reset environment (async)
        seed = BASELINE_SEED + episode_num
        result = await env.reset(difficulty=difficulty, seed=seed)
        obs = result.observation
        done = result.done

        for step in range(1, agent.max_steps + 1):
            if done or obs.answer_submitted:
                break

            is_last = step == agent.max_steps

            # Get action (LLM call is sync as required by hackathon)
            if is_last and agent.assist:
                action = _guess_submit(command_history, difficulty)
            else:
                thought = agent.think(
                    command_output=obs.command_output or "",
                    command_history=command_history,
                    steps_remaining=obs.steps_remaining,
                    total_steps=obs.total_steps,
                    difficulty=difficulty,
                )
                action = agent.parse_action(thought, command_history)

                # Enforce minimum investigation
                if (
                    agent.assist
                    and action.action_type == "submit"
                    and step < MIN_STEPS_BEFORE_SUBMIT
                ):
                    fallback_cmds = [
                        "grep ERROR log.txt | awk '{print $3}' | sort | uniq -c | sort -rn",
                        "grep ERROR log.txt | head -10",
                        "grep -iE 'cascade|latency|memory' log.txt | head -15",
                    ]
                    action = LogAction(action_type="bash", command=fallback_cmds[min(step - 1, 2)])

            # Build action string for logging
            if action.action_type == "bash":
                action_str = f"bash({action.command})"
            else:
                action_str = f"submit({action.anomaly_type},{action.component})"

            # Execute action (async)
            result = await env.step(action)
            obs = result.observation
            done = result.done or obs.answer_submitted or obs.steps_remaining <= 0

            # Keep raw step reward for debugging/shaping visibility.
            reward = float(result.reward) if result.reward is not None else 0.0
            rewards.append(reward)
            steps_taken = step

            # Update history
            if action.action_type == "bash":
                command_history.append(
                    {
                        "command": action.command,
                        "output": obs.command_output or "",
                    }
                )

            # OpenEnv drops observation metadata on the wire; stderr carries the error
            step_error = " ".join(obs.stderr.split())[:200] or None

            # Log step
            log_step(
                step=step,
                action=action_str,
                reward=reward,
                done=done,
                error=step_error,
            )

            if done:
                break

        # Episode score is terminal-only to preserve 0..1 benchmark semantics.
        score = rewards[-1] if rewards and done else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        # Log error case
        score = 0.0
        success = False
        if not rewards:
            rewards = [0.0]
        llm_failed = isinstance(e, LLMError)
        env_failed = not llm_failed
        error = " ".join(str(e).split())
        log_step(step=steps_taken + 1, action="error", reward=0.0, done=True, error=error)

    finally:
        # Always log end
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {
        "task": task_name,
        "difficulty": difficulty,
        "seed": BASELINE_SEED + episode_num,
        "score": round(score, 4),
        "steps": steps_taken,
        "rewards": rewards,
        "llm_failed": llm_failed,
        "env_failed": env_failed,
    }


async def main() -> None:
    """Main entry point (async)."""
    parser = argparse.ArgumentParser(description="Log Anomaly Investigation Inference")
    parser.add_argument(
        "--mode",
        choices=["batch", "single"],
        default="batch",
        help="Run mode: batch baseline (default) or single-task episode",
    )
    parser.add_argument(
        "--difficulty",
        "-d",
        choices=["easy", "medium", "hard", "all"],
        default="all",
        help="Difficulty level",
    )
    parser.add_argument(
        "--episodes",
        "-e",
        type=int,
        default=2,
        help="Episodes per difficulty (default: 2)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Model to use",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_BASE_URL,
        help=f"Environment URL (default from BASE_URL or {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--summary-to-stderr",
        action="store_true",
        help="Print aggregate baseline summary to stderr (stdout remains structured logs only).",
    )
    parser.add_argument(
        "--assist",
        action="store_true",
        help="Let scripted heuristics replace unparseable replies and submit on the last step. "
        "Off by default so that scores belong to the model alone.",
    )
    parser.add_argument("--json", help="Write per-episode results and settings to this file")

    args = parser.parse_args()
    model = args.model or MODEL_NAME

    # Create environment client from local image if requested, else by URL.
    if LOCAL_IMAGE_NAME:
        env = await LogAnomalyEnvClient.from_docker_image(LOCAL_IMAGE_NAME)
    else:
        env = LogAnomalyEnvClient(base_url=args.url)

    # Create agent
    agent = ReactAgent(model=model, max_steps=MAX_STEPS, base_url=API_BASE_URL, assist=args.assist)

    # Determine task list
    if args.mode == "single":
        if args.difficulty == "all":
            parser.error("--mode single requires --difficulty easy|medium|hard")
        difficulties = [args.difficulty]
        episodes_per_difficulty = 1
    else:
        if args.difficulty == "all":
            difficulties = [d.value for d in DifficultyLevel]
        else:
            difficulties = [args.difficulty]
        episodes_per_difficulty = max(args.episodes, 1)

    # Run episodes
    results: List[Dict[str, Any]] = []

    try:
        async with env:
            for difficulty in difficulties:
                for ep_num in range(episodes_per_difficulty):
                    task_name = f"{difficulty}_{ep_num + 1}"
                    results.append(
                        await run_episode(
                            env=env,
                            agent=agent,
                            task_name=task_name,
                            difficulty=difficulty,
                            episode_num=ep_num,
                            model_name=model,
                        )
                    )
    except Exception as e:
        print(f"Environment error: {e}", file=sys.stderr, flush=True)

    # Optional aggregate summary (stderr only, keeps stdout parser-safe)
    summary = summarize(results)
    if results and args.summary_to_stderr:
        print(f"Baseline summary: {json.dumps(summary)}", file=sys.stderr, flush=True)
    if args.json:
        report = {
            "model": model,
            "api_model": agent._api_model,
            "assist": args.assist,
            "temperature": agent.temperature,
            "summary": summary,
            "episodes": results,
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean score per difficulty. Episodes the model could not finish are left out."""
    scored = [r for r in results if not r["llm_failed"] and not r["env_failed"]]
    by_difficulty: Dict[str, List[float]] = {}
    for r in scored:
        by_difficulty.setdefault(r["difficulty"], []).append(r["score"])
    return {
        "episodes": len(scored),
        "llm_failures": sum(r["llm_failed"] for r in results),
        "env_failures": sum(r["env_failed"] for r in results),
        "mean_score": round(mean(r["score"] for r in scored), 3) if scored else None,
        "by_difficulty": {k: round(mean(v), 3) for k, v in by_difficulty.items()},
    }


if __name__ == "__main__":
    asyncio.run(main())
