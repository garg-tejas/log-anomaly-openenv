#!/usr/bin/env python3
"""
Capture raw model output next to the action parsed from it.

Runs episodes in-process (no server needed) with a real LLM and writes one JSON
record per step, so a bad score can be traced to the reply that caused it.

Usage:
    python debug_model_responses.py --episodes 3 --difficulty easy
    python debug_model_responses.py --difficulty hard --output debug_hard.json
"""

import argparse
import asyncio
import json
from typing import Any, Dict, List

from client import LocalEnvWrapper
from inference import API_BASE_URL, MODEL_NAME, ReactAgent, run_episode
from models import LogAction
from server.log_anomaly_environment import LogAnomalyEnvironment


class DebugReactAgent(ReactAgent):
    """ReactAgent that records each raw reply and what was parsed from it."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.trace: List[Dict[str, Any]] = []

    def parse_action(self, thought: str, command_history: List[Dict[str, Any]]) -> LogAction:
        """Parse as usual, keeping the raw text."""
        action = super().parse_action(thought, command_history)
        self.trace.append(
            {
                "raw": thought,
                "action": action.model_dump(exclude_none=True, exclude={"metadata"}),
                "unparseable": action.action_type == "bash" and not action.command,
            }
        )
        return action


async def main() -> None:
    """Run the episodes and write the trace."""
    parser = argparse.ArgumentParser(description="Trace raw model responses")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--output", default="debug_responses.json")
    args = parser.parse_args()

    agent = DebugReactAgent(model=args.model, base_url=API_BASE_URL)
    episodes = []
    async with LocalEnvWrapper(LogAnomalyEnvironment()) as env:
        for i in range(args.episodes):
            agent.trace = []
            name = f"{args.difficulty}_{i + 1}"
            result = await run_episode(env, agent, name, args.difficulty, i, args.model)
            episodes.append({**result, "trace": agent.trace})

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(episodes, f, indent=2)
    print(f"Wrote {len(episodes)} episodes to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
